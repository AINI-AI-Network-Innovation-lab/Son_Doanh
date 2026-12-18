"""Experiment runner: Per-Round Random Dynamic Partitioning on CIFAR-10 / CIFAR-100 across FedAvg, MOON, all 12 (`T1..T6`) FL algorithms & GeminiSelector.

Runs:
  1. Built-in verification suite (same-round sync, inter-round diversity, unified output contract).
  2. Side-by-side Flower FL benchmark on **CIFAR-10 (`10` classes)** or **CIFAR-100 (`100` classes)** where
     every round `t` randomly selects `(partition_name, transform_name)` from `PARTITION_REGISTRY x TRANSFORM_REGISTRY`
     — synchronized across all K clients and identical across all compared FL algorithms:
       - Baselines: `FedAvg`, `MOON` (Li et al., CVPR 2021)
       - All 12 `T1..T6` strategies: `FedDisco`, `FedImp`, `FedLA`, `FedGBE`, `FedA2W`, `FedAAW`,
         `FedAWARE`, `FedAWA`, `FedMGDA+`, `RegSimAgg`, `FedCW`, `ShapFed-WA`
       - Optional `--include-gemini`: `GeminiSelector` observing privacy-safe `X_signals` of round `t`
         and dynamically switching among `1..12`!
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pathlib
import random
import sys
import time
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
VENV_SITE = REPO_ROOT / ".venv" / "Lib" / "site-packages"
for _p in (str(REPO_ROOT), str(VENV_SITE)):
    if pathlib.Path(_p).exists() and _p not in sys.path:
        sys.path.insert(0, _p)

if "--offline" in sys.argv:
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, RecordDict
from flwr.supercore.task_identity import TaskIdentity

from common.dynamic_partition import (
    SUPPORTED_DATASETS,
    get_dataset_num_classes,
    load_cifar10_test_fast,
    load_dynamic_cifar10_partition,
    normalize_dataset_name,
    select_round_strategy,
)
from common.models import MODEL_REGISTRY, get_model_class
from common.training import get_device, test_model
from experiments.algo12_executor import (
    ALL12_NAMES,
    DynamicGeminiStrategyRouter,
    LocalFlowerGrid,
    build_algo12_strategy_and_cfg,
    build_client_train_fn_for_algo,
    build_fedavg_baseline,
    build_moon_baseline,
    build_moon_client_train_fn,
    resolve_algo_entry,
)
from llm_selector.claude_client import (
    DEFAULT_CLAUDE_MODEL,
    create_llm_selector,
    resolve_llm_provider_and_model,
)
from llm_selector.gemini_client import DEFAULT_GEMINI_MODEL


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def verify_dynamic_partition_contracts(
    num_partitions: int = 10,
    seed: int = 42,
    dataset_name: str = "cifar10",
) -> None:
    """Run 3 mandatory unit tests before FL training."""
    ds_name = normalize_dataset_name(dataset_name)
    print(f"[VERIFY] Running 3 dynamic partitioning unit tests on {ds_name.upper()}...")

    metas = []
    total_examples = 0
    for cid in range(num_partitions):
        tr, va, lbls, meta = load_dynamic_cifar10_partition(
            partition_id=cid,
            num_partitions=num_partitions,
            batch_size=64,
            server_round=1,
            base_seed=seed,
            schedule_mode="random",
            dataset_name=ds_name,
        )
        metas.append(meta)
        total_examples += len(tr.dataset) + len(va.dataset)
        assert len(lbls) == len(tr.dataset)

    p_names = {m["partition_name"] for m in metas}
    t_names = {m["transform_name"] for m in metas}
    assert len(p_names) == 1 and len(t_names) == 1, f"Sync failed: {p_names}, {t_names}"

    seen_pairs = set()
    for r in range(1, 7):
        p_n, t_n, _ = select_round_strategy(r, base_seed=seed, schedule_mode="random")
        seen_pairs.add((p_n, t_n))
    assert len(seen_pairs) >= 4, f"Expected diverse random pairs, got {seen_pairs}"

    for p_n in ("balanced_iid", "inner_dirichlet", "pathological_k2", "dirichlet_sinkhorn", "left_tail_overfit"):
        for t_n in (
            "identity",
            "gaussian_noise_graded",
            "rotation_clusters",
            "brightness_contrast_shift",
            "heterogeneous_label_noise",
        ):
            tr, _, lbls, _ = load_dynamic_cifar10_partition(
                partition_id=0,
                num_partitions=num_partitions,
                batch_size=32,
                server_round=1,
                base_seed=seed,
                partition_name_override=p_n,
                transform_name_override=t_n,
                dataset_name=ds_name,
            )
            batch = next(iter(tr))
            assert set(batch.keys()) == {"img", "label"}
            assert batch["img"].ndim == 4 and batch["img"].shape[1:] == (3, 32, 32)
            assert batch["img"].dtype == torch.float32
            assert batch["label"].dtype == torch.long
            assert torch.isfinite(batch["img"]).all()
            assert len(lbls) == len(tr.dataset)

    print(
        f"[VERIFY] ALL 3 TESTS PASSED on {ds_name.upper()}! "
        f"(Round 1 pair={next(iter(p_names))} + {next(iter(t_names))}, "
        f"total_samples={total_examples}, unique_pairs_in_6_rounds={len(seen_pairs)})"
    )


def _compute_lr(round_idx: int, args: argparse.Namespace) -> float:
    if args.rounds <= 1:
        return float(args.lr)
    progress = (round_idx - 1) / (args.rounds - 1)
    return float(args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * progress)))


def _run_algorithm(
    name: str,
    group: str,
    strategy: Any,
    client_train_fn: Any,
    model_cls: Any,
    initial_state_dict: dict[str, torch.Tensor],
    testloader: Any,
    run_cfg: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    device = get_device()
    grid = LocalFlowerGrid(args.num_partitions)
    arrays = ArrayRecord({k: v.clone() for k, v in initial_state_dict.items()})
    node_states = {cid: RecordDict() for cid in range(args.num_partitions)}
    TaskIdentity.run_id = 1
    TaskIdentity.task_id = 1
    TaskIdentity.node_id = 0

    history = []
    t_start = time.perf_counter()

    for rnd in range(1, args.rounds + 1):
        p_name, t_name, _ = select_round_strategy(
            server_round=rnd, base_seed=args.seed, schedule_mode=args.schedule_mode
        )
        lr_t = _compute_lr(rnd, args)
        cfg = ConfigRecord({"lr": lr_t, "server-round": rnd})
        TaskIdentity.node_id = 0
        train_msgs = list(strategy.configure_train(rnd, arrays, cfg, grid))

        replies = []
        for msg in train_msgs:
            if "server-round" not in msg.content["config"]:
                msg.content["config"]["server-round"] = rnd
            cid = int(msg.metadata.dst_node_id)
            TaskIdentity.node_id = cid
            ctx = Context(
                run_id=1,
                node_id=cid,
                node_config={"partition-id": cid, "num-partitions": args.num_partitions},
                state=node_states[cid],
                run_config=run_cfg,
            )
            replies.append(client_train_fn(msg, ctx))
        TaskIdentity.node_id = 0

        agg_arrays, agg_metrics = strategy.aggregate_train(rnd, replies)
        if agg_arrays is not None:
            arrays = agg_arrays

        model = model_cls()
        model.load_state_dict(arrays.to_torch_state_dict())
        test_loss, test_acc = test_model(model, testloader, device)
        train_loss = float(agg_metrics.get("train_loss", 0.0)) if agg_metrics else 0.0

        history.append(
            {
                "round": rnd,
                "partition": p_name,
                "transform": t_name,
                "train_loss": round(train_loss, 4),
                "test_loss": round(float(test_loss), 4),
                "test_acc": round(float(test_acc), 4),
            }
        )
        print(
            f"  [{name:<14}] R{rnd:02d}/{args.rounds:02d} | {p_name:<20} + {t_name:<25} | "
            f"Acc={test_acc*100:5.2f}% | Loss={test_loss:.3f}"
        )

    elapsed = time.perf_counter() - t_start
    accs = [h["test_acc"] for h in history]
    return {
        "algorithm": name,
        "group": group,
        "final_acc": accs[-1],
        "best_acc": max(accs),
        "final_loss": history[-1]["test_loss"],
        "elapsed_sec": round(elapsed, 2),
        "history": history,
    }


def _run_llm_selector_dynamic(
    selector_label: str,
    provider: str,
    llm_model: str | None,
    model_cls: Any,
    initial_state_dict: dict[str, torch.Tensor],
    testloader: Any,
    base_run_cfg: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    device = get_device()
    grid = LocalFlowerGrid(args.num_partitions)
    arrays = ArrayRecord({k: v.clone() for k, v in initial_state_dict.items()})
    node_states = {cid: RecordDict() for cid in range(args.num_partitions)}
    TaskIdentity.run_id = 1
    TaskIdentity.task_id = 1
    TaskIdentity.node_id = 0

    selector = create_llm_selector(
        provider=provider,
        model=llm_model,
        use_cache=not args.no_cache,
    )
    router = DynamicGeminiStrategyRouter(
        base_run_cfg=base_run_cfg,
        model_cls=model_cls,
        selector=selector,
        llm_provider=provider,
        llm_model=selector.model,
        dataset_path=args.dataset,
        retrieval_mode=args.retrieval_mode,
        top_k_examples=args.top_k_examples,
        reselect_every_round=True,
        seed=args.seed,
        reg_window_size=args.num_partitions,
        reg_start_round=max(3, args.rounds // 2),
    )

    history = []
    t_start = time.perf_counter()

    for rnd in range(1, args.rounds + 1):
        lr_t = _compute_lr(rnd, args)
        arrays, agg_metrics, decision = router.run_one_round(
            server_round=rnd,
            arrays=arrays,
            lr=lr_t,
            grid=grid,
            node_states=node_states,
            task_identity_cls=TaskIdentity,
        )
        model = model_cls()
        model.load_state_dict(arrays.to_torch_state_dict())
        test_loss, test_acc = test_model(model, testloader, device)
        train_loss = float(agg_metrics.get("train_loss", 0.0)) if agg_metrics else 0.0

        p_name = decision["partition_name"]
        t_name = decision["transform_name"]
        chosen_id = decision["selected_algo_id"]
        chosen_name = decision["selected_algo_name"]
        history.append(
            {
                "round": rnd,
                "partition": p_name,
                "transform": t_name,
                "selected_algo_id": chosen_id,
                "selected_algo_name": chosen_name,
                "cached": bool(decision.get("cached", False)),
                "train_loss": round(train_loss, 4),
                "test_loss": round(float(test_loss), 4),
                "test_acc": round(float(test_acc), 4),
            }
        )
        print(
            f"  [{selector_label:<14}] R{rnd:02d}/{args.rounds:02d} | {p_name:<20} + {t_name:<25} | "
            f"Picked=#{chosen_id:02d} {chosen_name:<10} | Acc={test_acc*100:5.2f}% | Loss={test_loss:.3f}"
        )

    elapsed = time.perf_counter() - t_start
    accs = [h["test_acc"] for h in history]
    return {
        "algorithm": selector_label,
        "group": f"LLM_Dynamic({selector.model})",
        "final_acc": accs[-1],
        "best_acc": max(accs),
        "final_loss": history[-1]["test_loss"],
        "elapsed_sec": round(elapsed, 2),
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Per-Round Random Dynamic Partitioning CIFAR-10 / CIFAR-100 Benchmark (FedAvg, MOON, All 12 T1..T6, GeminiSelector)"
    )
    parser.add_argument(
        "--dataset-name",
        choices=list(SUPPORTED_DATASETS),
        default="cifar10",
        help="Target vision benchmark dataset: cifar10 (10 classes) or cifar100 (100 classes)",
    )
    parser.add_argument(
        "--algos",
        nargs="+",
        default=None,
        help="Algorithms to compare (default: FedAvg + MOON + all 12 T1..T6 algorithms)",
    )
    parser.add_argument(
        "--all-12",
        action="store_true",
        help="Run FedAvg + MOON + all 12 T1..T6 algorithms (default behavior when --algos is omitted)",
    )
    parser.add_argument(
        "--provider",
        choices=["claude", "anthropic", "gemini", "auto"],
        default="claude",
        help="LLM API provider (default: claude)",
    )
    parser.add_argument(
        "--include-claude",
        "--include-llm",
        dest="include_claude",
        action="store_true",
        help="Also run per-round dynamic ClaudeSelector using ANTHROPIC_API_KEY",
    )
    parser.add_argument(
        "--include-gemini",
        action="store_true",
        help="Also run per-round dynamic GeminiSelector using GEMINI_API_KEY",
    )
    parser.add_argument("--moon-mu", type=float, default=1.0, help="MOON contrastive loss weight mu (default: 1.0)")
    parser.add_argument("--moon-temp", type=float, default=0.5, help="MOON contrastive temperature tau (default: 0.5)")
    parser.add_argument(
        "--llm-model",
        "--claude-model",
        dest="llm_model",
        type=str,
        default=None,
        help=f"Model ID (default: {DEFAULT_CLAUDE_MODEL} for Claude, {DEFAULT_GEMINI_MODEL} for Gemini)",
    )
    parser.add_argument(
        "--gemini-model",
        type=str,
        default=DEFAULT_GEMINI_MODEL,
        help=f"Gemini model ID (default: {DEFAULT_GEMINI_MODEL})",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Reference 550-sample JSONL path for GeminiSelector (auto-detected by default)",
    )
    parser.add_argument(
        "--retrieval-mode",
        choices=["knn", "all", "stratified"],
        default="knn",
        help="Reference example retrieval mode for GeminiSelector (default: knn)",
    )
    parser.add_argument(
        "--top-k-examples",
        type=int,
        default=60,
        help="Number of nearest reference examples embedded per round in knn/stratified mode (default: 60)",
    )
    parser.add_argument("--no-cache", action="store_true", help="Disable Gemini API disk cache")
    parser.add_argument("--skip-verify", action="store_true", help="Skip initial 3-test partition contract check")
    parser.add_argument("--model", choices=sorted(MODEL_REGISTRY.keys()), default="simplecnn")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--num-partitions", type=int, default=10)
    parser.add_argument("--local-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--min-lr", type=float, default=0.002)
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--schedule-mode", choices=["random", "cyclic", "phased"], default="random")
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "experiments" / "result"))
    parser.add_argument("--offline", action="store_true", help="Offline HuggingFace cache mode")
    args = parser.parse_args()

    ds_name = normalize_dataset_name(args.dataset_name)
    num_classes = get_dataset_num_classes(ds_name)

    if args.algos is None or args.all_12:
        algo_list = ["FedAvg", "MOON"] + list(ALL12_NAMES)
    else:
        algo_list = list(args.algos)
    if args.include_claude and not any(a.lower() in ("claudeselector", "llmselector") for a in algo_list):
        algo_list.append("ClaudeSelector")
    if args.include_gemini and not any(a.lower() == "geminiselector" for a in algo_list):
        algo_list.append("GeminiSelector")

    device = get_device()
    print(
        f"=== Dynamic Per-Round FL Benchmark | Dataset={ds_name.upper()} (C={num_classes}) | "
        f"Contenders={len(algo_list)} | Device={device} | Model={args.model} | Mode={args.schedule_mode} ==="
    )

    if not args.skip_verify:
        verify_dynamic_partition_contracts(
            num_partitions=args.num_partitions,
            seed=args.seed,
            dataset_name=ds_name,
        )

    print("\n--- Synchronized Per-Round Schedule (identical across all algorithms) ---")
    for r in range(1, args.rounds + 1):
        p_n, t_n, r_s = select_round_strategy(r, base_seed=args.seed, schedule_mode=args.schedule_mode)
        print(f"  Round {r:02d}: partition={p_n:<20} | transform={t_n:<25} | seed={r_s}")

    set_global_seed(args.seed)
    model_cls = get_model_class(args.model, num_classes=num_classes)
    initial_sd = {k: v.detach().cpu().clone() for k, v in model_cls().state_dict().items()}
    testloader = load_cifar10_test_fast(batch_size=256, cifar_stats=False, dataset_name=ds_name)

    base_run_cfg = {
        "dataset-name": ds_name,
        "num-classes": num_classes,
        "num-server-rounds": args.rounds,
        "num-partitions": args.num_partitions,
        "fraction-train": 1.0,
        "fraction-evaluate": 1.0,
        "local-epochs": args.local_epochs,
        "learning-rate": args.lr,
        "batch-size": args.batch_size,
        "dataset-alpha": args.alpha,
        "seed": args.seed,
        "model-name": args.model,
        "weight-decay": 1e-4,
        "data-augment": False,
        "cifar-stats": False,
        "dynamic-partition": True,
        "dynamic-schedule-mode": args.schedule_mode,
        "moon-mu": args.moon_mu,
        "moon-temperature": args.moon_temp,
    }

    all_results = []
    for algo_name in algo_list:
        print(f"\n>>> Running {algo_name}...")
        set_global_seed(args.seed)
        low = algo_name.strip().lower()
        if low == "fedavg":
            strat = build_fedavg_baseline(1.0, 1.0)
            train_fn = build_client_train_fn_for_algo(None, model_cls=model_cls)
            res = _run_algorithm(
                "FedAvg",
                "Baseline",
                strat,
                train_fn,
                model_cls,
                initial_sd,
                testloader,
                dict(base_run_cfg),
                args,
            )
        elif low == "moon":
            strat = build_moon_baseline(
                moon_mu=args.moon_mu,
                temperature=args.moon_temp,
                fraction_train=1.0,
                fraction_evaluate=1.0,
            )
            train_fn = build_moon_client_train_fn(model_cls=model_cls)
            res = _run_algorithm(
                "MOON",
                f"Baseline(mu={args.moon_mu:g})",
                strat,
                train_fn,
                model_cls,
                initial_sd,
                testloader,
                dict(base_run_cfg),
                args,
            )
        elif low in ("claudeselector", "llmselector", "geminiselector"):
            prov = "gemini" if low == "geminiselector" else args.provider
            eff_prov, eff_m = resolve_llm_provider_and_model(
                prov,
                args.llm_model if args.llm_model else (args.gemini_model if prov == "gemini" else None),
            )
            lbl = "ClaudeSelector" if eff_prov == "claude" else "GeminiSelector"
            res = _run_llm_selector_dynamic(
                lbl, eff_prov, eff_m, model_cls, initial_sd, testloader, dict(base_run_cfg), args
            )
        else:
            entry = resolve_algo_entry(algo_name)
            strat, run_cfg = build_algo12_strategy_and_cfg(
                entry,
                base_run_cfg,
                seed=args.seed,
                reg_window_size=args.num_partitions,
                reg_start_round=max(3, args.rounds // 2),
            )
            train_fn = build_client_train_fn_for_algo(entry.algo_id, model_cls=model_cls)
            res = _run_algorithm(
                entry.name,
                entry.group,
                strat,
                train_fn,
                model_cls,
                initial_sd,
                testloader,
                run_cfg,
                args,
            )
        all_results.append(res)

    ranked = sorted(all_results, key=lambda x: x["final_acc"], reverse=True)
    print("\n" + "=" * 92)
    print(
        f"LEADERBOARD — DYNAMIC {args.schedule_mode.upper()} {ds_name.upper()} "
        f"({args.rounds} ROUNDS, {args.model.upper()})"
    )
    print("=" * 92)
    print(f"{'Rank':<5} | {'Algorithm':<14} | {'Group':<30} | {'Final Acc':>9} | {'Best Acc':>8} | {'Time':>6}")
    print("-" * 92)
    for idx, r in enumerate(ranked, 1):
        print(
            f"{idx:<5} | {r['algorithm']:<14} | {r['group']:<30} | "
            f"{r['final_acc']*100:8.2f}% | {r['best_acc']*100:7.2f}% | {r['elapsed_sec']:5.1f}s"
        )
    print("=" * 92)

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"dynamic_random_{ds_name}_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rank", "algorithm", "group", "final_acc", "best_acc", "final_loss", "elapsed_sec"])
        for idx, r in enumerate(ranked, 1):
            w.writerow(
                [idx, r["algorithm"], r["group"], r["final_acc"], r["best_acc"], r["final_loss"], r["elapsed_sec"]]
            )

    json_path = out_dir / f"dynamic_random_{ds_name}_results.json"
    json_path.write_text(json.dumps(ranked, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved summary to {csv_path} and full per-round logs to {json_path}")


if __name__ == "__main__":
    main()
