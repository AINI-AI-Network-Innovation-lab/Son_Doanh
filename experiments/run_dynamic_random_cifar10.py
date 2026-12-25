"""Experiment runner: Per-Round Random Dynamic Partitioning on CIFAR-10 across multiple FL algorithms.

Runs:
1. Built-in verification suite (same-round sync, inter-round diversity, unified output contract).
2. Side-by-side Flower FL benchmark on CIFAR-10 where every round `t` randomly selects
   (partition_name, transform_name) from PARTITION_REGISTRY x TRANSFORM_REGISTRY —
   synchronized across all K clients and identical across all compared FL algorithms!

Usage:
    .venv/Scripts/python.exe experiments/run_dynamic_random_cifar10.py --rounds 12 --model simplecnn
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import pathlib
import random
import sys
import time
import tomllib
from dataclasses import dataclass
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, RecordDict
from flwr.serverapp.strategy import FedAvg
from flwr.supercore.task_identity import TaskIdentity

from common.app_utils import standard_client_train
from common.dynamic_partition import (
    load_cifar10_test_fast,
    load_dynamic_cifar10_partition,
    select_round_strategy,
)
from common.models import MODEL_REGISTRY, get_model_class
from common.training import get_device, test_model


@dataclass(frozen=True)
class AlgoSpec:
    name: str
    rel_dir: str
    strategy_class: str
    group: str
    strategy_kwargs_from_cfg: dict[str, str]


ALGO_SPECS: dict[str, AlgoSpec] = {
    "FedImp": AlgoSpec(
        "FedImp", "algo/T1_Data_Label_Distribution/FedImp", "FedImp",
        "T1_Data_Label_Distribution", {"tau": "impurity-tau"},
    ),
    "FedLA": AlgoSpec(
        "FedLA", "algo/T1_Data_Label_Distribution/FedLA", "FedLA",
        "T1_Data_Label_Distribution", {"num_classes": "num-classes"},
    ),
    "FedGBE": AlgoSpec(
        "FedGBE", "algo/T2_Loss_Based/FedGBE", "FedGBE",
        "T2_Loss_Based", {"gbe_eps": "gbe-eps"},
    ),
    "FedA2W": AlgoSpec(
        "FedA2W", "algo/T2_Loss_Based/FedA2W", "FedA2W",
        "T2_Loss_Based", {"push_factor": "push-factor", "skew_threshold": "skew-threshold"},
    ),
    "FedAAW": AlgoSpec(
        "FedAAW", "algo/T3_Pre_Update_Gradient/FedAAW", "FedAAW",
        "T3_Pre_Update_Gradient", {"beta": "aaw-beta", "gamma": "aaw-gamma", "eps": "aaw-eps"},
    ),
    "FedAWARE": AlgoSpec(
        "FedAWARE", "algo/T4_Update_Gradient_Alignment/FedAWARE", "FedAWARE",
        "T4_Update_Gradient_Alignment", {"beta": "aware-beta", "fw_iters": "fw-iters"},
    ),
    "FedMGDA+": AlgoSpec(
        "FedMGDA+", "algo/T4_Update_Gradient_Alignment/FedMGDA+", "FedMGDAPlus",
        "T4_Update_Gradient_Alignment", {"epsilon": "mgda-epsilon", "server_lr": "server-lr"},
    ),
    "RegSimAgg": AlgoSpec(
        "RegSimAgg", "algo/T5_Parameter_Cloud/RegSimAgg", "RegSimAgg",
        "T5_Parameter_Cloud", {"window_size": "window-size", "reg_start_round": "reg-start-round"},
    ),
}


class LocalGrid:
    """Minimal Flower Grid adapter to execute real Flower Strategy.configure_train locally."""

    def __init__(self, num_nodes: int) -> None:
        self._node_ids = list(range(num_nodes))

    def get_node_ids(self) -> list[int]:
        return list(self._node_ids)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def verify_dynamic_partition_contracts(num_partitions: int = 10, seed: int = 42) -> None:
    """Run 3 mandatory unit tests before FL training."""
    print("[VERIFY] Running 3 dynamic partitioning unit tests on CIFAR-10...")

    # Test 1: Same-round synchronization across all K clients
    metas = []
    total_examples = 0
    for cid in range(num_partitions):
        tr, va, lbls, meta = load_dynamic_cifar10_partition(
            partition_id=cid, num_partitions=num_partitions, batch_size=64,
            server_round=1, base_seed=seed, schedule_mode="random",
        )
        metas.append(meta)
        total_examples += len(tr.dataset) + len(va.dataset)
        assert len(lbls) == len(tr.dataset)

    p_names = {m["partition_name"] for m in metas}
    t_names = {m["transform_name"] for m in metas}
    assert len(p_names) == 1 and len(t_names) == 1, f"Sync failed: {p_names}, {t_names}"

    # Test 2: Inter-round variation across rounds 1..6
    seen_pairs = set()
    for r in range(1, 7):
        p_n, t_n, _ = select_round_strategy(r, base_seed=seed, schedule_mode="random")
        seen_pairs.add((p_n, t_n))
    assert len(seen_pairs) >= 4, f"Expected diverse random pairs, got {seen_pairs}"

    # Test 3: Unified Output Contract across representative (A, X) combinations
    for p_n in ("balanced_iid", "inner_dirichlet", "fds_embedding", "dirichlet_sinkhorn", "left_tail_overfit"):
        for t_n in ("identity", "gaussian_noise_graded", "rotation_clusters", "brightness_contrast_shift", "heterogeneous_label_noise"):
            tr, _, lbls, _ = load_dynamic_cifar10_partition(
                partition_id=0, num_partitions=num_partitions, batch_size=32,
                server_round=1, base_seed=seed,
                partition_name_override=p_n, transform_name_override=t_n,
            )
            batch = next(iter(tr))
            assert set(batch.keys()) == {"img", "label"}
            assert batch["img"].ndim == 4 and batch["img"].shape[1:] == (3, 32, 32)
            assert batch["img"].dtype == torch.float32
            assert batch["label"].dtype == torch.long
            assert torch.isfinite(batch["img"]).all()
            assert len(lbls) == len(tr.dataset)

    print(
        f"[VERIFY] ALL 3 TESTS PASSED! (Round 1 pair={next(iter(p_names))} + {next(iter(t_names))}, "
        f"total_samples={total_examples}, unique_pairs_in_6_rounds={len(seen_pairs)})"
    )


def _load_app_modules(app_dir: pathlib.Path):
    for mod_name in list(sys.modules):
        if mod_name == "source" or mod_name.startswith("source."):
            del sys.modules[mod_name]
    app_str = str(app_dir)
    if app_str in sys.path:
        sys.path.remove(app_str)
    sys.path.insert(0, app_str)
    try:
        cli = importlib.import_module("source.client_app")
        strat = importlib.import_module("source.strategy")
    finally:
        if app_str in sys.path:
            sys.path.remove(app_str)
    return cli, strat


def _compute_lr(round_idx: int, args: argparse.Namespace) -> float:
    if args.rounds <= 1:
        return args.lr
    progress = (round_idx - 1) / (args.rounds - 1)
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * progress))


def _run_algorithm(
    name: str,
    group: str,
    strategy,
    client_train_fn,
    model_cls,
    initial_state_dict: dict[str, torch.Tensor],
    testloader,
    run_cfg: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    device = get_device()
    grid = LocalGrid(args.num_partitions)
    arrays = ArrayRecord({k: v.clone() for k, v in initial_state_dict.items()})
    node_states = {cid: RecordDict() for cid in range(args.num_partitions)}
    TaskIdentity.run_id = 1
    TaskIdentity.task_id = 1
    TaskIdentity.node_id = 0

    history = []
    t_start = time.perf_counter()

    for rnd in range(1, args.rounds + 1):
        p_name, t_name, r_seed = select_round_strategy(
            server_round=rnd, base_seed=args.seed, schedule_mode=args.schedule_mode
        )
        lr_t = _compute_lr(rnd, args)
        cfg = ConfigRecord({"lr": lr_t, "server-round": rnd})
        TaskIdentity.node_id = 0
        train_msgs = list(strategy.configure_train(rnd, arrays, cfg, grid))

        replies = []
        for msg in train_msgs:
            # Ensure server-round is always injected even for vanilla FedAvg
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
            reply = client_train_fn(msg, ctx)
            replies.append(reply)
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
            f"  [{name:<9}] R{rnd:02d}/{args.rounds:02d} | {p_name:<20} + {t_name:<25} | "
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Per-Round Random Dynamic Partitioning CIFAR-10 Benchmark")
    parser.add_argument(
        "--algos",
        nargs="+",
        default=["FedAvg", "FedImp", "FedLA", "FedGBE", "FedA2W", "FedAAW", "RegSimAgg"],
        help="Algorithms to compare on the exact same per-round random schedule",
    )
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
    args = parser.parse_args()

    device = get_device()
    print(f"=== Dynamic Per-Round FL Benchmark | Device={device} | Model={args.model} | Mode={args.schedule_mode} ===")

    verify_dynamic_partition_contracts(num_partitions=args.num_partitions, seed=args.seed)

    # Print the synchronized schedule so user sees exact (Partition, Transform) per round
    print("\n--- Synchronized Per-Round Schedule (identical across all algorithms) ---")
    for r in range(1, args.rounds + 1):
        p_n, t_n, r_s = select_round_strategy(r, base_seed=args.seed, schedule_mode=args.schedule_mode)
        print(f"  Round {r:02d}: partition={p_n:<20} | transform={t_n:<25} | seed={r_s}")

    set_global_seed(args.seed)
    model_cls = get_model_class(args.model)
    initial_sd = {k: v.detach().cpu().clone() for k, v in model_cls().state_dict().items()}
    testloader = load_cifar10_test_fast(batch_size=256, cifar_stats=False)

    base_run_cfg = {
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
    }

    all_results = []
    for algo_name in args.algos:
        print(f"\n>>> Running {algo_name}...")
        set_global_seed(args.seed)
        if algo_name == "FedAvg":
            strat = FedAvg(fraction_train=1.0, fraction_evaluate=1.0)
            res = _run_algorithm(
                "FedAvg", "Baseline", strat, standard_client_train,
                model_cls, initial_sd, testloader, dict(base_run_cfg), args,
            )
        else:
            spec = ALGO_SPECS[algo_name]
            app_dir = REPO_ROOT / spec.rel_dir
            with open(app_dir / "pyproject.toml", "rb") as f:
                cfg = tomllib.load(f)["tool"]["flwr"]["app"]["config"]
            run_cfg = {**cfg, **base_run_cfg}
            if algo_name == "RegSimAgg":
                run_cfg["window-size"] = args.num_partitions
                run_cfg["reg-start-round"] = max(3, args.rounds // 2)
            cli_mod, strat_mod = _load_app_modules(app_dir)
            strat_cls = getattr(strat_mod, spec.strategy_class)
            strat_kwargs: dict[str, Any] = {"fraction_train": 1.0, "fraction_evaluate": 1.0}
            for param_k, cfg_k in spec.strategy_kwargs_from_cfg.items():
                if cfg_k in run_cfg:
                    strat_kwargs[param_k] = run_cfg[cfg_k]
            res = _run_algorithm(
                spec.name, spec.group, strat_cls(**strat_kwargs), cli_mod.train,
                model_cls, initial_sd, testloader, run_cfg, args,
            )
        all_results.append(res)

    # Sort & print leaderboard
    ranked = sorted(all_results, key=lambda x: x["final_acc"], reverse=True)
    print("\n" + "=" * 86)
    print(f"LEADERBOARD — DYNAMIC {args.schedule_mode.upper()} CIFAR-10 ({args.rounds} ROUNDS, {args.model.upper()})")
    print("=" * 86)
    print(f"{'Rank':<5} | {'Algorithm':<10} | {'Group':<28} | {'Final Acc':>9} | {'Best Acc':>8} | {'Time':>6}")
    print("-" * 86)
    for idx, r in enumerate(ranked, 1):
        print(
            f"{idx:<5} | {r['algorithm']:<10} | {r['group']:<28} | "
            f"{r['final_acc']*100:8.2f}% | {r['best_acc']*100:7.2f}% | {r['elapsed_sec']:5.1f}s"
        )
    print("=" * 86)

    out_dir = REPO_ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    csv_path = out_dir / "dynamic_random_cifar10_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rank", "algorithm", "group", "final_acc", "best_acc", "final_loss", "elapsed_sec"])
        for idx, r in enumerate(ranked, 1):
            w.writerow([idx, r["algorithm"], r["group"], r["final_acc"], r["best_acc"], r["final_loss"], r["elapsed_sec"]])

    json_path = out_dir / "dynamic_random_cifar10_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(ranked, f, indent=2, ensure_ascii=False)
    print(f"Saved summary to {csv_path} and full per-round logs to {json_path}")


if __name__ == "__main__":
    main()
