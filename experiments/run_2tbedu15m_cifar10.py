"""CIFAR-10 / CIFAR-100 FL benchmark runner supporting all 12 (`T1..T6`) algorithms, FedAvg, MOON, and GeminiSelector.

Supports all 12 candidate algorithms across `T1..T6` on shared backbones (`resnet18`, `resnet20`,
`simplecnn`, `splitcnn`, `contrastivecnn`) and on both **CIFAR-10 (`10` classes)** and
**CIFAR-100 (`100` classes)**:
  - Baselines                  : `FedAvg` (`--include-fedavg`), `MOON` (`--include-moon`), or both (`--include-baselines`)
  - T1_Data_Label_Distribution : 1. FedDisco, 2. FedImp, 3. FedLA
  - T2_Loss_Based              : 4. FedGBE,   5. FedA2W
  - T3_Pre_Update_Gradient     : 6. FedAAW
  - T4_Update_Gradient_Alignment: 7. FedAWARE, 8. FedAWA, 9. FedMGDA+
  - T5_Parameter_Cloud         : 10. RegSimAgg, 11. FedCW
  - T6_Last_Layer_Geometry     : 12. ShapFed-WA
  - LLM Meta-Selector          : `GeminiSelector` (`--include-gemini`)
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import os
import pathlib
import random
import sys
import time
import tomllib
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
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, RecordDict
from flwr.supercore.task_identity import TaskIdentity

from common.data import load_cifar10_centralized
from common.dynamic_partition import (
    SUPPORTED_DATASETS,
    get_dataset_num_classes,
    normalize_dataset_name,
    select_round_strategy,
)
from common.models import MODEL_REGISTRY, get_model_class
from common.training import get_device, test_model
from experiments.algo12_executor import (
    DynamicGeminiStrategyRouter,
    LocalFlowerGrid,
    build_algo12_strategy_and_cfg,
    build_client_train_fn_for_algo,
    build_fedavg_baseline,
    build_moon_baseline,
    build_moon_client_train_fn,
)
from llm_selector.algo_catalog import ALL12_CATALOG, AlgoEntry
from llm_selector.claude_client import (
    DEFAULT_CLAUDE_MODEL,
    create_llm_selector,
    resolve_llm_provider_and_model,
)
from llm_selector.gemini_client import DEFAULT_GEMINI_MODEL

LEGACY_8_NAMES = {
    "FedImp",
    "FedLA",
    "FedGBE",
    "FedA2W",
    "FedAAW",
    "FedAWARE",
    "FedMGDA+",
    "RegSimAgg",
}


def set_global_seed(seed: int) -> None:
    """Make Python, NumPy, and PyTorch runs reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _clear_source_modules() -> None:
    for mod_name in list(sys.modules.keys()):
        if mod_name == "source" or mod_name.startswith("source."):
            sys.modules.pop(mod_name, None)


def _load_legacy_app_modules(app_dir: pathlib.Path):
    app_str = str(app_dir)
    sys.path.insert(0, app_str)
    _clear_source_modules()
    try:
        cli_mod = importlib.import_module("source.client_app")
        strat_mod = importlib.import_module("source.strategy")
        task_mod = importlib.import_module("source.task")
        return cli_mod, strat_mod, task_mod
    finally:
        if app_str in sys.path:
            sys.path.remove(app_str)


def _make_base_run_cfg(args: argparse.Namespace) -> dict[str, Any]:
    ds_name = normalize_dataset_name(args.dataset_name)
    return {
        "dataset-name": ds_name,
        "num-classes": get_dataset_num_classes(ds_name),
        "num-server-rounds": args.rounds,
        "num-partitions": args.num_partitions,
        "fraction-train": args.fraction_train,
        "fraction-evaluate": args.fraction_evaluate,
        "local-epochs": args.local_epochs,
        "learning-rate": args.lr,
        "batch-size": args.batch_size,
        "dataset-alpha": args.alpha,
        "seed": args.seed,
        "model-name": args.model,
        "weight-decay": args.weight_decay,
        "data-augment": args.augment,
        "cifar-stats": args.augment,
        "dynamic-partition": args.dynamic_partition,
        "dynamic-schedule-mode": args.dynamic_schedule_mode,
        "moon-mu": args.moon_mu,
        "moon-temperature": args.moon_temp,
    }


def _round_lr(srv_round: int, args: argparse.Namespace) -> float:
    """Compute round-level learning rate from schedule."""
    if args.lr_schedule == "cosine":
        if args.rounds <= 1:
            return float(args.lr)
        ratio = float(srv_round - 1) / float(args.rounds - 1)
        return float(
            args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * ratio))
        )
    if args.lr_schedule == "exp":
        return float(max(args.min_lr, args.lr * (args.lr_decay ** (srv_round - 1))))
    return float(args.lr)


def _run_rounds(
    name: str,
    group: str,
    rel_dir: str,
    strategy: Any,
    client_train_fn: Any,
    model_cls: Any,
    initial_state_dict: dict[str, torch.Tensor],
    central_testloader: Any,
    run_cfg: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Execute `args.rounds` synchronous FL rounds and evaluate on central test set."""
    grid = LocalFlowerGrid(args.num_partitions)
    device = get_device()
    node_states = {cid: RecordDict() for cid in range(args.num_partitions)}

    model = model_cls()
    cur_sd = {k: v.clone() for k, v in initial_state_dict.items()}
    if set(cur_sd.keys()) == set(model.state_dict().keys()):
        model.load_state_dict(cur_sd)
    cur_arrays = ArrayRecord(model.state_dict())

    TaskIdentity.run_id = 1
    TaskIdentity.task_id = 1
    history: list[dict[str, Any]] = []

    eval_loss0, eval_acc0 = test_model(model, central_testloader, device)
    print(
        f"[{name}] Round 0 (init) | test_acc={eval_acc0 * 100:.2f}% | "
        f"test_loss={eval_loss0:.4f}"
    )

    t_start = time.perf_counter()
    for srv_round in range(1, args.rounds + 1):
        t0 = time.perf_counter()
        cur_lr = _round_lr(srv_round, args)
        TaskIdentity.node_id = 0
        cfg = ConfigRecord({"lr": cur_lr, "server-round": srv_round})
        msgs = list(strategy.configure_train(srv_round, cur_arrays, cfg, grid))

        replies: list[Message] = []
        for msg in msgs:
            if "server-round" not in msg.content["config"]:
                msg.content["config"]["server-round"] = srv_round
            nid = int(msg.metadata.dst_node_id)
            TaskIdentity.node_id = nid
            ctx = Context(
                run_id=1,
                node_id=nid,
                node_config={"partition-id": nid, "num-partitions": args.num_partitions},
                state=node_states[nid],
                run_config=run_cfg,
            )
            replies.append(client_train_fn(msg, ctx))

        TaskIdentity.node_id = 0
        agg_arrays, agg_metrics = strategy.aggregate_train(srv_round, replies)
        if agg_arrays is None:
            raise RuntimeError(f"{name} returned None ArrayRecord at round {srv_round}")
        cur_arrays = agg_arrays

        eval_model = model_cls()
        eval_model.load_state_dict(cur_arrays.to_torch_state_dict())
        test_loss, test_acc = test_model(eval_model, central_testloader, device)
        elapsed = time.perf_counter() - t0
        train_loss = float(agg_metrics.get("train_loss", 0.0)) if agg_metrics else 0.0

        round_entry: dict[str, Any] = {
            "round": srv_round,
            "lr": round(cur_lr, 6),
            "train_loss": train_loss,
            "test_loss": float(test_loss),
            "test_acc": float(test_acc),
            "round_time_sec": round(elapsed, 3),
        }
        dyn_tag = ""
        if args.dynamic_partition:
            p_name, t_name, _ = select_round_strategy(
                server_round=srv_round,
                base_seed=args.seed,
                schedule_mode=args.dynamic_schedule_mode,
            )
            round_entry["partition_name"] = p_name
            round_entry["transform_name"] = t_name
            dyn_tag = f" | data={p_name}+{t_name}"

        history.append(round_entry)
        print(
            f"[{name}] Round {srv_round:02d}/{args.rounds} | lr={cur_lr:.4f} | "
            f"train_loss={train_loss:.4f} | test_acc={test_acc * 100:.2f}% | "
            f"test_loss={test_loss:.4f}{dyn_tag} | {elapsed:.2f}s"
        )

    total_time = time.perf_counter() - t_start
    return {
        "name": name,
        "group": group,
        "rel_dir": rel_dir,
        "final_test_acc": history[-1]["test_acc"],
        "best_test_acc": max(r["test_acc"] for r in history),
        "final_test_loss": history[-1]["test_loss"],
        "total_time_sec": round(total_time, 2),
        "history": history,
    }


def _resolve_bound_model_cls(args: argparse.Namespace) -> Any:
    num_classes = get_dataset_num_classes(args.dataset_name)
    return get_model_class(args.model, num_classes=num_classes)


def run_algo12_trial(
    entry: AlgoEntry,
    initial_state_dict: dict[str, torch.Tensor],
    common_testloader: Any,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Run one CIFAR-10 / CIFAR-100 FL trial for one of the 12 `T1..T6` algorithms."""
    base_run_cfg = _make_base_run_cfg(args)
    set_global_seed(args.seed)
    model_cls = _resolve_bound_model_cls(args)
    strategy, run_cfg = build_algo12_strategy_and_cfg(
        entry,
        base_run_cfg,
        seed=args.seed,
        fraction_train=args.fraction_train,
        fraction_evaluate=args.fraction_evaluate,
        reg_window_size=args.reg_window_size,
        mgda_server_lr=args.mgda_server_lr,
    )
    train_fn = build_client_train_fn_for_algo(entry.algo_id, model_cls=model_cls)
    return _run_rounds(
        name=entry.name,
        group=entry.group,
        rel_dir=entry.rel_dir,
        strategy=strategy,
        client_train_fn=train_fn,
        model_cls=model_cls,
        initial_state_dict=initial_state_dict,
        central_testloader=common_testloader,
        run_cfg=run_cfg,
        args=args,
    )


def run_fedavg_reference(
    initial_state_dict: dict[str, torch.Tensor],
    central_testloader: Any,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Run standard FedAvg on the shared backbone."""
    run_cfg = _make_base_run_cfg(args)
    set_global_seed(args.seed)
    model_cls = _resolve_bound_model_cls(args)
    strategy = build_fedavg_baseline(args.fraction_train, args.fraction_evaluate)
    train_fn = build_client_train_fn_for_algo(None, model_cls=model_cls)
    return _run_rounds(
        name="FedAvg",
        group="Baseline",
        rel_dir="common/FedAvg",
        strategy=strategy,
        client_train_fn=train_fn,
        model_cls=model_cls,
        initial_state_dict=initial_state_dict,
        central_testloader=central_testloader,
        run_cfg=run_cfg,
        args=args,
    )


def run_moon_reference(
    initial_state_dict: dict[str, torch.Tensor],
    central_testloader: Any,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Run canonical MOON (Li et al., CVPR 2021) on the shared backbone."""
    run_cfg = _make_base_run_cfg(args)
    set_global_seed(args.seed)
    model_cls = _resolve_bound_model_cls(args)
    strategy = build_moon_baseline(
        moon_mu=args.moon_mu,
        temperature=args.moon_temp,
        fraction_train=args.fraction_train,
        fraction_evaluate=args.fraction_evaluate,
    )
    train_fn = build_moon_client_train_fn(model_cls=model_cls)
    return _run_rounds(
        name="MOON",
        group=f"Baseline(mu={args.moon_mu:g})",
        rel_dir="algo/Baseline/MOON",
        strategy=strategy,
        client_train_fn=train_fn,
        model_cls=model_cls,
        initial_state_dict=initial_state_dict,
        central_testloader=central_testloader,
        run_cfg=run_cfg,
        args=args,
    )


def run_fedadp_legacy_trial(
    initial_state_dict: dict[str, torch.Tensor],
    legacy_testloader: Any,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Run optional `Baseline/FedAdp` using its built-in LeNet-5 `Net` (CIFAR-10 only)."""
    if normalize_dataset_name(args.dataset_name) != "cifar10":
        raise ValueError("Legacy FedAdp built-in LeNet-5 only supports CIFAR-10 (10 classes)")
    rel_dir = "algo/Baseline/FedAdp"
    app_dir = REPO_ROOT / rel_dir
    base_cfg = dict(
        tomllib.loads((app_dir / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["flwr"]["app"].get("config", {})
    )
    run_cfg = {**base_cfg, **_make_base_run_cfg(args)}
    set_global_seed(args.seed)
    cli_mod, strat_mod, task_mod = _load_legacy_app_modules(app_dir)
    strat = strat_mod.FedAdp(
        fraction_train=float(args.fraction_train),
        fraction_evaluate=float(args.fraction_evaluate),
        decrease_speed=float(run_cfg.get("decrease-speed", 5.0)),
    )
    return _run_rounds(
        name="FedAdp",
        group="Baseline",
        rel_dir=rel_dir,
        strategy=strat,
        client_train_fn=cli_mod.train,
        model_cls=task_mod.Net,
        initial_state_dict=initial_state_dict,
        central_testloader=legacy_testloader,
        run_cfg=run_cfg,
        args=args,
    )


def run_llm_selector_trial(
    provider: str,
    req_model: str | None,
    initial_state_dict: dict[str, torch.Tensor],
    central_testloader: Any,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Run Claude/Gemini-selected FL trial (1 selection at t=0 for static, or per-round for --dynamic-partition)."""
    base_run_cfg = _make_base_run_cfg(args)
    set_global_seed(args.seed)
    model_cls = _resolve_bound_model_cls(args)
    device = get_device()
    grid = LocalFlowerGrid(args.num_partitions)
    node_states = {cid: RecordDict() for cid in range(args.num_partitions)}

    cur_arrays = ArrayRecord({k: v.clone() for k, v in initial_state_dict.items()})
    eff_prov, eff_m = resolve_llm_provider_and_model(provider, req_model)
    sel_label = "ClaudeSelector" if eff_prov == "claude" else "GeminiSelector"
    selector = create_llm_selector(
        provider=eff_prov,
        model=eff_m,
        use_cache=not args.no_cache,
    )
    router = DynamicGeminiStrategyRouter(
        base_run_cfg=base_run_cfg,
        model_cls=model_cls,
        selector=selector,
        llm_provider=eff_prov,
        llm_model=selector.model,
        dataset_path=args.dataset,
        retrieval_mode=args.retrieval_mode,
        top_k_examples=args.top_k_examples,
        reselect_every_round=bool(args.dynamic_partition),
        seed=args.seed,
        fraction_train=args.fraction_train,
        fraction_evaluate=args.fraction_evaluate,
        reg_window_size=args.reg_window_size,
        mgda_server_lr=args.mgda_server_lr,
    )

    TaskIdentity.run_id = 1
    TaskIdentity.task_id = 1
    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    for srv_round in range(1, args.rounds + 1):
        t0 = time.perf_counter()
        cur_lr = _round_lr(srv_round, args)
        cur_arrays, agg_metrics, decision = router.run_one_round(
            server_round=srv_round,
            arrays=cur_arrays,
            lr=cur_lr,
            grid=grid,
            node_states=node_states,
            task_identity_cls=TaskIdentity,
        )
        eval_model = model_cls()
        eval_model.load_state_dict(cur_arrays.to_torch_state_dict())
        test_loss, test_acc = test_model(eval_model, central_testloader, device)
        elapsed = time.perf_counter() - t0
        train_loss = float(agg_metrics.get("train_loss", 0.0)) if agg_metrics else 0.0

        chosen_id = decision["selected_algo_id"]
        chosen_name = decision["selected_algo_name"]
        history.append(
            {
                "round": srv_round,
                "lr": round(cur_lr, 6),
                "selected_algo_id": chosen_id,
                "selected_algo_name": chosen_name,
                "partition_name": decision["partition_name"],
                "transform_name": decision["transform_name"],
                "train_loss": train_loss,
                "test_loss": float(test_loss),
                "test_acc": float(test_acc),
                "round_time_sec": round(elapsed, 3),
            }
        )
        print(
            f"[{sel_label}->{chosen_name}] Round {srv_round:02d}/{args.rounds} | lr={cur_lr:.4f} | "
            f"train_loss={train_loss:.4f} | test_acc={test_acc * 100:.2f}% | "
            f"test_loss={test_loss:.4f} | {elapsed:.2f}s"
        )

    total_time = time.perf_counter() - t_start
    return {
        "name": sel_label,
        "group": f"LLM_Selector({selector.model})",
        "rel_dir": f"llm_selector/{eff_prov}_client.py",
        "final_test_acc": history[-1]["test_acc"],
        "best_test_acc": max(r["test_acc"] for r in history),
        "final_test_loss": history[-1]["test_loss"],
        "total_time_sec": round(total_time, 2),
        "history": history,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CIFAR-10 / CIFAR-100 FL benchmark runner across all 12 (T1..T6) algorithms + FedAvg + MOON + GeminiSelector"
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
        help="Subset of algorithm names to run (default: all 12 T1..T6 algorithms)",
    )
    parser.add_argument("--all-12", action="store_true", help="Run all 12 T1..T6 algorithms")
    parser.add_argument("--legacy-8", action="store_true", help="Restrict default list to earlier 8 subset")
    parser.add_argument("--include-fedavg", action="store_true", help="Also include standard FedAvg baseline")
    parser.add_argument("--include-moon", action="store_true", help="Also include canonical MOON baseline")
    parser.add_argument(
        "--include-baselines",
        action="store_true",
        help="Shortcut enabling both --include-fedavg and --include-moon",
    )
    parser.add_argument("--provider", choices=["claude", "anthropic", "gemini", "auto"], default="claude")
    parser.add_argument("--include-fedadp", action="store_true", help="Also include legacy FedAdp (CIFAR-10 only)")
    parser.add_argument(
        "--include-claude",
        "--include-llm",
        dest="include_claude",
        action="store_true",
        help="Also include ClaudeSelector using ANTHROPIC_API_KEY",
    )
    parser.add_argument("--include-gemini", action="store_true", help="Also include GeminiSelector using GEMINI_API_KEY")
    parser.add_argument("--moon-mu", type=float, default=1.0, help="MOON contrastive loss weight mu (default: 1.0)")
    parser.add_argument("--moon-temp", type=float, default=0.5, help="MOON contrastive temperature tau (default: 0.5)")
    parser.add_argument("--llm-model", "--claude-model", dest="llm_model", type=str, default=None)
    parser.add_argument("--gemini-model", type=str, default=DEFAULT_GEMINI_MODEL)
    parser.add_argument("--dataset", type=str, default=None, help="Reference 550-sample JSONL path")
    parser.add_argument("--retrieval-mode", choices=["knn", "all", "stratified"], default="knn")
    parser.add_argument("--top-k-examples", type=int, default=60)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--model", choices=sorted(MODEL_REGISTRY.keys()), default="resnet18")
    parser.add_argument("--rounds", type=int, default=60)
    parser.add_argument("--num-partitions", type=int, default=10)
    parser.add_argument("--fraction-train", type=float, default=1.0)
    parser.add_argument("--fraction-evaluate", type=float, default=1.0)
    parser.add_argument("--local-epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--lr-schedule", choices=["constant", "cosine", "exp"], default="cosine")
    parser.add_argument("--min-lr", type=float, default=0.001)
    parser.add_argument("--lr-decay", type=float, default=0.99)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--no-augment", dest="augment", action="store_false")
    parser.set_defaults(augment=True)
    parser.add_argument("--reg-window-size", type=int, default=None)
    parser.add_argument("--mgda-server-lr", type=float, default=None)
    parser.add_argument("--dynamic-partition", action="store_true")
    parser.add_argument("--dynamic-schedule-mode", choices=["random", "cyclic", "phased"], default="random")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ds_name = normalize_dataset_name(args.dataset_name)
    num_classes = get_dataset_num_classes(ds_name)

    run_fedavg = bool(args.include_fedavg or args.include_baselines)
    run_moon = bool(args.include_moon or args.include_baselines)
    run_claude = bool(args.include_claude)
    run_gemini = bool(args.include_gemini)

    cuda_ok = torch.cuda.is_available()
    device_desc = torch.cuda.get_device_name(0) if cuda_ok else "CPU only (no CUDA device)"
    print(f"PyTorch: {torch.__version__} | CUDA available: {cuda_ok} | Device: {device_desc}")
    dyn_desc = (
        f"dynamic({args.dynamic_schedule_mode})" if args.dynamic_partition else f"alpha={args.alpha}"
    )
    print(
        f"Config: dataset={ds_name.upper()} (C={num_classes}) | model={args.model} | rounds={args.rounds} | "
        f"epochs={args.local_epochs} | bs={args.batch_size} | lr={args.lr} ({args.lr_schedule}) | "
        f"wd={args.weight_decay} | augment={args.augment} | {dyn_desc}"
    )

    if args.legacy_8 and not args.all_12:
        entries = [e for e in ALL12_CATALOG if e.name in LEGACY_8_NAMES]
    else:
        entries = list(ALL12_CATALOG)

    if args.algos:
        wanted = {a.lower() for a in args.algos}
        if "fedavg" in wanted:
            run_fedavg = True
        if "moon" in wanted:
            run_moon = True
        if "claudeselector" in wanted or "llmselector" in wanted:
            run_claude = True
        if "geminiselector" in wanted:
            run_gemini = True
        entries = [e for e in ALL12_CATALOG if e.name.lower() in wanted]

    print(f"Selected T1..T6 algorithms ({len(entries)}):")
    for idx, e in enumerate(entries, 1):
        print(f"  {idx:2d}. #{e.algo_id:02d} {e.name:<11s} [{e.rel_dir}] ({e.group})")
    if run_fedavg:
        print("  + FedAvg reference baseline")
    if run_moon:
        print(f"  + MOON reference baseline (mu={args.moon_mu:g}, tau={args.moon_temp:g})")
    if args.include_fedadp:
        print("  + FedAdp legacy baseline (LeNet-5)")
    if run_claude:
        print(f"  + ClaudeSelector ({args.llm_model or DEFAULT_CLAUDE_MODEL}, retrieval={args.retrieval_mode})")
    if run_gemini:
        print(f"  + GeminiSelector ({args.gemini_model}, retrieval={args.retrieval_mode})")

    if args.require_gpu and not cuda_ok:
        raise RuntimeError(
            "CUDA GPU is required (--require-gpu) but torch.cuda.is_available() is False."
        )

    model_cls = _resolve_bound_model_cls(args)
    if args.dry_run:
        central_loader = load_cifar10_centralized(
            batch_size=128, cifar_stats=args.augment, dataset_name=ds_name
        )
        base_cfg = _make_base_run_cfg(args)
        for e in entries:
            build_algo12_strategy_and_cfg(e, base_cfg, seed=args.seed)
        model_params = sum(p.numel() for p in model_cls().parameters())
        print(
            f"Dry-run OK: dataset={ds_name.upper()} (C={num_classes}) | model={args.model} ({model_params:,} params) | "
            f"central test={len(central_loader.dataset)} samples | "
            f"{len(entries)} T1..T6 strategies instantiated cleanly."
        )
        return

    set_global_seed(args.seed)
    initial_sd = {k: v.detach().cpu().clone() for k, v in model_cls().state_dict().items()}
    common_testloader = load_cifar10_centralized(
        batch_size=256, cifar_stats=args.augment, dataset_name=ds_name
    )
    legacy_testloader = (
        load_cifar10_centralized(batch_size=256, cifar_stats=False, dataset_name=ds_name)
        if args.augment and args.include_fedadp
        else common_testloader
    )

    all_results: list[dict[str, Any]] = []
    if run_fedavg:
        all_results.append(run_fedavg_reference(initial_sd, common_testloader, args))
    if run_moon:
        all_results.append(run_moon_reference(initial_sd, common_testloader, args))
    if run_claude:
        all_results.append(run_llm_selector_trial(args.provider, args.llm_model, initial_sd, common_testloader, args))
    if run_gemini:
        all_results.append(run_llm_selector_trial("gemini", args.gemini_model, initial_sd, common_testloader, args))
    for entry in entries:
        all_results.append(run_algo12_trial(entry, initial_sd, common_testloader, args))
    if args.include_fedadp:
        all_results.append(run_fedadp_legacy_trial(initial_sd, legacy_testloader, args))

    stamp = time.strftime("%Y%m%d_%H%M%S")
    regime_tag = f"dyn_{args.dynamic_schedule_mode}" if args.dynamic_partition else f"alpha{args.alpha}"
    out_dir = REPO_ROOT / "outputs" / f"all12_{ds_name}_{args.model}_{regime_tag}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "results.json"
    json_path.write_text(
        json.dumps({"args": vars(args), "results": all_results}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    csv_path = out_dir / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "name",
                "group",
                "final_test_acc",
                "best_test_acc",
                "final_test_loss",
                "total_time_sec",
            ],
        )
        writer.writeheader()
        for r in all_results:
            writer.writerow({k: r[k] for k in writer.fieldnames})

    print(f"\nSaved benchmark results to: {out_dir}")


if __name__ == "__main__":
    main()
