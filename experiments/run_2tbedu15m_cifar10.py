"""Trial benchmark script on CIFAR-10 for Selected algorithms uploaded by 2tbedu15m@gmail.com.

Selected algorithms (8 CHON) authored/uploaded by 2tbedu15m@gmail.com:
  1. FedImp     (T1_Data_Label_Distribution/FedImp)
  2. FedLA      (T1_Data_Label_Distribution/FedLA)
  3. FedGBE     (T2_Loss_Based/FedGBE)
  4. FedA2W     (T2_Loss_Based/FedA2W)
  5. FedAAW     (T3_Pre_Update_Gradient/FedAAW)
  6. FedAWARE   (T4_Update_Gradient_Alignment/FedAWARE)
  7. FedMGDA+   (T4_Update_Gradient_Alignment/FedMGDA+)
  8. RegSimAgg  (T5_Parameter_Cloud/RegSimAgg)

Optional baseline uploaded by 2tbedu15m@gmail.com (--include-fedadp):
  9. FedAdp     (Baseline/FedAdp)

Default "max option" uses CIFAR-10 ResNet-18, RandomCrop+Flip augmentation,
CIFAR-10 per-channel normalization, weight_decay=5e-4, batch_size=64,
local_epochs=3, 60 rounds with cosine LR decay (0.05 -> 0.001), and cached RAM
tensors for high-throughput GPU runs.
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
from dataclasses import dataclass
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
from flwr.serverapp.strategy import FedAvg
from flwr.supercore.task_identity import TaskIdentity

from common.app_utils import standard_client_train
from common.data import load_cifar10_centralized
from common.dynamic_partition import select_round_strategy
from common.models import MODEL_REGISTRY, get_model_class
from common.training import get_device, test_model


@dataclass(frozen=True)
class AlgoSpec:
    """Metadata and strategy factory configuration for a repo algorithm."""

    name: str
    rel_dir: str
    strategy_class: str
    group: str
    strategy_kwargs_from_cfg: dict[str, str]
    uses_common_client: bool = True


SELECTED_2TBEDU15M_ALGOS: list[AlgoSpec] = [
    AlgoSpec(
        name="FedImp",
        rel_dir="algo/T1_Data_Label_Distribution/FedImp",
        strategy_class="FedImp",
        group="T1_Data_Label_Distribution",
        strategy_kwargs_from_cfg={"tau": "impurity-tau"},
    ),
    AlgoSpec(
        name="FedLA",
        rel_dir="algo/T1_Data_Label_Distribution/FedLA",
        strategy_class="FedLA",
        group="T1_Data_Label_Distribution",
        strategy_kwargs_from_cfg={"num_classes": "num-classes"},
    ),
    AlgoSpec(
        name="FedGBE",
        rel_dir="algo/T2_Loss_Based/FedGBE",
        strategy_class="FedGBE",
        group="T2_Loss_Based",
        strategy_kwargs_from_cfg={"gbe_eps": "gbe-eps"},
    ),
    AlgoSpec(
        name="FedA2W",
        rel_dir="algo/T2_Loss_Based/FedA2W",
        strategy_class="FedA2W",
        group="T2_Loss_Based",
        strategy_kwargs_from_cfg={
            "push_factor": "push-factor",
            "skew_threshold": "skew-threshold",
        },
    ),
    AlgoSpec(
        name="FedAAW",
        rel_dir="algo/T3_Pre_Update_Gradient/FedAAW",
        strategy_class="FedAAW",
        group="T3_Pre_Update_Gradient",
        strategy_kwargs_from_cfg={
            "beta": "aaw-beta",
            "gamma": "aaw-gamma",
            "eps": "aaw-eps",
        },
    ),
    AlgoSpec(
        name="FedAWARE",
        rel_dir="algo/T4_Update_Gradient_Alignment/FedAWARE",
        strategy_class="FedAWARE",
        group="T4_Update_Gradient_Alignment",
        strategy_kwargs_from_cfg={
            "momentum_alpha": "momentum-alpha",
            "server_lr": "server-lr",
            "frank_wolfe_iters": "frank-wolfe-iters",
        },
    ),
    AlgoSpec(
        name="FedMGDA+",
        rel_dir="algo/T4_Update_Gradient_Alignment/FedMGDA+",
        strategy_class="FedMGDAPlus",
        group="T4_Update_Gradient_Alignment",
        strategy_kwargs_from_cfg={
            "epsilon": "epsilon",
            "server_lr": "server-lr",
        },
    ),
    AlgoSpec(
        name="RegSimAgg",
        rel_dir="algo/T5_Parameter_Cloud/RegSimAgg",
        strategy_class="RegSimAgg",
        group="T5_Parameter_Cloud",
        strategy_kwargs_from_cfg={
            "window_size": "window-size",
            "reg_start_round": "reg-start-round",
            "reg_eps": "reg-eps",
            "seed": "seed",
        },
    ),
]

FEDADP_SPEC = AlgoSpec(
    name="FedAdp",
    rel_dir="algo/Baseline/FedAdp",
    strategy_class="FedAdp",
    group="Baseline",
    strategy_kwargs_from_cfg={"decrease_speed": "decrease-speed"},
    uses_common_client=False,
)


class LocalSimulationGrid:
    """Minimal synchronous Flower Grid for single-process GPU simulation."""

    def __init__(self, num_partitions: int) -> None:
        self._node_ids = list(range(num_partitions))

    def get_node_ids(self) -> list[int]:
        return list(self._node_ids)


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


def _load_app_modules(app_dir: pathlib.Path):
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


def _read_app_config(app_dir: pathlib.Path) -> dict[str, Any]:
    toml_path = app_dir / "pyproject.toml"
    data = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    return dict(data["tool"]["flwr"]["app"].get("config", {}))


def _make_context(node_id: int, num_partitions: int, run_cfg: dict[str, Any]) -> Context:
    return Context(
        run_id=1,
        node_id=node_id,
        node_config={"partition-id": node_id, "num-partitions": num_partitions},
        state=RecordDict(),
        run_config=run_cfg,
    )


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
    strategy,
    client_train_fn,
    model_cls: type[torch.nn.Module],
    initial_state_dict: dict[str, torch.Tensor],
    central_testloader,
    run_cfg: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Execute ``args.rounds`` synchronous FL rounds and evaluate on central CIFAR-10 test set."""
    grid = LocalSimulationGrid(args.num_partitions)
    device = get_device()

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
            ctx = _make_context(nid, args.num_partitions, run_cfg)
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


def run_algorithm_trial(
    spec: AlgoSpec,
    initial_state_dict: dict[str, torch.Tensor],
    common_testloader,
    legacy_testloader,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Run one CIFAR-10 FL trial for ``spec`` and return metrics history."""
    app_dir = REPO_ROOT / spec.rel_dir
    base_cfg = _read_app_config(app_dir)
    run_cfg = {
        **base_cfg,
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
    }

    if spec.name == "RegSimAgg" and args.reg_window_size is not None:
        run_cfg["window-size"] = args.reg_window_size
    if spec.name == "FedMGDA+" and args.mgda_server_lr is not None:
        run_cfg["server-lr"] = args.mgda_server_lr

    set_global_seed(args.seed)
    cli_mod, strat_mod, task_mod = _load_app_modules(app_dir)
    strategy_cls = getattr(strat_mod, spec.strategy_class)

    strat_kwargs: dict[str, Any] = {
        "fraction_train": float(run_cfg["fraction-train"]),
        "fraction_evaluate": float(run_cfg["fraction-evaluate"]),
    }
    for param_name, cfg_key in spec.strategy_kwargs_from_cfg.items():
        if cfg_key in run_cfg:
            strat_kwargs[param_name] = run_cfg[cfg_key]

    model_cls = get_model_class(args.model) if spec.uses_common_client else task_mod.Net
    eval_loader = common_testloader if spec.uses_common_client else legacy_testloader

    return _run_rounds(
        name=spec.name,
        group=spec.group,
        rel_dir=spec.rel_dir,
        strategy=strategy_cls(**strat_kwargs),
        client_train_fn=cli_mod.train,
        model_cls=model_cls,
        initial_state_dict=initial_state_dict,
        central_testloader=eval_loader,
        run_cfg=run_cfg,
        args=args,
    )


def run_fedavg_reference(
    initial_state_dict: dict[str, torch.Tensor],
    central_testloader,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Run standard FedAvg using shared ``common.app_utils.standard_client_train``."""
    run_cfg = {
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
    }
    set_global_seed(args.seed)
    strategy = FedAvg(
        fraction_train=float(args.fraction_train),
        fraction_evaluate=float(args.fraction_evaluate),
    )
    return _run_rounds(
        name="FedAvg",
        group="Baseline",
        rel_dir="common/FedAvg",
        strategy=strategy,
        client_train_fn=standard_client_train,
        model_cls=get_model_class(args.model),
        initial_state_dict=initial_state_dict,
        central_testloader=central_testloader,
        run_cfg=run_cfg,
        args=args,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CIFAR-10 trial runner for Selected algorithms uploaded by 2tbedu15m@gmail.com"
    )
    parser.add_argument(
        "--algos",
        nargs="+",
        default=None,
        help="Subset of algorithm names to run (default: all 8 selected 2tbedu15m algorithms)",
    )
    parser.add_argument(
        "--include-fedadp",
        action="store_true",
        help="Also include Baseline FedAdp (uses its own LeNet-5 Net architecture)",
    )
    parser.add_argument(
        "--include-fedavg",
        action="store_true",
        help="Also include standard FedAvg baseline for reference comparison",
    )
    parser.add_argument(
        "--model",
        choices=sorted(MODEL_REGISTRY.keys()),
        default="resnet18",
        help="Backbone model (default: resnet18 for max CIFAR-10 accuracy)",
    )
    parser.add_argument("--rounds", type=int, default=60, help="Number of FL rounds")
    parser.add_argument("--num-partitions", type=int, default=10, help="Total clients")
    parser.add_argument("--fraction-train", type=float, default=1.0, help="Client sample fraction")
    parser.add_argument("--fraction-evaluate", type=float, default=1.0, help="Eval sample fraction")
    parser.add_argument("--local-epochs", type=int, default=3, help="Local SGD epochs per round")
    parser.add_argument("--lr", type=float, default=0.05, help="Initial client SGD learning rate")
    parser.add_argument(
        "--lr-schedule",
        choices=["constant", "cosine", "exp"],
        default="cosine",
        help="Per-round learning rate schedule",
    )
    parser.add_argument("--min-lr", type=float, default=0.001, help="Minimum LR for cosine/exp")
    parser.add_argument("--lr-decay", type=float, default=0.99, help="Decay factor for exp schedule")
    parser.add_argument("--weight-decay", type=float, default=5e-4, help="SGD weight decay")
    parser.add_argument("--batch-size", type=int, default=64, help="Local mini-batch size")
    parser.add_argument("--alpha", type=float, default=0.5, help="Dirichlet Non-IID alpha")
    parser.add_argument(
        "--no-augment",
        dest="augment",
        action="store_false",
        help="Disable RandomCrop(32, padding=4) + RandomHorizontalFlip + CIFAR-10 stats norm",
    )
    parser.set_defaults(augment=True)
    parser.add_argument(
        "--reg-window-size",
        type=int,
        default=None,
        help="Override RegSimAgg sliding-window size (default: 5 from pyproject.toml)",
    )
    parser.add_argument(
        "--mgda-server-lr",
        type=float,
        default=None,
        help="Override FedMGDA+ server learning rate (default: 1.0 from pyproject.toml)",
    )
    parser.add_argument(
        "--dynamic-partition",
        action="store_true",
        help="Pick a fresh (partition, transform) pair per round from the 11x5 registries",
    )
    parser.add_argument(
        "--dynamic-schedule-mode",
        choices=["random", "cyclic", "phased"],
        default="random",
        help="Per-round selection schedule when --dynamic-partition is enabled (default: random)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Force offline HuggingFace cache without network access",
    )
    parser.add_argument(
        "--require-gpu",
        action="store_true",
        help="Abort immediately if CUDA GPU is not available",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate environment, GPU status, CIFAR-10 cache, and imports without running training",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    cuda_ok = torch.cuda.is_available()
    device_desc = torch.cuda.get_device_name(0) if cuda_ok else "CPU only (no CUDA device)"
    print(f"PyTorch: {torch.__version__} | CUDA available: {cuda_ok} | Device: {device_desc}")
    dyn_desc = (
        f"dynamic({args.dynamic_schedule_mode})" if args.dynamic_partition else f"alpha={args.alpha}"
    )
    print(
        f"Config: model={args.model} | rounds={args.rounds} | epochs={args.local_epochs} | "
        f"bs={args.batch_size} | lr={args.lr} ({args.lr_schedule}) | wd={args.weight_decay} | "
        f"augment={args.augment} | {dyn_desc}"
    )

    specs = list(SELECTED_2TBEDU15M_ALGOS)
    if args.include_fedadp:
        specs.append(FEDADP_SPEC)
    if args.algos:
        wanted = {a.lower() for a in args.algos}
        specs = [s for s in specs if s.name.lower() in wanted]

    print(f"Selected 2tbedu15m@gmail.com algorithms ({len(specs)}):")
    for idx, s in enumerate(specs, 1):
        note = " (uses built-in LeNet-5)" if not s.uses_common_client and args.model != "simplecnn" else ""
        print(f"  {idx}. {s.name:<10s} [{s.rel_dir}]{note}")
    if args.include_fedavg:
        print("  + FedAvg reference baseline")

    if args.require_gpu and not cuda_ok:
        raise RuntimeError(
            "CUDA GPU is required (--require-gpu) but torch.cuda.is_available() is False."
        )

    if args.dry_run:
        central_loader = load_cifar10_centralized(batch_size=128, cifar_stats=args.augment)
        for spec in specs:
            _load_app_modules(REPO_ROOT / spec.rel_dir)
        model_params = sum(p.numel() for p in get_model_class(args.model)().parameters())
        print(
            f"Dry-run OK: model={args.model} ({model_params:,} params) | "
            f"CIFAR-10 central test={len(central_loader.dataset)} samples | "
            f"{len(specs)} algorithms imported cleanly."
        )
        return

    set_global_seed(args.seed)
    model_cls = get_model_class(args.model)
    initial_sd = {k: v.detach().cpu().clone() for k, v in model_cls().state_dict().items()}
    common_testloader = load_cifar10_centralized(batch_size=256, cifar_stats=args.augment)
    legacy_testloader = (
        load_cifar10_centralized(batch_size=256, cifar_stats=False)
        if args.augment and any(not s.uses_common_client for s in specs)
        else common_testloader
    )

    all_results: list[dict[str, Any]] = []
    if args.include_fedavg:
        all_results.append(run_fedavg_reference(initial_sd, common_testloader, args))

    for spec in specs:
        res = run_algorithm_trial(
            spec, initial_sd, common_testloader, legacy_testloader, args
        )
        all_results.append(res)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    regime_tag = f"dyn_{args.dynamic_schedule_mode}" if args.dynamic_partition else f"alpha{args.alpha}"
    out_dir = (
        REPO_ROOT / "outputs" / f"2tbedu15m_cifar10_{args.model}_{regime_tag}_{stamp}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "results.json"
    json_path.write_text(
        json.dumps({"args": vars(args), "results": all_results}, indent=2),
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
