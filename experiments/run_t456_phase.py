"""CLI runner for T4, T5, T6 server-geometry FL algorithms & 12-algorithm accuracy comparison.

Preserves the exact original seeds, initial weights `w_0`, client splits, and early-stopping protocol
of T1-T2-T3 (`run_prep_phase.py`). For every sample, outputs a single unified 12-dimensional accuracy
vector `A_mean = [A_1, ..., A_12]` covering all 12 algorithms:
  1: FedDisco | 2: FedImp | 3: FedLA | 4: FedGBE | 5: FedA2W | 6: FedAAW
  7: FedAWARE | 8: FedAWA | 9: FedMGDA+ | 10: RegSimAgg | 11: FedCW | 12: ShapFed-WA
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
VENV_SITE = REPO_ROOT / ".venv" / "Lib" / "site-packages"
_extra_paths: list[str] = []
for _p in (str(REPO_ROOT), str(VENV_SITE)):
    if pathlib.Path(_p).exists():
        _extra_paths.append(_p)
        if _p not in sys.path:
            sys.path.insert(0, _p)
_cur_py_path = os.environ.get("PYTHONPATH", "")
os.environ["PYTHONPATH"] = os.pathsep.join(_extra_paths + ([_cur_py_path] if _cur_py_path else []))

if "--offline" in sys.argv:
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch

from common.models import MODEL_REGISTRY
from llm_selector.algo_catalog import ALL12_CATALOG, DEFAULT_10_SEEDS
from llm_selector.prep_runner import maybe_enable_cuda_mps
from llm_selector.t456_runner import (
    discover_jsonl_files,
    merge_t123_and_t456_files,
    run_t456_grid,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run T4-T5-T6 algorithms with exact original seeds and emit 12-algorithm accuracy vectors"
    )
    parser.add_argument("--session-id", type=int, choices=[1, 2, 3, 4, 5], default=None)
    parser.add_argument("--combo-start", type=int, default=None)
    parser.add_argument("--combo-end", type=int, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--num-seeds", type=int, default=10)
    parser.add_argument("--model", choices=sorted(MODEL_REGISTRY.keys()), default="resnet20")
    parser.add_argument("--num-partitions", type=int, default=10)
    parser.add_argument("--max-rounds", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--local-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--min-lr", type=float, default=0.001)
    parser.add_argument("--lr-schedule", choices=["constant", "cosine"], default="cosine")
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--subsample-ratio", type=float, default=1.0)
    parser.add_argument("--workers", type=str, default="auto")
    parser.add_argument("--no-mps", action="store_true")
    parser.add_argument("--max-runtime-minutes", type=float, default=None)
    parser.add_argument(
        "--t123-path",
        type=str,
        default=None,
        help="Existing T1-T2-T3 .jsonl file or folder (reuses A_1..A_6 so only T4-T6 need to run)",
    )
    parser.add_argument(
        "--t456-only",
        action="store_true",
        help="Only run T4-T5-T6 (7..12) even if T1-T2-T3 record is not yet present; merge later with --merge-only",
    )
    parser.add_argument(
        "--merge-only",
        action="store_true",
        help="Offline merge of --t123-path and --t456-path into unified 12-algorithm accuracy records",
    )
    parser.add_argument(
        "--t456-path",
        type=str,
        default=None,
        help="T4-T5-T6 .jsonl file or folder used when --merge-only is specified",
    )
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--list-algos", action="store_true", help="Print all 12 indexed algorithms and exit")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.list_algos:
        for e in ALL12_CATALOG:
            print(f"{e.algo_id:2d}. {e.name:<12s} [{e.group}] ({e.paper_ref})")
        return

    if args.merge_only:
        t123_files = discover_jsonl_files(args.t123_path or (REPO_ROOT / "results" / "raw_runs" / "t123_sessions"))
        t456_files = discover_jsonl_files(args.t456_path or (REPO_ROOT / "results" / "raw_runs"))
        out_p = pathlib.Path(args.output) if args.output else (REPO_ROOT / "results" / "raw_runs" / "all12_550.jsonl")
        sum_p = out_p.with_name(f"{out_p.stem}_summary.json")
        summary = merge_t123_and_t456_files(t123_files, t456_files, merged_out=out_p, summary_out=sum_p)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print(f"Merged 12-algorithm dataset -> {out_p}")
        return

    if not args.no_mps and str(args.workers).strip() != "1":
        maybe_enable_cuda_mps()

    cuda_ok = torch.cuda.is_available()
    n_gpus = torch.cuda.device_count() if cuda_ok else 0
    dev_name = (
        f"{n_gpus} x {torch.cuda.get_device_name(0)}"
        if (cuda_ok and n_gpus > 1)
        else (torch.cuda.get_device_name(0) if cuda_ok else "CPU")
    )
    print(f"PyTorch: {torch.__version__} | CUDA: {cuda_ok} | Device: {dev_name}")
    if args.require_gpu and not cuda_ok:
        raise RuntimeError("CUDA GPU required (--require-gpu), but CUDA is not available.")

    if args.seeds is not None:
        seeds = [int(s) for s in args.seeds]
    elif args.num_seeds <= len(DEFAULT_10_SEEDS):
        seeds = DEFAULT_10_SEEDS[: args.num_seeds]
    else:
        extra = [1000 + i * 101 for i in range(args.num_seeds - len(DEFAULT_10_SEEDS))]
        seeds = list(DEFAULT_10_SEEDS) + extra

    if args.output:
        out_path = pathlib.Path(args.output)
    elif args.session_id is not None:
        out_path = REPO_ROOT / "results" / "raw_runs" / f"all12_session_{args.session_id}.jsonl"
    else:
        out_path = REPO_ROOT / "results" / "raw_runs" / "all12_550.jsonl"

    ckpt_dir = pathlib.Path(args.checkpoint_dir) if args.checkpoint_dir else (out_path.parent / "checkpoints_t456")
    if args.no_resume and out_path.exists():
        out_path.unlink()

    t123_files = discover_jsonl_files(args.t123_path) if args.t123_path else discover_jsonl_files(
        REPO_ROOT / "results" / "raw_runs" / "t123_sessions"
    )

    print(
        f"T456/All12 Config: session={args.session_id} | combos=({args.combo_start}, {args.combo_end}) | "
        f"seeds={len(seeds)} | model={args.model} | max_rounds={args.max_rounds} | patience={args.patience} | "
        f"t123_sources={len(t123_files)} | t456_only={args.t456_only} | out={out_path}"
    )

    run_t456_grid(
        output_jsonl=out_path,
        t123_files=t123_files,
        run_missing_t123=not args.t456_only,
        checkpoint_dir=ckpt_dir,
        session_id=args.session_id,
        combo_start=args.combo_start,
        combo_end=args.combo_end,
        seeds=seeds,
        model_name=args.model,
        num_partitions=args.num_partitions,
        max_rounds=args.max_rounds,
        patience=args.patience,
        local_epochs=args.local_epochs,
        batch_size=args.batch_size,
        base_lr=args.lr,
        min_lr=args.min_lr,
        lr_schedule=args.lr_schedule,
        weight_decay=args.weight_decay,
        alpha=args.alpha,
        augment=args.augment,
        subsample_ratio=args.subsample_ratio,
        resume=not args.no_resume,
        num_workers=args.workers,
        max_runtime_minutes=args.max_runtime_minutes,
    )
    print(f"Finished T456 / 12-algorithm comparison run -> {out_path}")


if __name__ == "__main__":
    main()
