"""CLI runner for Preparation Phase (`thuật toán.txt` lines 2-25): generates [Y | A] dataset.

Supports splitting the 55 (partition x transform) combinations across 5 parallel Colab sessions:
  - Session 1: combos 00..10 (11 partitioners x identity)                  -> 110 samples
  - Session 2: combos 11..21 (11 partitioners x gaussian_noise_graded)     -> 110 samples
  - Session 3: combos 22..32 (11 partitioners x rotation_clusters)         -> 110 samples
  - Session 4: combos 33..43 (11 partitioners x brightness_contrast_shift) -> 110 samples
  - Session 5: combos 44..54 (11 partitioners x heterogeneous_label_noise) -> 110 samples
"""

from __future__ import annotations

import argparse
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
from llm_selector.algo_catalog import DEFAULT_10_SEEDS, build_55_combos
from llm_selector.prep_runner import maybe_enable_cuda_mps, run_prep_grid


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Preparation Phase to generate [Y | A] training samples for LLM selector"
    )
    parser.add_argument(
        "--session-id",
        type=int,
        choices=[1, 2, 3, 4, 5],
        default=None,
        help="Run 1 of the 5 balanced parallel sessions (11 combos x 10 seeds = 110 samples each)",
    )
    parser.add_argument(
        "--combo-start",
        type=int,
        default=None,
        help="Start combo index inclusive in [0..54] (ignored when --session-id is set)",
    )
    parser.add_argument(
        "--combo-end",
        type=int,
        default=None,
        help="End combo index exclusive in [1..55] (ignored when --session-id is set)",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Explicit list of random seeds per combo (default: 10 standard seeds)",
    )
    parser.add_argument(
        "--num-seeds",
        type=int,
        default=10,
        help="Use first N seeds from DEFAULT_10_SEEDS when --seeds is not specified (default: 10)",
    )
    parser.add_argument(
        "--model",
        choices=sorted(MODEL_REGISTRY.keys()),
        default="resnet20",
        help="Shared backbone across all 12 algorithms (default: resnet20)",
    )
    parser.add_argument("--num-partitions", type=int, default=10, help="Number of clients k")
    parser.add_argument("--max-rounds", type=int, default=30, help="Max FL rounds cap per algorithm")
    parser.add_argument(
        "--patience",
        type=int,
        default=5,
        help="Stop algorithm when mean client accuracy does not improve for N rounds (default: 5)",
    )
    parser.add_argument("--local-epochs", type=int, default=3, help="Local SGD epochs per round (default: 3)")
    parser.add_argument("--batch-size", type=int, default=256, help="Client mini-batch size (default: 256 for GPU)")
    parser.add_argument("--lr", type=float, default=0.05, help="Initial client learning rate (default: 0.05)")
    parser.add_argument("--min-lr", type=float, default=0.001, help="Minimum cosine learning rate")
    parser.add_argument(
        "--lr-schedule",
        choices=["constant", "cosine"],
        default="cosine",
        help="Learning rate schedule across max_rounds",
    )
    parser.add_argument("--weight-decay", type=float, default=5e-4, help="SGD weight decay")
    parser.add_argument("--alpha", type=float, default=0.3, help="Default Dirichlet alpha parameter")
    parser.add_argument("--augment", action="store_true", help="Enable random crop + flip augmentation")
    parser.add_argument(
        "--subsample-ratio",
        type=float,
        default=1.0,
        help="Fraction of CIFAR-10 samples to use (<1.0 for fast CPU smoke tests, 1.0 for full runs)",
    )
    parser.add_argument(
        "--workers",
        type=str,
        default="auto",
        help="Parallel GPU workers sharing the GPU ('auto' aligns with physical CPU cores & VRAM, or pass integer)",
    )
    parser.add_argument(
        "--no-mps",
        action="store_true",
        help="Disable automatic NVIDIA CUDA Multi-Process Service (MPS) startup on Linux",
    )
    parser.add_argument(
        "--max-runtime-minutes",
        type=float,
        default=None,
        help="Gracefully stop & flush all checkpoints after N minutes (e.g., 660 for Kaggle 12h sessions)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output .jsonl path (default: results/raw_runs/t123_sessions/session_<id>.jsonl)",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=None,
        help="Directory for intra-sample .pt checkpoint and live _progress.json (default: <output_dir>/checkpoints)",
    )
    parser.add_argument("--no-resume", action="store_true", help="Overwrite instead of resuming")
    parser.add_argument("--require-gpu", action="store_true", help="Fail immediately if CUDA unavailable")
    parser.add_argument("--offline", action="store_true", help="Use local HuggingFace dataset cache only")
    parser.add_argument("--list-combos", action="store_true", help="Print all 55 combos and exit")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.list_combos:
        for c in build_55_combos():
            print(
                f"combo={c['combo_id']:02d} | session={c['session_id']} | "
                f"{c['partition_name']:<22s} + {c['transform_name']}"
            )
        return

    if not args.no_mps and str(args.workers).strip() != "1":
        maybe_enable_cuda_mps()

    cuda_ok = torch.cuda.is_available()
    n_gpus = torch.cuda.device_count() if cuda_ok else 0
    if cuda_ok and n_gpus > 1:
        dev_name = f"{n_gpus} x {torch.cuda.get_device_name(0)}"
    elif cuda_ok:
        dev_name = torch.cuda.get_device_name(0)
    else:
        dev_name = "CPU"
    print(f"PyTorch: {torch.__version__} | CUDA: {cuda_ok} | Device: {dev_name}")
    if args.require_gpu and not cuda_ok:
        raise RuntimeError("CUDA GPU required (--require-gpu), but CUDA is not available.")

    if args.seeds is not None:
        seeds = [int(s) for s in args.seeds]
    else:
        if args.num_seeds <= len(DEFAULT_10_SEEDS):
            seeds = DEFAULT_10_SEEDS[: args.num_seeds]
        else:
            extra = [1000 + i * 101 for i in range(args.num_seeds - len(DEFAULT_10_SEEDS))]
            seeds = list(DEFAULT_10_SEEDS) + extra

    if args.output:
        out_path = pathlib.Path(args.output)
    elif args.session_id is not None:
        out_path = REPO_ROOT / "results" / "raw_runs" / "t123_sessions" / f"session_{args.session_id}.jsonl"
    else:
        out_path = REPO_ROOT / "results" / "raw_runs" / "t123_sessions" / "prep_samples.jsonl"

    ckpt_dir = pathlib.Path(args.checkpoint_dir) if args.checkpoint_dir else (out_path.parent / "checkpoints")
    if args.no_resume and out_path.exists():
        out_path.unlink()

    print(
        f"Prep Config: session={args.session_id} | combos=({args.combo_start}, {args.combo_end}) | "
        f"seeds={len(seeds)} | model={args.model} | max_rounds={args.max_rounds} | "
        f"patience={args.patience} | epochs={args.local_epochs} | bs={args.batch_size} | "
        f"workers={args.workers} | out={out_path} | ckpt_dir={ckpt_dir}"
    )

    run_prep_grid(
        output_jsonl=out_path,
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
    print(f"Finished Preparation run -> {out_path}")


if __name__ == "__main__":
    main()
