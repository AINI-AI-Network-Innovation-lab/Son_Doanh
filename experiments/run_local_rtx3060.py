"""Local Windows / Laptop runner (tuned for Intel i7-12700H + NVIDIA RTX 3060 6GB VRAM).

Runs the Claude 12-Algorithm (`T1..T6`) evaluation and live CIFAR-10 / CIFAR-100 FL benchmarks
directly on the local GPU without Google Colab or Google Drive, and exports ONLY clean charts
(`.png`) and algorithm selection / leaderboard tables (`.csv`) into `results/local_rtx3060/exports/`.

Usage examples (PowerShell):
    # 1) Evaluate 55 unseen Non-IID combos + export chart (.png) & selection table (.csv)
    .\\.venv\\Scripts\\python.exe experiments\\run_local_rtx3060.py --task eval

    # 2) Live FL benchmark on CIFAR-10 (fast 8-contender laptop preset: ~8-12 min on RTX 3060)
    .\\.venv\\Scripts\\python.exe experiments\\run_local_rtx3060.py --task fl-c10

    # 3) Live FL benchmark on CIFAR-100 (100 classes)
    .\\.venv\\Scripts\\python.exe experiments\\run_local_rtx3060.py --task fl-c100

    # 4) Full all-in-one run (eval + CIFAR-10 + CIFAR-100; add --compare-all-12 for all 15 contenders)
    .\\.venv\\Scripts\\python.exe experiments\\run_local_rtx3060.py --task all

    # 5) Re-render charts & copy clean CSV tables only (0 API calls, 0 training)
    .\\.venv\\Scripts\\python.exe experiments\\run_local_rtx3060.py --task plot-only
"""

from __future__ import annotations

import argparse
import gc
import getpass
import json
import os
import pathlib
import shutil
import sys
from types import SimpleNamespace
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.run_claude_selector import (  # noqa: E402
    DEFAULT_10_SEEDS,
    run_check_env,
    run_live_fl_benchmark,
    run_offline_eval,
)
from llm_selector.prompt_builder import resolve_default_dataset_path  # noqa: E402

DEFAULT_LOCAL_MODEL = "claude-sonnet-5.5"
DEFAULT_MIRAI_BASE_URL = "https://api.miraiapi.com"
DEFAULT_WORK_DIR = REPO_ROOT / "results" / "local_rtx3060" / "work"
DEFAULT_EXPORT_DIR = REPO_ROOT / "results" / "local_rtx3060" / "exports"

# Laptop-friendly 8-contender preset (ClaudeSelector + FedAvg + MOON + 1 representative per T1..T6)
# Runs ~2x faster than all-15 on RTX 3060 Laptop while still covering every algorithm family.
LAPTOP_FAST_COMPARE_ALGOS = [
    "FedAvg",
    "MOON",
    "FedLA",      # T1/T2 Label-prior calibration
    "FedA2W",     # T3 Entropy / adaptive weighting
    "FedAWA",     # T4 Model-space alignment
    "RegSimAgg",  # T5 Regression similarity aggregation
    "ShapFed-WA", # T6 Shapley contribution weighting
]


def load_dotenv_file(dotenv_path: pathlib.Path) -> None:
    """Load KEY=VALUE pairs from a local `.env` file without overwriting existing env vars."""
    if not dotenv_path.is_file():
        return
    for raw in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ and v:
            os.environ[k] = v


def configure_rtx3060_runtime() -> None:
    """Enable Ampere (RTX 3060) TensorCore TF32 & cuDNN autotuner and report hardware."""
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(
            f"[RTX3060 Local] PyTorch {torch.__version__} | GPU: {name} ({vram_gb:.1f} GB VRAM) | "
            f"TF32=ON | cuDNN.benchmark=ON | CPU threads={os.cpu_count()}",
            flush=True,
        )
    else:
        print(
            f"[Local CPU] PyTorch {torch.__version__} | CUDA unavailable — running on CPU ({os.cpu_count()} threads).",
            flush=True,
        )


def clear_gpu_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def ensure_api_credentials(base_url: str, *, need_api: bool) -> None:
    """Ensure ANTHROPIC_BASE_URL and ANTHROPIC_API_KEY are configured safely (env / .env / getpass)."""
    load_dotenv_file(REPO_ROOT / ".env")

    if base_url:
        os.environ["ANTHROPIC_BASE_URL"] = base_url
    elif not os.environ.get("ANTHROPIC_BASE_URL"):
        os.environ["ANTHROPIC_BASE_URL"] = DEFAULT_MIRAI_BASE_URL

    if not need_api:
        return

    if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("CLAUDE_API_KEY")):
        print(
            f"\n[Auth] Chưa thấy ANTHROPIC_API_KEY trong biến môi trường hoặc file .env.\n"
            f"       Endpoint hiện tại: {os.environ.get('ANTHROPIC_BASE_URL', DEFAULT_MIRAI_BASE_URL)}",
            flush=True,
        )
        entered = getpass.getpass("Nhập ANTHROPIC_API_KEY (ký tự ẩn hoàn toàn): ").strip()
        if not entered:
            raise SystemExit("Thiếu ANTHROPIC_API_KEY. Hãy truyền biến môi trường hoặc tạo file .env.")
        os.environ["ANTHROPIC_API_KEY"] = entered


def export_eval_charts_and_tables(
    work_dir: pathlib.Path,
    export_dir: pathlib.Path,
    *,
    eval_split: str,
    holdout_level: str,
) -> list[pathlib.Path]:
    """Render evaluation charts (.png) and copy ONLY clean tables (.csv) into `export_dir`."""
    export_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"claude_eval_{eval_split}_{holdout_level}"
    sum_path = work_dir / f"{prefix}_summary.json"
    if not sum_path.is_file():
        return []

    exported: list[pathlib.Path] = []
    for suffix in ("selection_table.csv", "leaderboard.csv"):
        src = work_dir / f"{prefix}_{suffix}"
        if src.is_file():
            dst = export_dir / src.name
            shutil.copy2(src, dst)
            exported.append(dst)

    summary = json.loads(sum_path.read_text(encoding="utf-8"))
    lb_df = pd.DataFrame(summary["leaderboard"])
    sel_df = pd.DataFrame(summary["selection_distribution"])

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    plot_df = lb_df.iloc[::-1]
    colors = [
        "#F59E0B"
        if c == "Upper_Bound"
        else ("#2563EB" if c == "Claude_Selector" else ("#94A3B8" if c == "Random_Baseline" else "#1E3A8A"))
        for c in plot_df["category"]
    ]
    axes[0].barh(plot_df["method"], plot_df["mean_acc_pct"], color=colors)
    axes[0].set_xlabel("Mean Converged Accuracy (%)")
    axes[0].set_title(f"Claude Selector vs 12 T1..T6 Algorithms ({eval_split}, holdout={holdout_level})")
    axes[0].grid(axis="x", alpha=0.3)

    x_pos = range(len(sel_df))
    axes[1].bar([x - 0.18 for x in x_pos], sel_df["oracle_win_count"], width=0.36, label="Oracle Best", color="#F59E0B")
    axes[1].bar([x + 0.18 for x in x_pos], sel_df["claude_pick_count"], width=0.36, label="Claude Picked", color="#2563EB")
    axes[1].set_xticks(list(x_pos))
    axes[1].set_xticklabels(sel_df["algo_name"], rotation=45, ha="right")
    axes[1].set_ylabel("Sample Count")
    axes[1].set_title("Phan bo lua chon thuat toan (1..12) cua Claude vs Oracle")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig_path = export_dir / f"{prefix}_charts.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    exported.append(fig_path)
    return exported


def export_fl_charts_and_tables(
    work_dir: pathlib.Path,
    export_dir: pathlib.Path,
    *,
    fl_model: str,
    schedule_mode: str,
) -> list[pathlib.Path]:
    """Render CIFAR-10 / CIFAR-100 FL convergence charts (.png) and copy ONLY clean tables (.csv)."""
    export_dir.mkdir(parents=True, exist_ok=True)
    exported: list[pathlib.Path] = []

    for ds in ("cifar10", "cifar100"):
        for suffix in ("leaderboard.csv", "selection_table.csv"):
            src = work_dir / f"claude_fl_dynamic_{ds}_{schedule_mode}_{fl_model}_{suffix}"
            if src.is_file():
                dst = export_dir / src.name
                shutil.copy2(src, dst)
                exported.append(dst)

    c10_json = work_dir / f"claude_fl_dynamic_cifar10_{schedule_mode}_{fl_model}_results.json"
    c100_json = work_dir / f"claude_fl_dynamic_cifar100_{schedule_mode}_{fl_model}_results.json"
    available = [
        (title, p)
        for title, p in [("CIFAR-10 (10 classes)", c10_json), ("CIFAR-100 (100 classes)", c100_json)]
        if p.is_file()
    ]
    if not available:
        return exported

    fig, axes = plt.subplots(1, len(available), figsize=(8 * len(available), 5.5), squeeze=False)
    for ax_idx, (title, jpath) in enumerate(available):
        ax = axes[0][ax_idx]
        ranked = json.loads(jpath.read_text(encoding="utf-8"))
        must_show = {"ClaudeSelector", "FedAvg", "MOON"}
        top_t16 = [r["algorithm"] for r in ranked if r["algorithm"] not in must_show][:3]
        keep = must_show | set(top_t16)
        for r in ranked:
            name = r["algorithm"]
            if name not in keep:
                continue
            rnds = [h["round"] for h in r["history"]]
            accs = [h["test_acc"] * 100.0 for h in r["history"]]
            is_claude = name == "ClaudeSelector"
            lw = 2.8 if is_claude else (2.2 if name in ("FedAvg", "MOON") else 1.5)
            ls = "-" if is_claude else ("--" if name in ("FedAvg", "MOON") else "-.")
            ax.plot(
                rnds,
                accs,
                label=f"{name} ({r['final_acc'] * 100:.1f}%)",
                linewidth=lw,
                linestyle=ls,
                marker="o",
                markersize=4,
            )
        ax.set_title(f"Dynamic Non-IID FL Convergence — {title}")
        ax.set_xlabel("Communication Round")
        ax.set_ylabel("Global Test Accuracy (%)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)

    plt.tight_layout()
    curve_path = export_dir / f"fl_convergence_{fl_model}.png"
    plt.savefig(curve_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    exported.append(curve_path)
    return exported


def _build_runner_ns(args: argparse.Namespace, *, dataset_name: str, rounds: int) -> SimpleNamespace:
    return SimpleNamespace(
        dataset=str(args.dataset),
        claude_model=args.claude_model,
        claude_base_url=args.claude_base_url,
        temperature=0.0,
        thinking_budget=None,
        include_predicted_scores=False,
        retrieval_mode=args.retrieval_mode,
        top_k_examples=args.top_k_examples,
        signal_repr="summary",
        holdout_level=args.holdout_level,
        eval_split=args.eval_split,
        eval_seed=DEFAULT_10_SEEDS[0],
        limit=args.limit,
        min_interval_sec=args.min_interval_sec,
        cache_path=str(pathlib.Path(args.work_dir) / "claude_api_cache.jsonl"),
        no_cache=args.no_cache,
        out_dir=str(args.work_dir),
        dataset_name=dataset_name,
        moon_mu=args.moon_mu,
        moon_temp=0.5,
        partition="inner_dirichlet",
        transform="rotation_clusters",
        schedule_mode=args.schedule_mode,
        compare_algos=None if args.compare_all_12 else list(LAPTOP_FAST_COMPARE_ALGOS),
        compare_all_12=bool(args.compare_all_12),
        model=args.fl_model,
        rounds=rounds,
        num_partitions=args.num_partitions,
        local_epochs=args.local_epochs,
        batch_size=args.batch_size,
        lr=0.05,
        min_lr=0.002,
        alpha=0.3,
        seed=args.seed,
        offline=False,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Local Laptop Runner (i7-12700H + RTX 3060 6GB) — exports ONLY charts (.png) & selection tables (.csv)"
    )
    parser.add_argument(
        "--task",
        choices=["check-env", "eval", "fl-c10", "fl-c100", "all", "plot-only"],
        default="eval",
        help="Task to execute (default: eval)",
    )
    parser.add_argument("--claude-model", type=str, default=DEFAULT_LOCAL_MODEL)
    parser.add_argument("--claude-base-url", type=str, default=DEFAULT_MIRAI_BASE_URL)
    parser.add_argument("--dataset", type=str, default=str(resolve_default_dataset_path()))
    parser.add_argument("--work-dir", type=str, default=str(DEFAULT_WORK_DIR))
    parser.add_argument("--export-dir", type=str, default=str(DEFAULT_EXPORT_DIR))
    parser.add_argument("--eval-split", choices=["stratified-55", "all-550"], default="stratified-55")
    parser.add_argument("--holdout-level", choices=["combo", "sample"], default="combo")
    parser.add_argument("--retrieval-mode", choices=["knn", "all", "stratified"], default="knn")
    parser.add_argument("--top-k-examples", type=int, default=60)
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on eval samples (e.g. --limit 5)")
    parser.add_argument("--min-interval-sec", type=float, default=1.0)
    parser.add_argument("--no-cache", action="store_true")

    # Live FL knobs tuned for RTX 3060 6GB VRAM
    parser.add_argument("--fl-model", choices=["simplecnn", "resnet20", "resnet18"], default="resnet20")
    parser.add_argument("--rounds-c10", type=int, default=15)
    parser.add_argument("--rounds-c100", type=int, default=15)
    parser.add_argument("--num-partitions", type=int, default=10)
    parser.add_argument("--local-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--moon-mu", type=float, default=1.0)
    parser.add_argument("--schedule-mode", choices=["random", "cyclic", "phased"], default="random")
    parser.add_argument(
        "--compare-all-12",
        action="store_true",
        help="Run all 15 contenders (ClaudeSelector + FedAvg + MOON + all 12 T1..T6). Default is fast 8-contender laptop preset.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    work_dir = pathlib.Path(args.work_dir)
    export_dir = pathlib.Path(args.export_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)

    configure_rtx3060_runtime()
    need_api = args.task in ("eval", "fl-c10", "fl-c100", "all")
    ensure_api_credentials(args.claude_base_url, need_api=need_api)

    if args.task == "check-env":
        ns = _build_runner_ns(args, dataset_name="cifar10", rounds=args.rounds_c10)
        run_check_env(ns)
        return

    all_exported: list[pathlib.Path] = []

    if args.task in ("eval", "all"):
        ns_eval = _build_runner_ns(args, dataset_name="cifar10", rounds=args.rounds_c10)
        run_offline_eval(ns_eval)
        all_exported.extend(
            export_eval_charts_and_tables(
                work_dir,
                export_dir,
                eval_split=args.eval_split,
                holdout_level=args.holdout_level,
            )
        )
        clear_gpu_memory()

    if args.task in ("fl-c10", "all"):
        ns_c10 = _build_runner_ns(args, dataset_name="cifar10", rounds=args.rounds_c10)
        run_live_fl_benchmark(ns_c10, dynamic=True)
        clear_gpu_memory()

    if args.task in ("fl-c100", "all"):
        ns_c100 = _build_runner_ns(args, dataset_name="cifar100", rounds=args.rounds_c100)
        run_live_fl_benchmark(ns_c100, dynamic=True)
        clear_gpu_memory()

    if args.task in ("fl-c10", "fl-c100", "all", "plot-only"):
        if args.task == "plot-only":
            all_exported.extend(
                export_eval_charts_and_tables(
                    work_dir,
                    export_dir,
                    eval_split=args.eval_split,
                    holdout_level=args.holdout_level,
                )
            )
        all_exported.extend(
            export_fl_charts_and_tables(
                work_dir,
                export_dir,
                fl_model=args.fl_model,
                schedule_mode=args.schedule_mode,
            )
        )

    final_files = sorted(p for p in export_dir.iterdir() if p.suffix in (".png", ".csv"))
    print("\n" + "=" * 88)
    print(f"HOAN TAT — CHI XUAT BIEU DO (.png) & BANG CHON THUAT TOAN (.csv) TAI:\n  {export_dir}")
    print("=" * 88)
    for p in final_files:
        print(f"  - {p.name:<62} ({p.stat().st_size / 1024:6.1f} KB)")
    print("=" * 88)


if __name__ == "__main__":
    main()
