"""J-Plan Entry Runner: Server-side Drift-Gated Claude Selection + Instant `w_iid` Reset (0-round lag).

Wraps `experiments/run_claude_selector.py` with J-Plan defaults:
  - `--schedule-mode block` (`--phase-len 5` rounds per Non-IID regime)
  - `--iid-warmup-rounds 5` (shared clean IID baseline `w_iid` for ALL contenders)
  - `--drift-threshold 0.90` (data-driven Server-side RMS z-score gate: 92.2% TPR / 95.0% TNR)
  - `--drift-reset-mode iid_init` (instant 0-round-lag reload of `w_iid` before `configure_train`)

Exports ONLY clean charts (`.png`) with vertical drift-trigger annotations and selection/leaderboard
tables (`.csv`) into `--export-dir`.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import sys
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.dynamic_data import SUPPORTED_DATASETS  # noqa: E402
from common.models import MODEL_REGISTRY  # noqa: E402
from experiments.algo12_executor import VALID_DRIFT_RESET_MODES  # noqa: E402
from experiments.run_claude_selector import DEFAULT_10_SEEDS, run_live_fl_benchmark  # noqa: E402
from llm_selector.drift_gate import DEFAULT_DRIFT_THRESHOLD  # noqa: E402
from llm_selector.prompt_builder import resolve_default_dataset_path  # noqa: E402


def render_j_plan_chart(
    *,
    results_json_path: pathlib.Path,
    export_dir: pathlib.Path,
    title_prefix: str,
    drift_threshold: float,
    drift_reset_mode: str = "none",
    eval_metric: str = "client_val",
) -> pathlib.Path | None:
    """Plot convergence curves + Server-side Drift Score timeline with vertical trigger markers."""
    if not results_json_path.is_file():
        return None
    ranked = json.loads(results_json_path.read_text(encoding="utf-8"))
    if not ranked:
        return None

    claude_row = next((r for r in ranked if r["algorithm"] == "ClaudeSelector"), None)
    must_show = {"ClaudeSelector", "FedImp", "FedAWA", "FedAvg", "MOON"}
    top_t16 = [r["algorithm"] for r in ranked if r["algorithm"] not in must_show][:3]
    keep = must_show | set(top_t16)

    has_drift = claude_row is not None and any("drift_score" in h for h in claude_row.get("history", []))
    if has_drift:
        fig, (ax_acc, ax_drift) = plt.subplots(
            2, 1, figsize=(11, 7.8), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}
        )
    else:
        fig, ax_acc = plt.subplots(1, 1, figsize=(11, 5.5))
        ax_drift = None

    for r in ranked:
        name = r["algorithm"]
        if name not in keep:
            continue
        rnds = [h["round"] for h in r["history"]]
        accs = [h["test_acc"] * 100.0 for h in r["history"]]
        is_claude = name == "ClaudeSelector"
        lw = 2.8 if is_claude else (2.2 if name in ("FedImp", "FedAWA", "FedAvg", "MOON") else 1.45)
        ls = "-" if is_claude else ("--" if name in ("FedImp", "FedAWA", "FedAvg", "MOON") else "-.")
        extra = ""
        if is_claude and "llm_calls_made" in r:
            extra = f" | LLM={r['llm_calls_made']}/{len(rnds)}"
        ax_acc.plot(
            rnds,
            accs,
            label=f"{name} (Final {r['final_acc']*100:.1f}%, Mean {r.get('mean_all_acc', r['final_acc'])*100:.1f}%{extra})",
            linewidth=lw,
            linestyle=ls,
            marker="o",
            markersize=4,
        )

    trigger_label = "Drift Trigger (Switch Algo)" if drift_reset_mode == "none" else f"Drift Trigger + Reset({drift_reset_mode})"
    trigger_rounds: list[int] = []
    if claude_row is not None:
        trigger_rounds = [int(h["round"]) for h in claude_row["history"] if h.get("drift_triggered")]
        for idx_t, tr in enumerate(trigger_rounds):
            ax_acc.axvline(
                tr,
                color="#EF4444",
                linestyle=":",
                linewidth=1.5,
                alpha=0.8,
                label=trigger_label if idx_t == 0 else None,
            )

    ax_acc.set_title(f"J-Plan Drift-Gated FL — {title_prefix}", fontsize=12, fontweight="bold")
    ylabel = "Mean Client Test/Val Accuracy (%)" if eval_metric == "client_val" else "Global Test Accuracy (%)"
    ax_acc.set_ylabel(ylabel)
    ax_acc.grid(alpha=0.3)
    ax_acc.legend(fontsize=8.5, loc="best")

    if ax_drift is not None and claude_row is not None:
        rnds = [h["round"] for h in claude_row["history"]]
        scores = [float(h.get("drift_score", 0.0)) for h in claude_row["history"]]
        bar_colors = [
            "#EF4444" if h.get("drift_triggered") else ("#2563EB" if h.get("llm_called") else "#94A3B8")
            for h in claude_row["history"]
        ]
        ax_drift.bar(rnds, scores, color=bar_colors, width=0.58, alpha=0.9)
        if drift_threshold > 0.0:
            ax_drift.axhline(
                drift_threshold,
                color="#DC2626",
                linestyle="--",
                linewidth=1.5,
                label=f"Threshold tau = {drift_threshold:.2f}",
            )
        ax_drift.set_xlabel("Communication Round")
        ax_drift.set_ylabel("Drift Score d_t")
        drift_sub = "Triggered LLM Switch" if drift_reset_mode == "none" else f"Triggered LLM + Reset({drift_reset_mode})"
        ax_drift.set_title(f"Server-Side Signal Drift Gate (Red = {drift_sub} | Grey = Held, 0 API call)", fontsize=10)
        ax_drift.grid(axis="y", alpha=0.3)
        ax_drift.legend(fontsize=8.5, loc="upper right")
    else:
        ax_acc.set_xlabel("Communication Round")

    plt.tight_layout()
    export_dir.mkdir(parents=True, exist_ok=True)
    out_png = export_dir / f"{results_json_path.stem.replace('_results', '')}_chart.png"
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_png


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="J-Plan Drift-Gated FL + w_iid Reset Benchmark Runner")
    parser.add_argument("--dataset", choices=list(SUPPORTED_DATASETS), default="cifar10")
    parser.add_argument("--model", choices=sorted(MODEL_REGISTRY.keys()), default="resnet20")
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--schedule-mode", choices=["block", "random", "cyclic", "phased"], default="block")
    parser.add_argument("--phase-len", type=int, default=5)
    parser.add_argument("--iid-warmup-rounds", type=int, default=5)
    parser.add_argument("--drift-threshold", type=float, default=0.75)
    parser.add_argument("--drift-reset-mode", choices=list(VALID_DRIFT_RESET_MODES), default="none")
    parser.add_argument("--drift-cooldown-rounds", type=int, default=0)
    parser.add_argument("--holdout-level", choices=["none", "sample", "combo"], default="combo")
    parser.add_argument(
        "--no-holdout",
        action="store_true",
        help="Use full 550-sample reference KB without excluding matching combo (deployment mode)",
    )
    parser.add_argument(
        "--eval-metric",
        choices=["client_val", "global_test"],
        default="client_val",
        help="Evaluation metric: 'client_val' (default in J-plan: mean accuracy on K clients' local test/val sets) or 'global_test'",
    )
    parser.add_argument("--claude-model", type=str, default="claude-sonnet-5.5")
    parser.add_argument("--claude-base-url", type=str, default=os.environ.get("ANTHROPIC_BASE_URL", "https://api.miraiapi.com"))
    parser.add_argument("--compare-all-12", action="store_true")
    parser.add_argument(
        "--compare-algos",
        nargs="+",
        default=["FedImp", "FedAWA"],
        help="Algorithms compared against ClaudeSelector (default: FedImp FedAWA — top 2 standalone algorithms)",
    )
    parser.add_argument("--num-partitions", type=int, default=10)
    parser.add_argument("--local-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--min-lr", type=float, default=0.002)
    parser.add_argument("--moon-mu", type=float, default=1.0)
    parser.add_argument("--min-interval-sec", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--work-dir", type=str, default=str(REPO_ROOT / "J-plan" / "work"))
    parser.add_argument("--export-dir", type=str, default=str(REPO_ROOT / "J-plan" / "exports"))
    parser.add_argument("--cache-path", type=str, default=None)
    parser.add_argument("--no-cache", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True

    work_dir = pathlib.Path(args.work_dir)
    export_dir = pathlib.Path(args.export_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)
    cache_path = pathlib.Path(args.cache_path) if args.cache_path else (work_dir / "claude_api_cache.jsonl")

    ns = SimpleNamespace(
        dataset=str(resolve_default_dataset_path()),
        claude_model=args.claude_model,
        claude_base_url=args.claude_base_url,
        temperature=0.0,
        thinking_budget=None,
        include_predicted_scores=False,
        retrieval_mode="knn",
        top_k_examples=60,
        signal_repr="summary",
        holdout_level="none" if args.no_holdout else args.holdout_level,
        no_holdout=bool(args.no_holdout),
        eval_metric=args.eval_metric,
        eval_split="stratified-55",
        eval_seed=DEFAULT_10_SEEDS[0],
        limit=None,
        min_interval_sec=args.min_interval_sec,
        cache_path=str(cache_path),
        no_cache=args.no_cache,
        out_dir=str(work_dir),
        dataset_name=args.dataset,
        moon_mu=args.moon_mu,
        moon_temp=0.5,
        partition="inner_dirichlet",
        transform="rotation_clusters",
        schedule_mode=args.schedule_mode,
        phase_len=args.phase_len,
        iid_warmup_rounds=args.iid_warmup_rounds,
        drift_threshold=args.drift_threshold,
        drift_reset_mode=args.drift_reset_mode,
        drift_cooldown_rounds=args.drift_cooldown_rounds,
        compare_algos=args.compare_algos,
        compare_all_12=args.compare_all_12,
        model=args.model,
        rounds=args.rounds,
        num_partitions=args.num_partitions,
        local_epochs=args.local_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        min_lr=args.min_lr,
        alpha=0.3,
        seed=args.seed,
        offline=False,
    )

    out = run_live_fl_benchmark(ns, dynamic=True)
    tag = out["mode"]
    res_json = work_dir / f"claude_{tag}_{args.model}_results.json"

    # Copy ONLY clean CSV tables + render chart PNG into `export_dir`
    for suffix in ("leaderboard.csv", "selection_table.csv"):
        src = work_dir / f"claude_{tag}_{args.model}_{suffix}"
        if src.is_file():
            shutil.copy2(src, export_dir / src.name)

    sched_str = f"block(n<={args.phase_len})" if args.schedule_mode == "block" else f"{args.schedule_mode}(per-round)"
    chart_path = render_j_plan_chart(
        results_json_path=res_json,
        export_dir=export_dir,
        title_prefix=(
            f"{args.dataset.upper()} | seed={args.seed} | {sched_str} | "
            f"tau={args.drift_threshold:.2f} | reset={args.drift_reset_mode} | eval={args.eval_metric}"
        ),
        drift_threshold=args.drift_threshold,
        drift_reset_mode=args.drift_reset_mode,
        eval_metric=args.eval_metric,
    )
    print("\n" + "=" * 88)
    print(f"[J-Plan Exports] Thu muc chi chua Bieu do (.png) & Bang chon thuat toan (.csv): {export_dir}")
    if chart_path:
        print(f"  - Chart: {chart_path.name}")
    for p in sorted(export_dir.glob("*.csv")):
        print(f"  - Table: {p.name}")
    print("=" * 88)


if __name__ == "__main__":
    main()
