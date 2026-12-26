"""Experiment 1: Build the unified RAG Knowledge Base and export visualizations to `docs/kb/`.

Usage:
  python -m experiments.build_kb --dataset cifar10 --seeds-per-partition 20 --max-rounds 20
  python -m experiments.build_kb --dataset cifar10 --plot-only --kb-path results/kb_cifar10_220.jsonl
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import sys
from collections import defaultdict
from typing import Any

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from llm_selector.algo_catalog import ALL12_CATALOG
from llm_selector.kb_builder import build_knowledge_base, load_kb_jsonl
from llm_selector.signals.specs import SIGNAL_NAMES


def _export_kb_summary_csv(
    records: list[dict[str, Any]],
    out_csv: pathlib.Path,
) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    """Compute per-partitioner mean global test accuracy and client mean accuracy matrices."""
    algo_names = [e.name for e in ALL12_CATALOG]
    by_part_global: dict[str, list[list[float]]] = defaultdict(list)
    by_part_client: dict[str, list[list[float]]] = defaultdict(list)

    for rec in records:
        p = str(rec.get("partition_name", "unknown"))
        g = rec.get("global_test_acc", rec.get("accuracy_mean", []))
        c = rec.get("client_mean_acc", g)
        if len(g) == len(algo_names):
            by_part_global[p].append([float(x) for x in g])
        if len(c) == len(algo_names):
            by_part_client[p].append([float(x) for x in c])

    part_names = sorted(by_part_global.keys())
    g_mean = np.zeros((len(part_names), len(algo_names)), dtype=np.float64)
    g_std = np.zeros((len(part_names), len(algo_names)), dtype=np.float64)
    c_mean = np.zeros((len(part_names), len(algo_names)), dtype=np.float64)

    for i, p in enumerate(part_names):
        arr_g = np.asarray(by_part_global[p], dtype=np.float64)
        arr_c = np.asarray(by_part_client[p], dtype=np.float64)
        g_mean[i] = arr_g.mean(axis=0)
        g_std[i] = arr_g.std(axis=0)
        c_mean[i] = arr_c.mean(axis=0)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["partition_name", "n_samples"] + [f"{a}_global_mean" for a in algo_names] + ["best_algo"])
        for i, p in enumerate(part_names):
            best_idx = int(np.argmax(g_mean[i]))
            writer.writerow(
                [p, len(by_part_global[p])]
                + [f"{g_mean[i, j]:.4f} +/- {g_std[i, j]:.4f}" for j in range(len(algo_names))]
                + [algo_names[best_idx]]
            )

    return part_names, algo_names, g_mean, c_mean


def visualize_knowledge_base(
    records: list[dict[str, Any]],
    dataset_name: str,
    out_dir: pathlib.Path,
) -> list[pathlib.Path]:
    """Generate KB heatmaps, algorithm win-count bars, and 16-signal profiles in `docs/kb/`."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    if not records:
        raise ValueError("No knowledge-base records found to visualize.")

    prefix = f"kb_{dataset_name.lower()}"
    csv_path = out_dir / f"{prefix}_summary.csv"
    part_names, algo_names, g_mean, _ = _export_kb_summary_csv(records, csv_path)
    saved: list[pathlib.Path] = [csv_path]

    # 1. Partitioner x Algorithm Accuracy Heatmap
    fig, ax = plt.subplots(figsize=(13, 6.5))
    im = ax.imshow(g_mean * 100.0, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(np.arange(len(algo_names)))
    ax.set_yticks(np.arange(len(part_names)))
    ax.set_xticklabels(algo_names, rotation=35, ha="right", fontsize=9)
    ax.set_yticklabels(part_names, fontsize=9)
    for i in range(len(part_names)):
        best_j = int(np.argmax(g_mean[i]))
        for j in range(len(algo_names)):
            val = g_mean[i, j] * 100.0
            weight = "bold" if j == best_j else "normal"
            ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=8, fontweight=weight, color="black")
    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("Mean Global Test Accuracy (%)", fontsize=9)
    ax.set_title(
        f"Knowledge Base ({dataset_name.upper()}, N={len(records)}): Mean Global Test Accuracy (%)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    p_heat = out_dir / f"{prefix}_algo_heatmap.png"
    fig.savefig(p_heat, dpi=180)
    plt.close(fig)
    saved.append(p_heat)

    # 2. Algorithm #1 Win Count & Top-3 Frequency
    win1 = np.zeros(len(algo_names), dtype=np.int64)
    top3 = np.zeros(len(algo_names), dtype=np.int64)
    for rec in records:
        ranking = rec.get("global_test_ranking") or rec.get("top3_algo_ids")
        if not ranking:
            g = rec.get("global_test_acc", rec.get("accuracy_mean", []))
            ranking = [i + 1 for i in sorted(range(len(g)), key=lambda i: (-g[i], i))]
        if ranking:
            win1[int(ranking[0]) - 1] += 1
            for aid in ranking[:3]:
                top3[int(aid) - 1] += 1

    x = np.arange(len(algo_names))
    fig, ax = plt.subplots(figsize=(12, 4.8))
    w = 0.38
    ax.bar(x - w / 2, win1, width=w, label="Rank #1 Wins", color="#1f77b4")
    ax.bar(x + w / 2, top3, width=w, label="Top-3 Appearances", color="#ff7f0e", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(algo_names, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Scenario Count", fontsize=10)
    ax.set_title(
        f"Knowledge Base ({dataset_name.upper()}, N={len(records)}): Algorithm Win Distribution",
        fontsize=12,
        fontweight="bold",
    )
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    p_wins = out_dir / f"{prefix}_win_counts.png"
    fig.savefig(p_wins, dpi=180)
    plt.close(fig)
    saved.append(p_wins)

    # 3. Standardized 16-Signal Profiles across Partitioners
    sig_names = list(records[0].get("signal_names", SIGNAL_NAMES))
    sig_by_part: dict[str, list[list[float]]] = defaultdict(list)
    for rec in records:
        p = str(rec.get("partition_name", "unknown"))
        sm = rec.get("data_signals_summary", {})
        sig_by_part[p].append([float(sm.get(s, {}).get("mean", 0.0)) for s in sig_names])

    sig_mat = np.vstack([np.mean(sig_by_part[p], axis=0) for p in part_names])
    col_mu = sig_mat.mean(axis=0, keepdims=True)
    col_sd = np.maximum(sig_mat.std(axis=0, keepdims=True), 1e-6)
    sig_z = np.clip((sig_mat - col_mu) / col_sd, -2.5, 2.5)

    fig, ax = plt.subplots(figsize=(14, 6.2))
    im = ax.imshow(sig_z, cmap="coolwarm", aspect="auto", vmin=-2.5, vmax=2.5)
    ax.set_xticks(np.arange(len(sig_names)))
    ax.set_yticks(np.arange(len(part_names)))
    ax.set_xticklabels(sig_names, rotation=40, ha="right", fontsize=8.5)
    ax.set_yticklabels(part_names, fontsize=9)
    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("Standardized Signal Mean (Z-score)", fontsize=9)
    ax.set_title(
        f"16 Pre-Aggregation Signal Profiles Across Partitioners ({dataset_name.upper()})",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    p_sig = out_dir / f"{prefix}_signal_profiles.png"
    fig.savefig(p_sig, dpi=180)
    plt.close(fig)
    saved.append(p_sig)

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build unified RAG Knowledge Base and save visualizations to docs/kb/."
    )
    parser.add_argument("--dataset", type=str, default="cifar10", choices=["cifar10", "mnist", "cifar100"])
    parser.add_argument("--seeds-per-partition", type=int, default=20)
    parser.add_argument("--num-clients", type=int, default=10)
    parser.add_argument("--max-rounds", type=int, default=20)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--base-seed", type=int, default=2026)
    parser.add_argument("--kb-path", type=str, default=None)
    parser.add_argument("--viz-dir", type=str, default=str(REPO_ROOT / "docs" / "kb"))
    parser.add_argument("--plot-only", action="store_true", help="Skip training and only plot from existing JSONL.")
    args = parser.parse_args()

    kb_path = pathlib.Path(
        args.kb_path or (REPO_ROOT / "results" / f"kb_{args.dataset}_{11 * args.seeds_per_partition}.jsonl")
    )

    if args.plot_only:
        records = load_kb_jsonl(kb_path)
    else:
        records = build_knowledge_base(
            dataset_name=args.dataset,
            seeds_per_partition=args.seeds_per_partition,
            num_clients=args.num_clients,
            max_rounds=args.max_rounds,
            local_epochs=args.local_epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            patience=args.patience,
            base_rng_seed=args.base_seed,
            output_path=kb_path,
        )

    saved = visualize_knowledge_base(records, dataset_name=args.dataset, out_dir=pathlib.Path(args.viz_dir))
    print(f"[build_kb] Saved {len(saved)} visualization/table outputs to {args.viz_dir}:")
    for p in saved:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
