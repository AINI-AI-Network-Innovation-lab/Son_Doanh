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

PARTITION_LABELS: dict[str, str] = {
    "balanced_iid": "Balanced IID",
    "inner_dirichlet": "Inner Dirichlet (α=0.3)",
    "classwise_dirichlet": "Class-wise Dirichlet (α=0.25)",
    "pathological_k2": "Pathological Shards (K=2)",
    "majority_skew": "Majority Class Skew",
    "rare_class_isolated": "Isolated Rare Classes",
    "log_normal_quantity": "Log-Normal Quantity Skew",
    "coupled_qty_label": "Coupled Quantity-Label Skew",
    "fds_embedding": "Feature-Clustered (FDS)",
    "dirichlet_sinkhorn": "Dirichlet-Sinkhorn (α=0.2)",
    "left_tail_overfit": "Left-Tail Small Clients",
}

SIGNAL_LABELS: dict[str, str] = {
    "log_n_eff": "Eff. Sample Scale",
    "r_dup": "Duplication Ratio",
    "S_entropy": "Label Entropy",
    "HD_uniform": "Hellinger Dist.",
    "m_missing_tau5": "Missing Class Frac.",
    "log_IR_capped": "Log Imbalance Ratio",
    "label_peer_align": "Label Peer Align.",
    "mu_luminance": "Mean Luminance",
    "sigma_contrast": "Contrast Std.",
    "r_clip_sat": "Saturated Pixels",
    "r_hf_noise": "HF Noise Ratio",
    "edge_anisotropy": "Edge Anisotropy",
    "vendi_diversity": "Vendi Diversity",
    "feat_mmd_peer": "Feature MMD Peer",
    "r_knn_disagree": "kNN Label Disagree.",
    "pre_update_loss": "Pre-Update Loss",
}


def _fmt_partition(name: str) -> str:
    return PARTITION_LABELS.get(name, name.replace("_", " ").title())


def _fmt_signal(name: str) -> str:
    return SIGNAL_LABELS.get(name, name.replace("_", " ").title())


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
        writer.writerow(
            ["Partition Regime", "Scenarios (N)"]
            + [f"{a} Acc. (%)" for a in algo_names]
            + ["Best Algorithm"]
        )
        for i, p in enumerate(part_names):
            best_idx = int(np.argmax(g_mean[i]))
            writer.writerow(
                [_fmt_partition(p), len(by_part_global[p])]
                + [f"{g_mean[i, j] * 100.0:.2f} ± {g_std[i, j] * 100.0:.2f}" for j in range(len(algo_names))]
                + [algo_names[best_idx]]
            )

    return part_names, algo_names, g_mean, c_mean


def visualize_knowledge_base(
    records: list[dict[str, Any]],
    dataset_name: str,
    out_dir: pathlib.Path,
) -> list[pathlib.Path]:
    """Generate conference-ready Seaborn/Matplotlib 2D figures (300 DPI PNG + vector PDF) in `docs/kb/`."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    import seaborn as sns

    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    if not records:
        raise ValueError("No knowledge-base records found to visualize.")

    prefix = f"kb_{dataset_name.lower()}"
    csv_path = out_dir / f"{prefix}_summary.csv"
    part_names, algo_names, g_mean, _ = _export_kb_summary_csv(records, csv_path)
    part_labels = [_fmt_partition(p) for p in part_names]
    saved: list[pathlib.Path] = [csv_path]

    def _save_fig(fig: Any, stem: str) -> None:
        p_png = out_dir / f"{stem}.png"
        p_pdf = out_dir / f"{stem}.pdf"
        fig.savefig(p_png, dpi=300, bbox_inches="tight")
        fig.savefig(p_pdf, bbox_inches="tight")
        plt.close(fig)
        saved.extend([p_png, p_pdf])

    # 1. Seaborn Partitioner x Algorithm Accuracy Heatmap
    fig, ax = plt.subplots(figsize=(10.8, max(3.2, 0.52 * len(part_names) + 1.8)))
    data_pct = g_mean * 100.0
    annot_mat = np.empty_like(data_pct, dtype=object)
    for i in range(len(part_names)):
        best_j = int(np.argmax(g_mean[i]))
        for j in range(len(algo_names)):
            annot_mat[i, j] = f"{data_pct[i, j]:.1f}*" if j == best_j else f"{data_pct[i, j]:.1f}"

    sns.heatmap(
        data_pct,
        ax=ax,
        cmap="YlGnBu",
        annot=annot_mat,
        fmt="",
        linewidths=0.6,
        linecolor="white",
        xticklabels=algo_names,
        yticklabels=part_labels,
        annot_kws={"fontsize": 8.0},
        cbar_kws={"label": "Mean Global Test Accuracy (%)", "shrink": 0.88, "pad": 0.02},
    )
    # Bold the row-best annotation cells
    for i in range(len(part_names)):
        best_j = int(np.argmax(g_mean[i]))
        txt = ax.texts[i * len(algo_names) + best_j]
        txt.set_fontweight("bold")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=32, ha="right")
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    ax.set_xlabel("Candidate FL Aggregation Algorithm")
    ax.set_ylabel("Data Partitioning Regime")
    ax.set_title(
        f"Knowledge Base ({dataset_name.upper()}, N={len(records)}): Mean Global Test Accuracy (* = row best)",
        fontweight="bold",
        pad=10,
    )
    fig.tight_layout()
    _save_fig(fig, f"{prefix}_algo_heatmap")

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
    fig, ax = plt.subplots(figsize=(9.5, 4.1))
    w = 0.38
    b1 = ax.bar(x - w / 2, win1, width=w, label="Rank #1 Wins", color="#2b6cb0", edgecolor="#1a365d", linewidth=0.5)
    b2 = ax.bar(
        x + w / 2, top3, width=w, label="Top-3 Appearances", color="#dd6b20", alpha=0.88, edgecolor="#7b341e", linewidth=0.5
    )
    max_h = max(int(win1.max()) if win1.size else 0, int(top3.max()) if top3.size else 0, 1)
    y_pad = max(0.05 * max_h, 0.08)
    for bars in (b1, b2):
        for bar in bars:
            h = int(bar.get_height())
            if h > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + y_pad * 0.4,
                    str(h),
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                )
    ax.set_ylim(0, max_h * 1.18 + 0.1)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xticks(x)
    ax.set_xticklabels(algo_names, rotation=28, ha="right")
    ax.set_xlabel("Candidate FL Aggregation Algorithm")
    ax.set_ylabel("Number of Scenarios")
    ax.set_title(
        f"Knowledge Base ({dataset_name.upper()}, N={len(records)}): Algorithm Win Distribution",
        fontweight="bold",
        pad=10,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False)
    fig.tight_layout()
    _save_fig(fig, f"{prefix}_win_counts")

    # 3. Seaborn Accuracy Distribution (Boxplot + Stripplot) across all scenarios (shows median, IQR & worst-case tail)
    algo_col: list[str] = []
    acc_col: list[float] = []
    for rec in records:
        g = rec.get("global_test_acc", rec.get("accuracy_mean", []))
        if len(g) == len(algo_names):
            for name, val in zip(algo_names, g):
                algo_col.append(name)
                acc_col.append(float(val) * 100.0)
    if acc_col:
        fig, ax = plt.subplots(figsize=(10.2, 4.3))
        sns.boxplot(
            x=algo_col,
            y=acc_col,
            ax=ax,
            color="#cfe2f3",
            width=0.55,
            fliersize=0,
            linewidth=0.9,
        )
        sns.stripplot(
            x=algo_col,
            y=acc_col,
            ax=ax,
            color="#1a365d",
            size=3.8,
            alpha=0.65,
            jitter=0.18,
        )
        plt.setp(ax.get_xticklabels(), rotation=28, ha="right")
        ax.set_xlabel("Candidate FL Aggregation Algorithm")
        ax.set_ylabel("Global Test Accuracy (%)")
        ax.set_title(
            f"Knowledge Base ({dataset_name.upper()}, N={len(records)}): Per-Algorithm Accuracy Distribution",
            fontweight="bold",
            pad=10,
        )
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        fig.tight_layout()
        _save_fig(fig, f"{prefix}_algo_distribution")

    # 4. Seaborn Standardized 16-Signal Profiles across Partitioners
    sig_names = list(records[0].get("signal_names", SIGNAL_NAMES))
    sig_labels = [_fmt_signal(s) for s in sig_names]
    sig_by_part: dict[str, list[list[float]]] = defaultdict(list)
    for rec in records:
        p = str(rec.get("partition_name", "unknown"))
        sm = rec.get("data_signals_summary", {})
        sig_by_part[p].append([float(sm.get(s, {}).get("mean", 0.0)) for s in sig_names])

    sig_mat = np.vstack([np.mean(sig_by_part[p], axis=0) for p in part_names])
    col_mu = sig_mat.mean(axis=0, keepdims=True)
    col_sd = np.maximum(sig_mat.std(axis=0, keepdims=True), 1e-6)
    sig_z = np.clip((sig_mat - col_mu) / col_sd, -2.5, 2.5)

    fig, ax = plt.subplots(figsize=(11.8, max(3.2, 0.50 * len(part_names) + 1.8)))
    sns.heatmap(
        sig_z,
        ax=ax,
        cmap="RdBu_r",
        center=0.0,
        vmin=-2.5,
        vmax=2.5,
        linewidths=0.5,
        linecolor="white",
        xticklabels=sig_labels,
        yticklabels=part_labels,
        cbar_kws={"label": "Standardized Signal Mean (Z-score)", "shrink": 0.88, "pad": 0.02},
    )
    ax.set_xticklabels(ax.get_xticklabels(), rotation=38, ha="right")
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    ax.set_xlabel("Pre-Aggregation Client Signal")
    ax.set_ylabel("Data Partitioning Regime")
    ax.set_title(
        f"16 Pre-Aggregation Signal Profiles Across Partitioners ({dataset_name.upper()})",
        fontweight="bold",
        pad=10,
    )
    fig.tight_layout()
    _save_fig(fig, f"{prefix}_signal_profiles")

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build unified RAG Knowledge Base and save conference-ready visualizations to docs/kb/."
    )
    parser.add_argument("--dataset", type=str, default="cifar10", choices=["cifar10", "tiny_imagenet"])
    parser.add_argument(
        "--arch",
        type=str,
        default="auto",
        choices=["auto", "lenet", "resnet20_gn", "resnet18_gn", "resnet18"],
    )
    parser.add_argument("--seeds-per-partition", type=int, default=20)
    parser.add_argument("--num-clients", type=int, default=10)
    parser.add_argument("--max-rounds", type=int, default=20)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--loss-patience", type=int, default=3)
    parser.add_argument(
        "--base-seed",
        type=int,
        default=None,
        help="Optional RNG seed; omit for genuinely random seeds.",
    )
    parser.add_argument(
        "--partitioners",
        type=str,
        default=None,
        help="Optional comma-separated subset of partitioners (e.g., balanced_iid,pathological_k2) for fast smoke tests.",
    )
    parser.add_argument("--kb-path", type=str, default=None)
    parser.add_argument("--viz-dir", type=str, default=str(REPO_ROOT / "docs" / "kb"))
    parser.add_argument("--no-plot", action="store_true", help="Only build & save JSONL data; skip plotting.")
    parser.add_argument("--plot-only", action="store_true", help="Skip training and only plot from existing JSONL.")
    args = parser.parse_args()

    selected_parts = (
        [p.strip() for p in args.partitioners.split(",") if p.strip()]
        if args.partitioners
        else None
    )
    n_parts = len(selected_parts) if selected_parts else 11
    kb_path = pathlib.Path(
        args.kb_path or (REPO_ROOT / "results" / f"kb_{args.dataset}_{n_parts * args.seeds_per_partition}.jsonl")
    )

    if args.plot_only:
        records = load_kb_jsonl(kb_path)
    else:
        records = build_knowledge_base(
            dataset_name=args.dataset,
            arch=args.arch,
            seeds_per_partition=args.seeds_per_partition,
            num_clients=args.num_clients,
            max_rounds=args.max_rounds,
            local_epochs=args.local_epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            patience=args.patience,
            loss_patience=args.loss_patience,
            base_rng_seed=args.base_seed,
            output_path=kb_path,
            partition_names=selected_parts,
        )
        print(f"[build_kb] Saved {len(records)} KB records to {kb_path}")

    if args.no_plot:
        return

    saved = visualize_knowledge_base(records, dataset_name=args.dataset, out_dir=pathlib.Path(args.viz_dir))
    print(f"[build_kb] Saved {len(saved)} visualization/table outputs to {args.viz_dir}:")
    for p in saved:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
