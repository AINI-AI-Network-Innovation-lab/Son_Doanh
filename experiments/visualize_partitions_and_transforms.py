"""Generate clean, non-redundant visualizations for all 11 partitioners and 6 transforms.

Outputs in `results/partition_visuals/`:
  - `00_transforms_visual_guide.png`: 1 figure illustrating all 6 client-level transforms
    on real CIFAR-10 images (feature shifts + label/concept flips).
  - `partitions/01_<name>.png` .. `11_<name>.png`: 1 figure per partitioning strategy
    with 2 panels: Left = Client x Class (%) heatmap, Right = Client sample sizes |D_k|.

Usage:
    .venv/Scripts/python.exe experiments/visualize_partitions_and_transforms.py
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common.dynamic_partition import (
    PARTITION_REGISTRY,
    TRANSFORM_REGISTRY,
    _load_base_cifar10_train,
    compute_partition_stats,
)

CIFAR10_CLASSES = [
    "plane", "car", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def plot_transforms_guide(out_path: pathlib.Path, seed: int = 42) -> None:
    """Single visual guide showing how all 6 transforms alter CIFAR-10 images & labels."""
    imgs_all, y_all, _ = _load_base_cifar10_train()
    sample_idx = [int(np.where(y_all == c)[0][0]) for c in (0, 1, 2, 3)]
    base_imgs = imgs_all[sample_idx]
    base_lbls = y_all[sample_idx]

    tf_names = list(TRANSFORM_REGISTRY.keys())
    tf_desc = {
        "identity": "identity\n(Giữ nguyên gốc)",
        "gaussian_noise_graded": "gaussian_noise_graded\n(Nhiễu tăng theo Client)",
        "rotation_clusters": "rotation_clusters\n(Xoay 0°/90°/180°/270°)",
        "brightness_contrast_shift": "brightness_contrast_shift\n(Lệch sáng & tương phản)",
        "heterogeneous_label_noise": "heterogeneous_label_noise\n(Nhiễu nhãn 30% ở 40% máy)",
    }
    client_ids = [0, 2, 5, 9]

    fig, axes = plt.subplots(len(tf_names), len(client_ids), figsize=(9.8, 10.2), dpi=200)

    for r_idx, tf_name in enumerate(tf_names):
        tf_fn = TRANSFORM_REGISTRY[tf_name]
        for c_idx, cid in enumerate(client_ids):
            ax = axes[r_idx, c_idx]
            if tf_name == "heterogeneous_label_noise":
                img_b = base_imgs.repeat(3, 1, 1, 1)[:10].clone()
                lbl_b = np.tile(base_lbls, 3)[:10].copy()
                img_out_b, lbl_out_b = tf_fn(img_b, lbl_b, cid, 10, seed)
                diff = np.where(lbl_out_b != lbl_b)[0]
                pick = int(diff[0]) if len(diff) > 0 else 0
                img_show = img_out_b[pick]
                orig_l, new_l = int(lbl_b[pick]), int(lbl_out_b[pick])
            else:
                img_out, lbl_out = tf_fn(base_imgs[0:1].clone(), base_lbls[0:1].copy(), cid, 10, seed)
                img_show = img_out[0]
                orig_l, new_l = int(base_lbls[0]), int(lbl_out[0])

            ax.imshow(img_show.permute(1, 2, 0).numpy())
            ax.set_xticks([])
            ax.set_yticks([])

            if r_idx == 0:
                ax.set_title(f"Client {cid}", fontsize=10, fontweight="bold", color="#1E3A8A")
            if c_idx == 0:
                ax.set_ylabel(
                    tf_desc[tf_name],
                    fontsize=8.3,
                    fontweight="bold",
                    color="#0F172A",
                    rotation=0,
                    ha="right",
                    va="center",
                    labelpad=10,
                )

            if new_l != orig_l:
                ax.set_xlabel(
                    f"{CIFAR10_CLASSES[orig_l]} → {CIFAR10_CLASSES[new_l]} !",
                    fontsize=8.2, fontweight="bold", color="#DC2626", labelpad=3,
                )
            else:
                ax.set_xlabel(f"y = {CIFAR10_CLASSES[new_l]}", fontsize=8.0, color="#334155", labelpad=3)

    fig.suptitle(
        "Minh họa 6 Phép Biến Đổi Cục Bộ (Feature Shift & Concept/Label Shift) trên Ảnh CIFAR-10 Thật",
        fontsize=11.5, fontweight="bold", color="#0F172A", y=0.992,
    )
    plt.tight_layout(rect=[0.18, 0, 1, 0.968])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_single_partition(
    p_idx: int,
    p_name: str,
    count_mat: np.ndarray,
    stats: dict[str, float],
    out_path: pathlib.Path,
) -> None:
    """Single clean 2-panel chart for one partitioning strategy: Label Heatmap + Quantity Bars."""
    K = count_mat.shape[0]
    sizes = count_mat.sum(axis=1)
    pct = 100.0 * count_mat / np.maximum(sizes[:, None], 1)

    fig, (ax_hm, ax_bar) = plt.subplots(
        1, 2, figsize=(11.6, 4.6), dpi=200, gridspec_kw={"width_ratios": [1.55, 1.0]}
    )

    # Left: Client x Class (%) heatmap
    ax_hm.imshow(pct, cmap="Blues", aspect="auto", vmin=0, vmax=80)
    ax_hm.set_title(
        f"Phân bố Nhãn theo Client (HD = {stats['hd']:.2f} · H_norm = {stats['h_norm']:.2f})",
        fontsize=10.2, fontweight="bold", color="#1E3A8A", pad=8,
    )
    ax_hm.set_xticks(range(10))
    ax_hm.set_xticklabels(CIFAR10_CLASSES, fontsize=8.0, rotation=25, ha="right")
    ax_hm.set_yticks(range(K))
    ax_hm.set_yticklabels([f"Client {k}" for k in range(K)], fontsize=8.5)
    for r in range(K):
        for c in range(10):
            val = pct[r, c]
            if val >= 12.0:
                ax_hm.text(
                    c, r, f"{val:.0f}%",
                    ha="center", va="center", fontsize=7.0,
                    color="white" if val > 42 else "#1E293B",
                    fontweight="bold",
                )

    # Right: Horizontal bar chart of client sizes |D_k| (aligned top-to-bottom with heatmap)
    y_pos = np.arange(K)
    mean_sz = float(np.mean(sizes))
    bars = ax_bar.barh(y_pos, sizes, color="#7C3AED", alpha=0.88, height=0.68)
    ax_bar.axvline(mean_sz, color="#D97706", linestyle="--", linewidth=1.6, label=f"TB = {mean_sz:.0f}")
    ax_bar.invert_yaxis()
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels([f"C{k}" for k in range(K)], fontsize=8.5)
    ax_bar.set_xlabel("Số mẫu |D_k|", fontsize=9.0, color="#1E293B")
    ax_bar.set_title(
        f"Quy mô Mẫu mỗi Client (CV = {stats['cv']:.2f} · TB = {mean_sz:.0f})",
        fontsize=10.2, fontweight="bold", color="#5B21B6", pad=8,
    )
    ax_bar.set_xlim(0, max(sizes.max() * 1.20, 100))
    for bar, sz in zip(bars, sizes):
        ax_bar.text(
            sz + sizes.max() * 0.02, bar.get_y() + bar.get_height() / 2,
            f"{int(sz)}", va="center", fontsize=8.0, fontweight="bold", color="#1E293B",
        )
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.grid(axis="x", linestyle="--", alpha=0.35)

    fig.suptitle(
        f"[{p_idx:02d}/11] Cách chia dữ liệu: {p_name} (CIFAR-10, K = {K} Clients)",
        fontsize=12.2, fontweight="bold", color="#0F172A", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export 1 transform guide + 1 chart per partitioner")
    parser.add_argument("--num-partitions", type=int, default=10)
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    _, y_all, feats_all = _load_base_cifar10_train()

    out_root = REPO_ROOT / "results" / "partition_visuals"
    part_dir = out_root / "partitions"
    part_dir.mkdir(parents=True, exist_ok=True)

    # 1. Single figure illustrating all 6 transforms
    tf_path = out_root / "00_transforms_visual_guide.png"
    plot_transforms_guide(tf_path, seed=args.seed)
    print(f"Saved transform guide: {tf_path}")

    # 2. One 2-panel figure per partitioning method (11 files)
    for pi, (p_name, part_fn) in enumerate(PARTITION_REGISTRY.items(), start=1):
        parts = part_fn(y_all, feats_all, args.num_partitions, args.seed + pi * 101, {"alpha": args.alpha})
        count_mat = np.zeros((args.num_partitions, 10), dtype=np.int64)
        for cid in range(args.num_partitions):
            count_mat[cid] = np.bincount(y_all[parts[cid]], minlength=10)
        stats = compute_partition_stats(count_mat)

        fig_path = part_dir / f"{pi:02d}_{p_name}.png"
        plot_single_partition(pi, p_name, count_mat, stats, fig_path)
        print(
            f"  [{pi:02d}/11] {fig_path.name:<32} | HD={stats['hd']:.2f} | "
            f"CV={stats['cv']:.2f} | H={stats['h_norm']:.2f} | size=[{stats['min_size']}..{stats['max_size']}]"
        )

    print(f"\nDONE in {time.perf_counter()-t0:.1f}s!")


if __name__ == "__main__":
    main()
