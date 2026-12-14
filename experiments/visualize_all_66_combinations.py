"""Run ALL 66 combinations (11 Partitions x 6 Transforms) on CIFAR-10 and export charts.

Outputs in `result/dynamic_partition_viz/all_combinations/`:
  - `00_all_66_combinations_summary.png`: 3-panel 11x6 master heatmap (HD, CV, Label Flip % / Pixel L1 Delta).
  - `00_all_66_combinations_metrics.csv`: Complete numeric table for all 66 combinations.
  - `01_<partition>.png` .. `11_<partition>.png`: 11 high-res 2x3 grids (each partitioner x all 6 transforms).

Usage:
    .venv/Scripts/python.exe experiments/visualize_all_66_combinations.py --num-partitions 10 --seed 42
"""

from __future__ import annotations

import argparse
import csv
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


def plot_partition_grid(
    p_idx: int,
    p_name: str,
    tf_results: list[dict],
    out_path: pathlib.Path,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15.4, 8.2), dpi=180)
    axes_flat = axes.ravel()

    for ax, rec in zip(axes_flat, tf_results):
        mat = rec["count_mat"]
        sizes = rec["sizes"]
        pct = 100.0 * mat / np.maximum(mat.sum(axis=1, keepdims=True), 1)

        ax.imshow(pct, cmap="Blues", aspect="auto", vmin=0, vmax=80)
        flip_tag = f" · Flip={rec['label_flip_rate']*100:.0f}%" if rec["label_flip_rate"] > 0.001 else ""
        pix_tag = f" · PixΔ={rec['pixel_l1_delta']:.3f}" if rec["pixel_l1_delta"] > 0.001 else ""
        ax.set_title(
            f"+ {rec['transform']}\n"
            f"HD={rec['hd']:.2f} · CV={rec['cv']:.2f} · H={rec['h_norm']:.2f}{flip_tag}{pix_tag}",
            fontsize=9.2,
            fontweight="bold",
            color="#1E3A8A",
            pad=7,
        )
        ax.set_xticks(range(10))
        ax.set_xticklabels([f"c{i}" for i in range(10)], fontsize=8)
        ax.set_yticks(range(len(sizes)))
        ax.set_yticklabels([f"K{k} ({sizes[k]})" for k in range(len(sizes))], fontsize=7.8)

        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                val = pct[r, c]
                if val >= 15.0:
                    ax.text(
                        c, r, f"{val:.0f}%",
                        ha="center", va="center", fontsize=6.4,
                        color="white" if val > 42 else "#1E293B",
                        fontweight="bold",
                    )
        ax.set_xlabel("Class (CIFAR-10)", fontsize=8.0, color="#334155")
        ax.set_ylabel("Client (Samples)", fontsize=8.0, color="#334155")

    fig.suptitle(
        f"[{p_idx:02d}/11] Cách chia: {p_name} — Kết hợp đủ 6 Phép Biến Đổi (Client × Class %)",
        fontsize=13,
        fontweight="bold",
        color="#0F172A",
        y=0.992,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.962])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_master_summary(
    p_names: list[str],
    t_names: list[str],
    hd_mat: np.ndarray,
    cv_mat: np.ndarray,
    flip_mat: np.ndarray,
    pix_mat: np.ndarray,
    out_path: pathlib.Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 6.2), dpi=200, sharey=True)

    panels = [
        (axes[0], hd_mat, "A. Label Skew — Hellinger HD ∈ [0, 1]", "Blues", 0.0, 0.85, "{:.2f}"),
        (axes[1], cv_mat, "B. Quantity Skew — CV(|D_k|)", "Purples", 0.0, 1.0, "{:.2f}"),
        (axes[2], flip_mat * 100.0 + pix_mat * 100.0, "C. Tác động Biến đổi (Flip% / PixΔ)", "Oranges", 0.0, 25.0, None),
    ]

    short_t = [
        t.replace("gaussian_noise_graded", "gauss_noise")
         .replace("rotation_clusters", "rotation")
         .replace("brightness_contrast_shift", "bright_shift")
         .replace("cluster_label_swapping", "label_swap")
         .replace("heterogeneous_label_noise", "label_noise")
        for t in t_names
    ]

    for idx, (ax, mat, title, cmap, vmin, vmax, fmt) in enumerate(panels):
        ax.imshow(mat, cmap=cmap, aspect="auto", vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=10.5, fontweight="bold", color="#1E3A8A", pad=10)
        ax.set_xticks(range(len(t_names)))
        ax.set_xticklabels(short_t, fontsize=8.3, rotation=22, ha="right", fontweight="bold")
        if idx == 0:
            ax.set_yticks(range(len(p_names)))
            ax.set_yticklabels([f"{i+1:02d}. {p}" for i, p in enumerate(p_names)], fontsize=8.6, fontweight="bold")

        for r in range(len(p_names)):
            for c in range(len(t_names)):
                if idx < 2:
                    v = mat[r, c]
                    txt = fmt.format(v)
                    dark = v > (vmax * 0.55)
                else:
                    fl = flip_mat[r, c] * 100.0
                    px = pix_mat[r, c]
                    if fl > 0.1:
                        txt = f"F:{fl:.0f}%"
                        dark = fl > 10.0
                    elif px > 0.001:
                        txt = f"Δ:{px:.2f}"
                        dark = px > 0.12
                    else:
                        txt = "clean"
                        dark = False
                ax.text(
                    c, r, txt, ha="center", va="center", fontsize=7.6,
                    color="white" if dark else "#1E293B",
                    fontweight="bold" if dark else "normal",
                )

    fig.suptitle(
        "Tổng hợp toàn bộ 66 Tổ hợp (11 Cách chia × 6 Cách biến đổi) trên CIFAR-10 (K = 10 Clients)",
        fontsize=13,
        fontweight="bold",
        color="#0F172A",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize all 11x6=66 CIFAR-10 dynamic combinations")
    parser.add_argument("--num-partitions", type=int, default=10)
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    imgs_all, y_all, feats_all = _load_base_cifar10_train()
    p_names = list(PARTITION_REGISTRY.keys())
    t_names = list(TRANSFORM_REGISTRY.keys())

    out_dir = REPO_ROOT / "result" / "dynamic_partition_viz" / "all_combinations"
    out_dir.mkdir(parents=True, exist_ok=True)

    hd_mat = np.zeros((len(p_names), len(t_names)), dtype=np.float64)
    cv_mat = np.zeros((len(p_names), len(t_names)), dtype=np.float64)
    flip_mat = np.zeros((len(p_names), len(t_names)), dtype=np.float64)
    pix_mat = np.zeros((len(p_names), len(t_names)), dtype=np.float64)
    csv_rows = []

    print(f"=== Running ALL {len(p_names)} x {len(t_names)} = {len(p_names)*len(t_names)} combinations (K={args.num_partitions}) ===")

    for pi, p_name in enumerate(p_names):
        part_fn = PARTITION_REGISTRY[p_name]
        # Compute index partition once for this partitioner
        parts = part_fn(y_all, feats_all, args.num_partitions, args.seed + pi * 101, {"alpha": args.alpha})

        tf_results = []
        for ti, t_name in enumerate(t_names):
            tf_fn = TRANSFORM_REGISTRY[t_name]
            count_mat = np.zeros((args.num_partitions, 10), dtype=np.int64)
            sizes = np.zeros(args.num_partitions, dtype=np.int64)
            total_flipped = 0
            total_n = 0
            pix_deltas = []

            for cid in range(args.num_partitions):
                idx = parts[cid]
                raw_y = y_all[idx]
                # For speed, compute pixel L1 delta on up to 256 samples per client (exact for full set too)
                probe_idx = idx[: min(256, len(idx))]
                raw_imgs_probe = imgs_all[probe_idx]
                tf_imgs_probe, _ = tf_fn(
                    raw_imgs_probe.clone(), y_all[probe_idx].copy(), cid, args.num_partitions, args.seed
                )
                pix_deltas.append(float(np.abs(tf_imgs_probe.numpy() - raw_imgs_probe.numpy()).mean()))

                # Run label transform on all indices of client cid (zero image copy needed for label stats)
                _, tf_y = tf_fn(
                    raw_imgs_probe[:1].clone(), raw_y.copy(), cid, args.num_partitions, args.seed
                )
                count_mat[cid] = np.bincount(tf_y, minlength=10)
                sizes[cid] = len(tf_y)
                total_flipped += int(np.sum(tf_y != raw_y))
                total_n += len(raw_y)

            stats = compute_partition_stats(count_mat)
            flip_rate = total_flipped / max(1, total_n)
            mean_pix_delta = float(np.mean(pix_deltas))

            hd_mat[pi, ti] = stats["hd"]
            cv_mat[pi, ti] = stats["cv"]
            flip_mat[pi, ti] = flip_rate
            pix_mat[pi, ti] = mean_pix_delta

            rec = {
                "partition": p_name,
                "transform": t_name,
                "count_mat": count_mat,
                "sizes": sizes,
                "label_flip_rate": flip_rate,
                "pixel_l1_delta": mean_pix_delta,
                **stats,
            }
            tf_results.append(rec)
            csv_rows.append(
                [
                    p_name, t_name, round(stats["hd"], 4), round(stats["cv"], 4),
                    round(stats["h_norm"], 4), stats["min_size"], stats["max_size"],
                    round(flip_rate, 4), round(mean_pix_delta, 4),
                ]
            )

        fig_path = out_dir / f"{pi+1:02d}_{p_name}.png"
        plot_partition_grid(pi + 1, p_name, tf_results, fig_path)
        print(f"  [{pi+1:02d}/11] Saved {fig_path.name} (HD range {hd_mat[pi].min():.2f}..{hd_mat[pi].max():.2f}, CV={cv_mat[pi, 0]:.2f})")

    master_png = out_dir / "00_all_66_combinations_summary.png"
    plot_master_summary(p_names, t_names, hd_mat, cv_mat, flip_mat, pix_mat, master_png)

    csv_path = out_dir / "00_all_66_combinations_metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["partition", "transform", "hd", "cv_size", "h_norm", "min_size", "max_size", "label_flip_rate", "pixel_l1_delta"])
        w.writerows(csv_rows)

    print(f"\nDONE! Generated 12 PNGs + 1 CSV covering all 66 combinations in {time.perf_counter()-t0:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
