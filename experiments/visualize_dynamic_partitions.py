"""Visualize per-round random dynamic CIFAR-10 partitioning across clients (NO model training).

Generates 3 high-resolution figures in `results/partition_visuals/`:
  1. `01_rounds_overview_heatmaps.png`: Client x Class heatmaps for each round showing
     how (Partition + Transform), client sizes, HD, and CV change round-by-round.
  2. `02_rounds_quantity_and_metrics.png`: Client sample-size distributions & Non-IID
     metric trajectories (HD, CV(|D_k|), H_norm) across rounds.
  3. `03_sample_images_per_transform.png`: Real CIFAR-10 image strips across clients for
     all 6 transforms in TRANSFORM_REGISTRY (feature shifts & label/concept flips).

Usage:
    .venv/Scripts/python.exe experiments/visualize_dynamic_partitions.py --rounds 6 --num-partitions 10
"""

from __future__ import annotations

import argparse
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common.dynamic_partition import (
    TRANSFORM_REGISTRY,
    _load_base_cifar10_train,
    compute_partition_stats,
    load_dynamic_cifar10_partition,
    select_round_strategy,
)

CIFAR10_CLASSES = [
    "plane", "car", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def collect_rounds(
    num_rounds: int,
    num_partitions: int,
    seed: int,
    schedule_mode: str,
    alpha: float,
) -> list[dict]:
    """Run ONLY the client data-splitting & transformation step across `num_rounds`."""
    round_records = []
    for rnd in range(1, num_rounds + 1):
        p_name, t_name, r_seed = select_round_strategy(
            server_round=rnd, base_seed=seed, schedule_mode=schedule_mode
        )
        count_mat = np.zeros((num_partitions, 10), dtype=np.int64)
        client_sizes = np.zeros(num_partitions, dtype=np.int64)

        for cid in range(num_partitions):
            trainloader, _, train_labels, meta = load_dynamic_cifar10_partition(
                partition_id=cid,
                num_partitions=num_partitions,
                batch_size=64,
                server_round=rnd,
                base_seed=seed,
                schedule_mode=schedule_mode,
                alpha=alpha,
                augment=False,
                cifar_stats=False,
            )
            counts = np.bincount(np.asarray(train_labels, dtype=np.int64), minlength=10)
            count_mat[cid] = counts
            client_sizes[cid] = len(train_labels)

        stats = compute_partition_stats(count_mat)
        round_records.append(
            {
                "round": rnd,
                "partition": p_name,
                "transform": t_name,
                "seed": r_seed,
                "count_mat": count_mat,
                "sizes": client_sizes,
                **stats,
            }
        )
        print(
            f"Round {rnd:02d} | {p_name:<20} + {t_name:<25} | "
            f"HD={stats['hd']:.3f} | CV={stats['cv']:.3f} | "
            f"H_norm={stats['h_norm']:.3f} | size=[{stats['min_size']}..{stats['max_size']}]"
        )
    return round_records


def plot_round_heatmaps(records: list[dict], out_path: pathlib.Path) -> None:
    n = len(records)
    ncols = 3 if n >= 3 else n
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.1 * nrows), dpi=200)
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, rec in zip(axes_flat, records):
        mat = rec["count_mat"]
        # Normalize each row to % for clear visual comparison of label skew
        row_sums = np.maximum(mat.sum(axis=1, keepdims=True), 1)
        pct = 100.0 * mat / row_sums

        im = ax.imshow(pct, cmap="Blues", aspect="auto", vmin=0, vmax=80)
        ax.set_title(
            f"Round {rec['round']:02d}: {rec['partition']}\n+ {rec['transform']}\n"
            f"(HD={rec['hd']:.2f} · CV={rec['cv']:.2f} · H={rec['h_norm']:.2f})",
            fontsize=9.2,
            fontweight="bold",
            color="#1E3A8A",
            pad=8,
        )
        ax.set_xticks(range(10))
        ax.set_xticklabels([f"c{i}" for i in range(10)], fontsize=8)
        ax.set_yticks(range(len(rec["sizes"])))
        ax.set_yticklabels(
            [f"K{k} ({rec['sizes'][k]})" for k in range(len(rec["sizes"]))],
            fontsize=7.8,
        )
        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                val = pct[r, c]
                if val >= 15.0:
                    ax.text(
                        c, r, f"{val:.0f}%",
                        ha="center", va="center", fontsize=6.5,
                        color="white" if val > 42 else "#1E293B",
                        fontweight="bold",
                    )
        ax.set_xlabel("Class (CIFAR-10)", fontsize=8.2, color="#334155")
        ax.set_ylabel("Client (Train Samples)", fontsize=8.2, color="#334155")

    for ax in axes_flat[n:]:
        ax.axis("off")

    fig.suptitle(
        "Per-Round Dynamic CIFAR-10 Partitioning — Client × Class Distribution (%)",
        fontsize=13,
        fontweight="bold",
        color="#0F172A",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_quantity_and_metrics(records: list[dict], out_path: pathlib.Path) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 6.8), dpi=200, gridspec_kw={"height_ratios": [1.2, 1.0]})

    # Top: Client sizes per round (grouped bars for first 6 rounds)
    show_recs = records[:6]
    K = len(show_recs[0]["sizes"])
    x = np.arange(K)
    width = 0.8 / len(show_recs)
    palette = ["#2563EB", "#7C3AED", "#0D9488", "#D97706", "#DC2626", "#0284C7"]

    for i, rec in enumerate(show_recs):
        offset = (i - (len(show_recs) - 1) / 2.0) * width
        ax1.bar(
            x + offset,
            rec["sizes"],
            width=width * 0.92,
            color=palette[i % len(palette)],
            alpha=0.88,
            label=f"R{rec['round']:02d}: {rec['partition']} (CV={rec['cv']:.2f})",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Client {k}" for k in range(K)], fontsize=9)
    ax1.set_ylabel("Train Samples |D_k|", fontsize=9.5, color="#1E293B")
    ax1.set_title("Biến thiên Quy mô Dữ liệu |D_k| giữa các Clients qua từng Vòng", fontsize=11, fontweight="bold", color="#1E3A8A")
    ax1.legend(ncol=2, fontsize=8.3, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Bottom: Metrics trajectory across all rounds
    rnds = [r["round"] for r in records]
    hds = [r["hd"] for r in records]
    cvs = [r["cv"] for r in records]
    hs = [r["h_norm"] for r in records]

    ax2.plot(rnds, hds, marker="o", linewidth=2.2, color="#2563EB", label="Label Skew HD ∈ [0, 1]")
    ax2.plot(rnds, cvs, marker="s", linewidth=2.2, color="#7C3AED", label="Quantity Skew CV(|D_k|)")
    ax2.plot(rnds, hs, marker="^", linewidth=2.2, color="#0D9488", label="Mean Entropy H_norm ∈ [0, 1]")
    ax2.axhline(0.50, color="#D97706", linestyle="--", linewidth=1.2, alpha=0.75, label="Ngưỡng gãy HD = 0.50")

    ax2.set_xticks(rnds)
    ax2.set_xticklabels(
        [f"R{r['round']:02d}\n{r['partition'][:10]}\n+{r['transform'][:10]}" for r in records],
        fontsize=7.6,
    )
    ax2.set_ylabel("Giá trị chỉ số", fontsize=9.5, color="#1E293B")
    ax2.set_title("Quỹ đạo Chỉ số Non-IID (HD, CV, Entropy) thay đổi theo từng Vòng", fontsize=11, fontweight="bold", color="#1E3A8A")
    ax2.legend(ncol=4, fontsize=8.3, loc="upper right", frameon=True, facecolor="white")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_transform_image_samples(out_path: pathlib.Path, seed: int = 42) -> None:
    """Show actual CIFAR-10 sample images across clients for all 6 transforms."""
    imgs_all, y_all, _ = _load_base_cifar10_train()
    # Pick 4 representative images (class 0=plane, 1=car, 2=bird, 3=cat)
    sample_idx = []
    for cls in (0, 1, 2, 3):
        sample_idx.append(int(np.where(y_all == cls)[0][0]))
    base_imgs = imgs_all[sample_idx]  # [4, 3, 32, 32]
    base_lbls = y_all[sample_idx]

    tf_names = list(TRANSFORM_REGISTRY.keys())
    client_ids = [0, 2, 5, 9]  # Different clients to show client-dependent shift!

    fig, axes = plt.subplots(len(tf_names), len(client_ids), figsize=(8.8, 9.6), dpi=200)

    for r_idx, tf_name in enumerate(tf_names):
        tf_fn = TRANSFORM_REGISTRY[tf_name]
        for c_idx, cid in enumerate(client_ids):
            ax = axes[r_idx, c_idx]
            # Use the same base image (index c_idx % 4, or index 0 for direct visual comparison)
            # Using same image across columns makes noise/rotation/brightness shift crystal clear!
            img_in = base_imgs[0:1].clone()
            lbl_in = base_lbls[0:1].copy()
            if tf_name == "heterogeneous_label_noise":
                # Pass 10 images so 30% flip is guaranteed to show on noisy clients (cid < 4)
                img_batch = base_imgs.repeat(3, 1, 1, 1)[:10].clone()
                lbl_batch = np.tile(base_lbls, 3)[:10].copy()
                img_out_b, lbl_out_b = tf_fn(img_batch, lbl_batch, cid, 10, seed)
                # Pick first flipped image if any
                diff = np.where(lbl_out_b != lbl_batch)[0]
                pick = int(diff[0]) if len(diff) > 0 else 0
                img_show = img_out_b[pick]
                orig_l, new_l = int(lbl_batch[pick]), int(lbl_out_b[pick])
            else:
                img_out, lbl_out = tf_fn(img_in, lbl_in, cid, 10, seed)
                img_show = img_out[0]
                orig_l, new_l = int(lbl_in[0]), int(lbl_out[0])

            ax.imshow(img_show.permute(1, 2, 0).numpy())
            ax.set_xticks([])
            ax.set_yticks([])

            if r_idx == 0:
                ax.set_title(f"Client {cid}", fontsize=9.5, fontweight="bold", color="#1E3A8A")
            if c_idx == 0:
                ax.set_ylabel(tf_name, fontsize=8.4, fontweight="bold", color="#0F172A", rotation=0, ha="right", va="center", labelpad=8)

            lbl_txt = (
                f"{CIFAR10_CLASSES[orig_l]} → {CIFAR10_CLASSES[new_l]} !"
                if new_l != orig_l
                else f"y={CIFAR10_CLASSES[new_l]}"
            )
            ax.set_xlabel(
                lbl_txt,
                fontsize=7.8,
                fontweight="bold" if new_l != orig_l else "normal",
                color="#DC2626" if new_l != orig_l else "#334155",
                labelpad=2,
            )

    fig.suptitle(
        "Minh họa 6 Phép Biến Đổi Cục Bộ (TRANSFORM_REGISTRY) trên Ảnh CIFAR-10 Thật theo Client",
        fontsize=11.5,
        fontweight="bold",
        color="#0F172A",
        y=0.995,
    )
    plt.tight_layout(rect=[0.12, 0, 1, 0.97])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize Per-Round Dynamic CIFAR-10 Partitioning (No Training)")
    parser.add_argument("--rounds", type=int, default=6, help="Number of dynamic rounds to visualize")
    parser.add_argument("--num-partitions", type=int, default=10, help="Number of FL clients")
    parser.add_argument("--alpha", type=float, default=0.3, help="Dirichlet alpha")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed")
    parser.add_argument("--schedule-mode", choices=["random", "cyclic", "phased"], default="random")
    args = parser.parse_args()

    out_dir = REPO_ROOT / "results" / "partition_visuals"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Visualizing {args.rounds} {args.schedule_mode.upper()} Dynamic Rounds (K={args.num_partitions}, NO training) ===")
    records = collect_rounds(
        num_rounds=args.rounds,
        num_partitions=args.num_partitions,
        seed=args.seed,
        schedule_mode=args.schedule_mode,
        alpha=args.alpha,
    )

    p1 = out_dir / "01_rounds_overview_heatmaps.png"
    p2 = out_dir / "02_rounds_quantity_and_metrics.png"
    p3 = out_dir / "03_sample_images_per_transform.png"

    plot_round_heatmaps(records, p1)
    plot_quantity_and_metrics(records, p2)
    plot_transform_image_samples(p3, seed=args.seed)

    print("\nGenerated visualization figures:")
    print(f"  1. {p1}")
    print(f"  2. {p2}")
    print(f"  3. {p3}")


if __name__ == "__main__":
    main()
