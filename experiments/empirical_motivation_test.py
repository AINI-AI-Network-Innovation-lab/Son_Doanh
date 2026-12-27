"""Empirical Motivation Diagnostic Experiment (Section 3.2).

Demonstrates the two opposite failure modes of a symmetric data-only drift gate
(d_t > tau) on CIFAR-10 (K=10 clients, ResNet-18-GN) under a 4-phase diagnostic
regime shift (S4: approx-IID -> Non-IID A -> Non-IID B -> approx-IID):
  1. False Negative (missed inter-Non-IID shock): Non-IID A -> Non-IID B yields
     low aggregate data-only drift d_t <= tau because class-permutation-invariant
     statistics look similar, while Signal #16 (pre_update_loss) spikes sharply.
  2. False Positive (redundant LLM call on easy shift): Non-IID B -> approx-IID
     yields large d_t > tau, causing a data-only gate to waste an LLM call even
     though loss drops and zero-cost FedAvg fallback suffices.

Outputs:
  - docs/paper/figures/empirical_motivation.pdf
  - docs/paper/figures/empirical_motivation.png
  - docs/paper/figures/empirical_motivation_log.json
"""

from __future__ import annotations

import copy
import json
import pathlib
import sys
import time
from typing import Any

import numpy as np
import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.partition_methods import PARTITIONERS
from llm_selector.client_signals import SIGNAL_NAMES, extract_client_signals_from_splits
from llm_selector.fast_ops import fast_eval_accuracy, fast_train_ce
from llm_selector.kb_builder import _build_global_test_tensors, build_model
from llm_selector.retrievers.base import (
    fit_zscore,
    l2_normalize_rows,
    pairwise_distance,
    summary_to_vector,
    transform_zscore,
)
from llm_selector.retrievers.drift_gate import RiskAwareDriftGate
from llm_selector.signals.splits import build_client_train_splits, resolve_device

DATA_ONLY_SIGNALS = [s for s in SIGNAL_NAMES if s != "pre_update_loss"]
CIFAR_MEAN = (0.5, 0.5, 0.5)
CIFAR_STD = (0.5, 0.5, 0.5)


def _normalize_imgs(imgs: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(CIFAR_MEAN, dtype=imgs.dtype).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR_STD, dtype=imgs.dtype).view(1, 3, 1, 1)
    return (imgs - mean) / std


def _fedavg_sd(sds: list[dict[str, torch.Tensor]], counts: list[int]) -> dict[str, torch.Tensor]:
    total = float(max(1, sum(counts)))
    out: dict[str, torch.Tensor] = {}
    for k in sds[0].keys():
        if sds[0][k].is_floating_point():
            acc = torch.zeros_like(sds[0][k], dtype=torch.float32)
            for sd, w in zip(sds, counts):
                acc += sd[k].float() * (float(w) / total)
            out[k] = acc.to(dtype=sds[0][k].dtype)
        else:
            out[k] = sds[0][k]
    return out


def _fit_reference_scaler(subsample_ratio: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Fit Z-score scaler on a compact multi-partition reference bank (11 partitioners)."""
    vecs = []
    for p_name in PARTITIONERS.keys():
        splits = build_client_train_splits(
            partition_name=p_name,
            seed=7,
            num_partitions=10,
            subsample_ratio=subsample_ratio,
            dataset_name="cifar10",
        )
        sig = extract_client_signals_from_splits(
            splits, num_classes=10, device="cpu", model=None
        )
        vecs.append(summary_to_vector(sig["data_signals_summary"], DATA_ONLY_SIGNALS))
    raw = np.vstack(vecs)
    mu, sd, _ = fit_zscore(raw, z_floor=0.01, z_clip=5.0)
    return mu, sd


def _encode_data_only(
    summary: dict[str, dict[str, float]], mu: np.ndarray, sd: np.ndarray
) -> np.ndarray:
    v = summary_to_vector(summary, DATA_ONLY_SIGNALS)[None, :]
    z = transform_zscore(v, mu, sd, z_clip=5.0)
    return l2_normalize_rows(z)[0]


def run_diagnostic(
    subsample_ratio: float = 0.04,
    tau: float = 0.75,
    tau_loss: float = 0.12,
    tau_loss_std: float = 0.15,
    tau_loss_max: float = 0.25,
) -> dict[str, Any]:
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    device = resolve_device("cpu")

    print("[1/4] Fitting 15-signal Z-score reference scaler across 11 partitioners...", flush=True)
    mu, sd = _fit_reference_scaler(subsample_ratio=0.04)

    print("[2/4] Loading CIFAR-10 global test tensors & warm-starting ResNet-18-GN...", flush=True)
    test_imgs_norm, test_lbls, _, _, _ = _build_global_test_tensors("cifar10")
    test_imgs_norm, test_lbls = test_imgs_norm[:500], test_lbls[:500]
    global_model = build_model("resnet18_gn", in_channels=3, num_classes=10, image_size=32).to(device)

    # Warm-start w_0 on a balanced CIFAR-10 subset so the diagnostic starts from a trained mid-run model
    warm_splits = build_client_train_splits(
        partition_name="balanced_iid", seed=999, num_partitions=1, subsample_ratio=0.04, dataset_name="cifar10"
    )
    wx, wy = warm_splits[0]
    fast_train_ce(
        global_model, _normalize_imgs(wx), torch.as_tensor(wy, dtype=torch.long),
        epochs=4, batch_size=64, lr=0.01, device=device,
    )
    w0_acc = float(fast_eval_accuracy(global_model, test_imgs_norm, test_lbls, device=device))
    print(f"      Warm-started ResNet-18-GN test acc = {w0_acc:.3f}", flush=True)

    # 4-phase diagnostic schedule (12 rounds = 4 phases x 3 rounds):
    # Phase 1 (R1-3): balanced_iid (approx-IID)
    # Phase 2 (R4-6): majority_skew (Non-IID A, seed=101)
    # Phase 3 (R7-9): majority_skew (Non-IID B, seed=505 -> different dominant classes, same data-only stats)
    # Phase 4 (R10-12): balanced_iid (return to approx-IID -> large d_t, falling loss)
    phases = [
        ("approx-IID", "balanced_iid", 11),
        ("Non-IID A", "majority_skew", 101),
        ("Non-IID B", "majority_skew", 505),
        ("approx-IID", "balanced_iid", 33),
    ]
    schedule = []
    for p_idx, (label, p_name, p_seed) in enumerate(phases):
        for offset in range(3):
            schedule.append(
                {
                    "round": p_idx * 3 + offset + 1,
                    "phase_idx": p_idx,
                    "phase_label": label,
                    "partition_name": p_name,
                    "seed": p_seed,
                }
            )

    split_cache: dict[tuple[str, int], list[tuple[torch.Tensor, np.ndarray]]] = {}
    for _, p_name, p_seed in phases:
        key = (p_name, p_seed)
        if key not in split_cache:
            split_cache[key] = build_client_train_splits(
                partition_name=p_name,
                seed=p_seed,
                num_partitions=10,
                subsample_ratio=subsample_ratio,
                dataset_name="cifar10",
            )

    risk_gate = RiskAwareDriftGate(
        tau=tau,
        tau_loss=tau_loss,
        tau_loss_std=tau_loss_std,
        tau_loss_max=tau_loss_max,
        enable_risk_gate=True,
        enable_approx_iid_fallback=True,
        enable_shock_damping=True,
        cooldown=1,
    )
    data_only_gate = RiskAwareDriftGate(
        tau=tau,
        enable_risk_gate=False,
        enable_approx_iid_fallback=False,
        enable_shock_damping=False,
        cooldown=1,
    )

    anchor_risk: np.ndarray | None = None
    anchor_data: np.ndarray | None = None
    records: list[dict[str, Any]] = []

    print("[3/4] Running 12-round CIFAR-10 diagnostic trajectory...", flush=True)
    for item in schedule:
        r = item["round"]
        splits_raw = split_cache[(item["partition_name"], item["seed"])]

        sig = extract_client_signals_from_splits(
            splits_raw,
            num_classes=10,
            device=device,
            model=global_model,
            loss_norm_mean=CIFAR_MEAN,
            loss_norm_std=CIFAR_STD,
        )
        summary = sig["data_signals_summary"]
        vec = _encode_data_only(summary, mu, sd)

        d_t_risk = 0.0 if anchor_risk is None else float(pairwise_distance(vec, anchor_risk[None, :], "cosine")[0])
        d_t_data = 0.0 if anchor_data is None else float(pairwise_distance(vec, anchor_data[None, :], "cosine")[0])

        dec_risk = risk_gate.evaluate(server_round=r, d_t=d_t_risk, cur_summary=summary)
        dec_data = data_only_gate.evaluate(server_round=r, d_t=d_t_data, cur_summary=summary)

        if dec_risk["action"] in ("call_llm", "fallback_fedavg") or anchor_risk is None:
            anchor_risk = vec.copy()
        if dec_data["action"] == "call_llm" or anchor_data is None:
            anchor_data = vec.copy()

        prev_sd = {k: v.detach().cpu().clone() for k, v in global_model.state_dict().items()}
        local_sds = []
        local_counts = []
        for imgs_k, lbls_k in splits_raw:
            if len(lbls_k) == 0:
                continue
            lm = build_model("resnet18_gn", in_channels=3, num_classes=10, image_size=32).to(device)
            lm.load_state_dict(copy.deepcopy(prev_sd))
            x_norm = _normalize_imgs(imgs_k)
            y_t = torch.as_tensor(lbls_k, dtype=torch.long)
            fast_train_ce(lm, x_norm, y_t, epochs=1, batch_size=64, lr=0.01, device=device)
            local_sds.append({k: v.detach().cpu().clone() for k, v in lm.state_dict().items()})
            local_counts.append(len(lbls_k))

        new_sd = _fedavg_sd(local_sds, local_counts)
        global_model.load_state_dict(new_sd, strict=True)
        g_acc = float(fast_eval_accuracy(global_model, test_imgs_norm, test_lbls, device=device))

        rec = {
            "round": r,
            "phase_idx": item["phase_idx"],
            "phase_label": item["phase_label"],
            "partition_name": item["partition_name"],
            "d_t_data_only": round(d_t_data, 4),
            "d_t_risk_aware": round(d_t_risk, 4),
            "pre_loss_mean": dec_risk["pre_loss_mean"],
            "pre_loss_std": dec_risk["pre_loss_std"],
            "pre_loss_max": dec_risk["pre_loss_max"],
            "delta_pre_loss": dec_risk["delta_pre_loss"],
            "delta_pre_loss_std": dec_risk["delta_pre_loss_std"],
            "delta_pre_loss_max": dec_risk["delta_pre_loss_max"],
            "S_entropy_mean": summary["S_entropy"]["mean"],
            "HD_uniform_mean": summary["HD_uniform"]["mean"],
            "data_only_action": dec_data["action"],
            "risk_aware_action": dec_risk["action"],
            "shock_triggers": dec_risk["shock_triggers"],
            "global_test_acc": round(g_acc, 4),
        }
        records.append(rec)
        print(
            f"  R{r:02d} [{rec['partition_name']:14s}] d_t={d_t_data:.3f} | "
            f"L_pre={rec['pre_loss_mean']:.3f} (dL={rec['delta_pre_loss']:+.3f}, "
            f"dStd={rec['delta_pre_loss_std']:+.3f}, dMax={rec['delta_pre_loss_max']:+.3f}) | "
            f"DataGate={rec['data_only_action']:8s} | RiskGate={rec['risk_aware_action']:15s} | Acc={g_acc:.3f}",
            flush=True,
        )

    out_dir = REPO_ROOT / "docs" / "paper" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "empirical_motivation_log.json"
    payload = {
        "config": {
            "dataset": "cifar10",
            "model": "resnet18_gn",
            "K": 10,
            "subsample_ratio": subsample_ratio,
            "tau": tau,
            "tau_loss": tau_loss,
            "tau_loss_std": tau_loss_std,
            "tau_loss_max": tau_loss_max,
        },
        "records": records,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    log_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("[4/4] Generating publication-quality figure...", flush=True)
    _plot_empirical_motivation(payload, out_dir)
    print(f"Done in {payload['elapsed_sec']}s. Saved to {out_dir}", flush=True)
    return payload


def _plot_empirical_motivation(payload: dict[str, Any], out_dir: pathlib.Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    records = payload["records"]
    cfg = payload["config"]
    rounds = [r["round"] for r in records]
    d_t = [r["d_t_data_only"] for r in records]
    d_loss = [r["delta_pre_loss"] for r in records]
    d_max = [r["delta_pre_loss_max"] for r in records]

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.titlesize": 10.5,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.4, 4.6), sharex=True, gridspec_kw={"hspace": 0.16})

    # Minimal academic shading: white for approx-IID, light neutral gray for Non-IID phases
    phase_spans = [
        (0.6, 3.5, None, "Phase 1: approx-IID"),
        (3.5, 6.5, "#f0f2f5", "Phase 2: Non-IID A"),
        (6.5, 9.5, "#e6e9ef", "Phase 3: Non-IID B"),
        (9.5, 12.4, None, "Phase 4: approx-IID"),
    ]
    for x0, x1, color, title in phase_spans:
        if color is not None:
            ax1.axvspan(x0, x1, color=color, alpha=0.85, zorder=0)
            ax2.axvspan(x0, x1, color=color, alpha=0.85, zorder=0)
        ax1.text(
            (x0 + x1) / 2,
            1.04,
            title,
            transform=ax1.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#222222",
        )
    for x_b in (3.5, 6.5, 9.5):
        ax1.axvline(x_b, color="#888888", linestyle=":", linewidth=0.9, zorder=1)
        ax2.axvline(x_b, color="#888888", linestyle=":", linewidth=0.9, zorder=1)

    # Panel A: Data-only drift distance d_t
    ax1.plot(rounds, d_t, marker="o", linewidth=1.8, markersize=5.0, color="#1f4e79", label=r"Data-only drift $d_t$")
    ax1.axhline(cfg["tau"], color="#555555", linestyle="--", linewidth=1.1, label=rf"Threshold $\tau = {cfg['tau']:.2f}$")

    for r in records:
        if r["round"] > 1 and r["data_only_action"] == "call_llm":
            ax1.scatter([r["round"]], [r["d_t_data_only"]], s=95, facecolors="none", edgecolors="#b83227", linewidths=1.7, zorder=5)

    r7_d = d_t[6]
    ax1.annotate(
        "Missed shock\n(False Negative)",
        xy=(8.0, r7_d + 0.04),
        xytext=(6.6, 0.44),
        arrowprops=dict(arrowstyle="->", color="#444444", lw=1.1),
        fontsize=8.5,
        color="#222222",
        ha="center",
    )
    r10_d = d_t[9]
    ax1.annotate(
        "False alarm\n(False Positive)",
        xy=(9.90, r10_d + 0.02),
        xytext=(7.8, 1.30),
        arrowprops=dict(arrowstyle="->", color="#444444", lw=1.1),
        fontsize=8.5,
        color="#222222",
        ha="center",
    )

    ax1.set_ylabel(r"Data Drift $d_t$")
    ax1.set_ylim(-0.08, 1.58)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc", framealpha=0.95)
    ax1.grid(axis="y", linestyle=":", color="#cccccc", alpha=0.7)

    # Panel B: Signal #16 pre_update_loss shift & Risk-Aware Gate actions
    ax2.plot(rounds, d_loss, marker="s", linewidth=1.8, markersize=4.8, color="#2c3e50", label=r"Pre-update loss shift $\Delta \bar{L}_t$")
    ax2.axhline(cfg["tau_loss"], color="#555555", linestyle="--", linewidth=1.1, label=rf"Shock threshold $\tau_L = {cfg['tau_loss']:.2f}$")
    ax2.axhline(0.0, color="#aaaaaa", linestyle="-", linewidth=0.7)

    called_labeled = False
    fallback_labeled = False
    for r in records:
        if r["round"] == 1:
            continue
        if r["risk_aware_action"] == "call_llm":
            ax2.scatter(
                [r["round"]],
                [r["delta_pre_loss"]],
                s=85,
                color="#b83227",
                zorder=6,
                label="Call LLM" if not called_labeled else "",
            )
            called_labeled = True
        elif r["risk_aware_action"] == "fallback_fedavg":
            ax2.scatter(
                [r["round"]],
                [r["delta_pre_loss"]],
                s=90,
                marker="D",
                color="#2e7d32",
                zorder=6,
                label="FedAvg (no LLM)" if not fallback_labeled else "",
            )
            fallback_labeled = True

    ax2.annotate(
        "Shock caught",
        xy=(8.10, d_loss[7] + 0.03),
        xytext=(9.4, 0.72),
        arrowprops=dict(arrowstyle="->", color="#444444", lw=1.1),
        fontsize=8.5,
        color="#222222",
        ha="center",
    )
    ax2.annotate(
        "FedAvg (no LLM)",
        xy=(9.90, d_loss[9] - 0.03),
        xytext=(7.8, -0.58),
        arrowprops=dict(arrowstyle="->", color="#444444", lw=1.1),
        fontsize=8.5,
        color="#222222",
        ha="center",
    )

    ax2.set_xlabel("Communication Round $t$")
    ax2.set_ylabel(r"Loss Shift $\Delta \bar{L}_t$")
    ax2.set_xticks(rounds)
    ax2.set_xlim(0.6, 12.4)
    ax2.set_ylim(-0.76, 0.94)
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=4,
        frameon=False,
    )
    ax2.grid(axis="y", linestyle=":", color="#cccccc", alpha=0.7)

    fig.subplots_adjust(left=0.10, right=0.98, top=0.92, bottom=0.18, hspace=0.18)
    fig.savefig(out_dir / "empirical_motivation.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(out_dir / "empirical_motivation.png", bbox_inches="tight", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        out_dir = REPO_ROOT / "docs" / "paper" / "figures"
        payload = json.loads((out_dir / "empirical_motivation_log.json").read_text(encoding="utf-8"))
        _plot_empirical_motivation(payload, out_dir)
        print("Re-plotted from empirical_motivation_log.json")
    else:
        run_diagnostic()
