"""Publication-grade plotting utilities for Track 1 (Dual-Threshold + Loss Gate) & Track 2 FL Evaluations.

Generates:
  1. Per-trial Scenario 2 Drift-Gated FL trajectory plots (matching the 2-panel / 3-panel style:
     Stratified Mean Client Val Accuracy curves + Server-Side Signal Drift Gate bar chart +
     Track 1 Loss Gate & Per-Client Flip Verification panel).
  2. Multi-trial Scenario 2 aggregate trajectory + Pre-Switch Leaderboard summary figure.
  3. Scenario 1 Static Convergence comparison bar chart + Regret strip across all 10..20 combos.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _short_phase_label(partition_name: str, transform_name: str) -> str:
    p_map = {
        "balanced_iid": "IID",
        "inner_dirichlet": "InnerDir",
        "classwise_dirichlet": "ClassDir",
        "pathological_k2": "PathK2",
        "majority_skew": "MajSkew",
        "rare_class_isolated": "RareCls",
        "log_normal_quantity": "LogQty",
        "coupled_qty_label": "CplQtyLbl",
        "fds_embedding": "FDS",
        "dirichlet_sinkhorn": "Sinkhorn",
        "left_tail_overfit": "LeftTail",
    }
    t_map = {
        "identity": "Clean",
        "gaussian_noise_graded": "Gauss",
        "rotation_clusters": "Rot",
        "brightness_contrast_shift": "Bright",
        "heterogeneous_label_noise": "LblNoise",
    }
    return f"{p_map.get(partition_name, partition_name)}+{t_map.get(transform_name, transform_name)}"


def plot_scenario2_trial(
    trial_rec: dict[str, Any],
    config: dict[str, Any],
    out_path: pathlib.Path,
    *,
    top_n_baselines: int = 3,
    dpi: int = 200,
) -> pathlib.Path:
    """Plot Drift-Gated FL accuracy trajectory + Drift Gate bar chart (+ Loss Gate panel on Track 1)."""
    track = int(trial_rec.get("track", config.get("track", 2)))
    ds_name = str(trial_rec.get("dataset_name", config.get("dataset_name", "cifar10"))).upper()
    trial_id = int(trial_rec.get("trial_id", 1))
    trial_seed = int(trial_rec.get("trial_seed", 0))
    tau_llm = float(trial_rec.get("tau_llm", 0.0))
    flip_ratio_thresh = float(config.get("flip_client_ratio", 0.40))
    phases = trial_rec.get("phases", [])
    drift_events = trial_rec.get("drift_events", [])
    contenders = trial_rec.get("contenders", {})

    claude_key = next((k for k in contenders if k.startswith("Claude")), None)
    if claude_key is None:
        raise ValueError("Missing Claude contender record in trial_rec['contenders']")
    claude_rec = contenders[claude_key]
    cld_hist = claude_rec.get("history", [])
    rounds = [int(h["round"]) for h in cld_hist]
    total_rounds = len(rounds)
    if total_rounds == 0:
        raise ValueError("Empty history in Claude contender record")

    # Select top-N fixed baselines by mean_pre_switch_acc (+ FedAvg if helpful)
    fixed_items = [
        (name, rec) for name, rec in contenders.items() if name != claude_key and rec.get("history")
    ]
    fixed_items.sort(
        key=lambda kv: (
            -float(kv[1].get("mean_pre_switch_acc", 0.0)),
            -float(kv[1].get("final_client_mean_acc", 0.0)),
        )
    )
    selected_baselines = fixed_items[: max(1, int(top_n_baselines))]
    if "FedAvg" in contenders and all(n != "FedAvg" for n, _ in selected_baselines) and len(selected_baselines) < 4:
        selected_baselines.append(("FedAvg", contenders["FedAvg"]))

    show_loss_panel = track == 1
    if show_loss_panel:
        fig, axes = plt.subplots(
            3,
            1,
            figsize=(13.0, 9.2),
            dpi=dpi,
            sharex=True,
            gridspec_kw={"height_ratios": [2.7, 1.15, 1.05], "hspace": 0.24},
        )
        ax_acc, ax_drift, ax_loss = axes
    else:
        fig, axes = plt.subplots(
            2,
            1,
            figsize=(13.0, 7.6),
            dpi=dpi,
            sharex=True,
            gridspec_kw={"height_ratios": [2.7, 1.15], "hspace": 0.20},
        )
        ax_acc, ax_drift = axes
        ax_loss = None

    fig.patch.set_facecolor("white")

    # Subtle alternating phase background bands
    for idx_p, ps in enumerate(phases):
        s_r = int(ps["start_round"])
        e_r = int(ps["end_round"])
        if idx_p % 2 == 1:
            for ax in axes:
                ax.axvspan(s_r - 0.5, e_r + 0.5, color="#F1F5F9", alpha=0.65, zorder=0)

    # --- PANEL 1: Accuracy trajectories ---
    base_colors = ["#1F77B4", "#FF7F0E", "#6366F1", "#64748B"]
    for idx_b, (b_name, b_rec) in enumerate(selected_baselines):
        b_hist = b_rec["history"]
        b_x = [int(h["round"]) for h in b_hist]
        b_y = [float(h["client_mean_acc"]) * 100.0 for h in b_hist]
        b_ps = float(b_rec.get("mean_pre_switch_acc", np.mean(b_y) / 100.0)) * 100.0
        b_fin = float(b_rec.get("final_client_mean_acc", b_y[-1] / 100.0)) * 100.0
        ax_acc.plot(
            b_x,
            b_y,
            linestyle="--",
            marker="o",
            markersize=4.5,
            linewidth=1.8,
            color=base_colors[idx_b % len(base_colors)],
            alpha=0.88,
            label=f"{b_name} (PreSwitch {b_ps:.1f}%, Final {b_fin:.1f}%)",
            zorder=3,
        )

    cld_y = [float(h["client_mean_acc"]) * 100.0 for h in cld_hist]
    cld_ps = float(claude_rec.get("mean_pre_switch_acc", np.mean(cld_y) / 100.0)) * 100.0
    cld_fin = float(claude_rec.get("final_client_mean_acc", cld_y[-1] / 100.0)) * 100.0
    llm_calls = int(trial_rec.get("llm_calls", sum(1 for e in drift_events if e.get("llm_called"))))
    wiid_resets = int(trial_rec.get("wiid_reset_count", sum(1 for e in drift_events if e.get("broadcast_model") == "w_iid_reset")))
    extra_tag = f" | LLM={llm_calls}/{total_rounds}" + (f" | w_iid={wiid_resets}" if track == 1 else "")
    ax_acc.plot(
        rounds,
        cld_y,
        linestyle="-",
        marker="o",
        markersize=5.4,
        linewidth=2.6,
        color="#16A34A",
        label=f"ClaudeSelector (PreSwitch {cld_ps:.1f}%, Final {cld_fin:.1f}%{extra_tag})",
        zorder=5,
    )

    # Highlight Pre-Switch evaluation rounds with gold-rimmed diamonds on Claude curve
    ps_x = [int(h["round"]) for h in cld_hist if h.get("is_pre_switch_round")]
    ps_y = [float(h["client_mean_acc"]) * 100.0 for h in cld_hist if h.get("is_pre_switch_round")]
    if ps_x:
        ax_acc.scatter(
            ps_x,
            ps_y,
            s=72,
            marker="D",
            facecolors="#FEF08A",
            edgecolors="#15803D",
            linewidths=1.4,
            zorder=6,
            label="Pre-Switch Eval Round",
        )

    # Vertical lines for Drift Trigger (Switch Algo) & Loss Gate w_iid Reset
    drift_lbl_used = False
    wiid_lbl_used = False
    y_min_val = min(cld_y + [float(h["client_mean_acc"]) * 100.0 for _, r in selected_baselines for h in r["history"]])
    y_max_val = max(cld_y + [float(h["client_mean_acc"]) * 100.0 for _, r in selected_baselines for h in r["history"]])
    y_span = max(8.0, y_max_val - y_min_val)
    ax_acc.set_ylim(max(0.0, y_min_val - 0.14 * y_span), min(102.0, y_max_val + 0.22 * y_span))
    top_y = ax_acc.get_ylim()[1]

    for ev in drift_events:
        r_i = int(ev["round"])
        is_wiid = ev.get("broadcast_model") == "w_iid_reset"
        if ev.get("llm_called"):
            if is_wiid:
                ax_acc.axvline(
                    r_i,
                    color="#7C3AED",
                    linestyle="-.",
                    linewidth=1.7,
                    alpha=0.85,
                    label="Loss Gate -> w_iid Reset" if not wiid_lbl_used else None,
                    zorder=2,
                )
                wiid_lbl_used = True
            else:
                ax_acc.axvline(
                    r_i,
                    color="#C01933",
                    linestyle=":",
                    linewidth=1.55,
                    alpha=0.80,
                    label="Drift Trigger (Switch Algo)" if not drift_lbl_used else None,
                    zorder=2,
                )
                drift_lbl_used = True

            algo_lbl = str(ev.get("selected_algo_name", ""))
            tag_txt = f"R{r_i}: {algo_lbl}" + ("\n[w_iid]" if is_wiid else "")
            ax_acc.text(
                r_i + 0.15,
                top_y - 0.05 * (top_y - ax_acc.get_ylim()[0]),
                tag_txt,
                fontsize=7.3,
                fontweight="bold",
                color="#7C3AED" if is_wiid else "#991B1B",
                va="top",
                ha="left",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.80),
            )

    # Phase headers at bottom of top panel
    bot_y = ax_acc.get_ylim()[0]
    for ps in phases:
        mid_x = 0.5 * (int(ps["start_round"]) + int(ps["end_round"]))
        ax_acc.text(
            mid_x,
            bot_y + 0.03 * (top_y - bot_y),
            f"P{ps['phase']}: {_short_phase_label(ps['partition_name'], ps['transform_name'])}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color="#334155",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#CBD5E1", alpha=0.85),
        )

    mode_title = (
        f"Track 1 Dual-Threshold + Loss Gate FL | {ds_name} | Trial #{trial_id} (seed={trial_seed}) | "
        f"tau_llm={tau_llm:.2f} | reset=loss_gate(w_iid) | eval=stratified_client_val"
        if track == 1
        else f"Track 2 Drift-Gated FL | {ds_name} | Trial #{trial_id} (seed={trial_seed}) | "
        f"tau_llm={tau_llm:.2f} | reset=none | eval=stratified_client_val"
    )
    ax_acc.set_title(mode_title, fontsize=10.8, fontweight="bold", color="#0F172A", pad=54)
    ax_acc.set_ylabel("Stratified Mean Client Val Accuracy (%)", fontsize=9.8, fontweight="bold", color="#1E293B")
    ax_acc.grid(True, linestyle="-", alpha=0.25, color="#94A3B8")
    ax_acc.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        fontsize=8.0,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.96,
    )

    # --- PANEL 2: Server-Side Signal Drift Gate (Exact Match to Reference Style) ---
    d_vals = [float(ev.get("d_drift_lnca", 0.0)) for ev in drift_events]
    bar_colors = ["#EF4444" if ev.get("llm_called") else "#94A3B8" for ev in drift_events]
    ax_drift.bar(rounds, d_vals, width=0.62, color=bar_colors, edgecolor="none", alpha=0.92, zorder=3)
    ax_drift.axhline(
        tau_llm,
        color="#B91C1C",
        linestyle="--",
        linewidth=1.6,
        label=f"Threshold tau_llm = {tau_llm:.2f}",
        zorder=4,
    )
    max_d = max([tau_llm * 1.25] + [v * 1.18 for v in d_vals] + [1.0])
    ax_drift.set_ylim(0.0, max_d)
    ax_drift.set_title(
        "Server-Side Signal Drift Gate (Red = Triggered LLM Switch | Grey = Held, 0 API call)",
        fontsize=9.8,
        fontweight="bold",
        color="#1E293B",
        pad=5,
    )
    ax_drift.set_ylabel("Drift Score d_t", fontsize=9.5, fontweight="bold", color="#1E293B")
    ax_drift.grid(True, linestyle="-", alpha=0.25, color="#94A3B8")
    ax_drift.legend(loc="upper right", fontsize=8.4, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # --- PANEL 3 (Track 1 ONLY): Loss Gate + Per-Client Signal Flip ---
    if ax_loss is not None:
        lg_rounds = []
        lg_global = []
        lg_wiid = []
        lg_opened = []
        flip_pcts = [float(ev.get("flip_client_ratio", 0.0)) * 100.0 for ev in drift_events]

        for ev in drift_events:
            lg = ev.get("loss_global_pre", "")
            lw = ev.get("loss_wiid_pre", "")
            if lg != "" and lw != "" and lg is not None and lw is not None:
                lg_rounds.append(int(ev["round"]))
                lg_global.append(float(lg))
                lg_wiid.append(float(lw))
                lg_opened.append(bool(ev.get("loss_gate_opened", ev.get("broadcast_model") == "w_iid_reset")))

        if lg_rounds:
            x_arr = np.array(lg_rounds, dtype=float)
            ax_loss.bar(x_arr - 0.18, lg_global, width=0.34, color="#F97316", label="Loss(w_global) on train", zorder=3)
            ax_loss.bar(x_arr + 0.18, lg_wiid, width=0.34, color="#0284C7", label="Loss(w_iid) on train", zorder=3)
            max_l = max(lg_global + lg_wiid) * 1.42
            ax_loss.set_ylim(0.0, max(1.0, max_l))
            for rx, lg_v, lw_v, opened in zip(lg_rounds, lg_global, lg_wiid, lg_opened):
                top_b = max(lg_v, lw_v)
                badge = "w_iid!" if opened else "keep w_g"
                col = "#7C3AED" if opened else "#0F766E"
                ax_loss.text(
                    rx,
                    top_b + 0.04 * max_l,
                    badge,
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                    fontweight="bold",
                    color=col,
                )
        else:
            ax_loss.text(
                0.5,
                0.5,
                "No Loss Gate evaluations triggered in this trial (all rounds below flip/drift threshold)",
                ha="center",
                va="center",
                transform=ax_loss.transAxes,
                fontsize=8.8,
                color="#64748B",
            )
            ax_loss.set_ylim(0.0, 2.5)

        ax_flip = ax_loss.twinx()
        ax_flip.plot(
            rounds,
            flip_pcts,
            color="#64748B",
            linestyle=":",
            marker="^",
            markersize=4.0,
            linewidth=1.3,
            alpha=0.8,
            label="Flipped Clients (%)",
            zorder=2,
        )
        ax_flip.axhline(
            flip_ratio_thresh * 100.0,
            color="#9333EA",
            linestyle="--",
            linewidth=1.1,
            alpha=0.65,
            label=f"tau_flip = {flip_ratio_thresh*100:.0f}%",
        )
        ax_flip.set_ylim(0.0, 110.0)
        ax_flip.set_ylabel("Flipped Clients (%)", fontsize=8.8, color="#64748B", fontweight="bold")
        ax_flip.tick_params(axis="y", labelcolor="#64748B", labelsize=8.2)

        ax_loss.set_title(
            "Track 1 Threshold 2 & Loss Gate (1-Pass Train Forward: Open w_iid iff Loss(w_global) > Loss(w_iid))",
            fontsize=9.6,
            fontweight="bold",
            color="#1E293B",
            pad=5,
        )
        ax_loss.set_ylabel("Pre-Update CE Loss", fontsize=9.2, fontweight="bold", color="#1E293B")
        ax_loss.grid(True, linestyle="-", alpha=0.22, color="#94A3B8")
        h1, l1 = ax_loss.get_legend_handles_labels()
        h2, l2 = ax_flip.get_legend_handles_labels()
        ax_loss.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, fontsize=7.6, frameon=True, facecolor="white", framealpha=0.94)
        ax_loss.set_xlabel("Communication Round", fontsize=10.0, fontweight="bold", color="#1E293B")
    else:
        ax_drift.set_xlabel("Communication Round", fontsize=10.0, fontweight="bold", color="#1E293B")

    ax_acc.set_xlim(0.3, total_rounds + 0.7)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if show_loss_panel:
        fig.subplots_adjust(left=0.075, right=0.92, top=0.845, bottom=0.065, hspace=0.30)
    else:
        fig.subplots_adjust(left=0.075, right=0.97, top=0.825, bottom=0.08, hspace=0.26)
    plt.savefig(out_path, dpi=dpi, facecolor="white")
    plt.close(fig)
    return out_path


def plot_scenario2_aggregate(payload: dict[str, Any], out_path: pathlib.Path, *, dpi: int = 200) -> pathlib.Path | None:
    """Plot average trajectory across all trials alongside the Mean Pre-Switch Leaderboard."""
    trials = payload.get("trials", [])
    leaderboard = payload.get("summary", {}).get("leaderboard", [])
    if not trials or not leaderboard:
        return None
    cfg = payload.get("config", {})
    track = int(cfg.get("track", 2))
    ds_name = str(cfg.get("dataset_name", "cifar10")).upper()

    claude_key = next((r["algorithm"] for r in leaderboard if r["algorithm"].startswith("Claude")), None)
    top_fixed = [r["algorithm"] for r in leaderboard if r["algorithm"] != claude_key][:3]
    if "FedAvg" in [r["algorithm"] for r in leaderboard] and "FedAvg" not in top_fixed:
        top_fixed.append("FedAvg")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=dpi, gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor("white")

    # Left: Mean trajectory across all trials
    def _mean_curve(algo_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        mats = []
        for tr in trials:
            c = tr.get("contenders", {}).get(algo_name)
            if c and c.get("history"):
                mats.append([float(h["client_mean_acc"]) * 100.0 for h in c["history"]])
        arr = np.asarray(mats, dtype=np.float64)
        xs = np.arange(1, arr.shape[1] + 1)
        return xs, arr.mean(axis=0), arr.std(axis=0)

    b_cols = ["#1F77B4", "#FF7F0E", "#6366F1", "#64748B"]
    for i, name in enumerate(top_fixed):
        xs, mu, _ = _mean_curve(name)
        ax1.plot(xs, mu, linestyle="--", marker="o", markersize=4.0, lw=1.8, color=b_cols[i % len(b_cols)], label=name)

    if claude_key:
        xs, mu, sd = _mean_curve(claude_key)
        ax1.plot(xs, mu, linestyle="-", marker="o", markersize=4.8, lw=2.6, color="#16A34A", label=claude_key, zorder=5)
        ax1.fill_between(xs, mu - sd, mu + sd, color="#16A34A", alpha=0.12, zorder=2)

    r_per_phase = int(cfg.get("rounds_per_phase", 8))
    n_phases = int(cfg.get("phases_per_trial", 3))
    for p in range(1, n_phases + 1):
        ax1.axvline(p * r_per_phase, color="#C01933", linestyle=":", lw=1.2, alpha=0.65)

    ax1.set_title(
        f"Track {track} | Mean Trajectory Across {len(trials)} Trials ({ds_name})",
        fontsize=10.5,
        fontweight="bold",
        color="#003366",
    )
    ax1.set_xlabel("Communication Round (Dotted = Pre-Switch Eval)", fontsize=9.4, fontweight="bold")
    ax1.set_ylabel("Stratified Mean Client Val Accuracy (%)", fontsize=9.4, fontweight="bold")
    ax1.grid(True, alpha=0.28)
    ax1.legend(loc="best", fontsize=8.4, frameon=True, facecolor="white")

    # Right: Leaderboard horizontal bar chart
    lb_sorted = list(reversed(leaderboard))
    names = [r["algorithm"] for r in lb_sorted]
    vals = [float(r["avg_mean_pre_switch_acc_pct"]) for r in lb_sorted]
    cols = ["#16A34A" if n == claude_key else ("#94A3B8" if n in ("FedAvg", "MOON") else "#003366") for n in names]
    y = np.arange(len(names))
    bars = ax2.barh(y, vals, color=cols, height=0.68, alpha=0.92)
    ax2.set_yticks(y)
    ax2.set_yticklabels(names, fontsize=8.4, fontweight="bold")
    ax2.set_xlim(0, max(vals) * 1.18 + 2.0)
    ax2.set_xlabel("Avg Pre-Switch Stratified Client Mean Acc (%)", fontsize=9.2, fontweight="bold")
    ax2.set_title("Scenario 2 Leaderboard (All Contenders)", fontsize=10.5, fontweight="bold", color="#003366")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for bar, v in zip(bars, vals):
        ax2.text(v + 0.6, bar.get_y() + bar.get_height() / 2, f"{v:.2f}%", va="center", fontsize=8.0, fontweight="bold")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi, facecolor="white")
    plt.close(fig)
    return out_path


def plot_scenario1_summary(payload: dict[str, Any], out_path: pathlib.Path, *, dpi: int = 200) -> pathlib.Path | None:
    """Plot Scenario 1 comparison across all 10..20 combos + Regret strip."""
    combos = payload.get("combos", [])
    if not combos:
        return None
    cfg = payload.get("config", {})
    summ = payload.get("summary", {})
    track = int(cfg.get("track", 2))
    ds_name = str(cfg.get("dataset_name", "cifar10")).upper()

    x = np.arange(len(combos))
    labels = [f"C{i+1}\n{_short_phase_label(c['partition_name'], c['transform_name'])}" for i, c in enumerate(combos)]
    ora = [float(c["oracle_best_acc"]) * 100.0 for c in combos]
    cld = [float(c["claude_best_acc"]) * 100.0 for c in combos]
    favg = [float(c["fedavg_best_acc"]) * 100.0 if c.get("fedavg_best_acc") is not None else 0.0 for c in combos]
    moon = [float(c["moon_best_acc"]) * 100.0 if c.get("moon_best_acc") is not None else 0.0 for c in combos]
    reg = [float(c["regret"]) * 100.0 for c in combos]

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(max(11.5, 0.92 * len(combos) + 2.5), 7.6),
        dpi=dpi,
        sharex=True,
        gridspec_kw={"height_ratios": [2.4, 1.0], "hspace": 0.18},
    )
    fig.patch.set_facecolor("white")

    w = 0.20
    ax1.bar(x - 1.5 * w, ora, width=w, color="#F59E0B", label=f"Oracle (Mean {summ.get('oracle_mean_best_acc_pct', 0):.2f}%)")
    ax1.bar(x - 0.5 * w, cld, width=w, color="#16A34A", label=f"Claude L-NCA+L1 (Mean {summ.get('claude_mean_best_acc_pct', 0):.2f}%)")
    if any(v > 0 for v in favg):
        ax1.bar(x + 0.5 * w, favg, width=w, color="#94A3B8", label="FedAvg")
    if any(v > 0 for v in moon):
        ax1.bar(x + 1.5 * w, moon, width=w, color="#C01933", label="MOON")
    ax1.set_ylabel("Stratified Client Mean Acc (%)", fontsize=9.6, fontweight="bold")
    ax1.set_title(
        f"Track {track} | Scenario 1 Static Convergence ({ds_name}, N={len(combos)} Combos, "
        f"Top-3={summ.get('top3_rate_pct', 0):.1f}%, Mean Regret={summ.get('mean_regret_pct', 0):.2f}%)",
        fontsize=10.6,
        fontweight="bold",
        color="#003366",
    )
    ax1.grid(axis="y", alpha=0.28)
    ax1.legend(loc="upper right", ncol=2, fontsize=8.4, frameon=True, facecolor="white")

    reg_cols = ["#16A34A" if r <= 1.0 else ("#F59E0B" if r <= 3.0 else "#EF4444") for r in reg]
    ax2.bar(x, reg, width=0.52, color=reg_cols, alpha=0.9)
    ax2.axhline(float(np.mean(reg)), color="#B91C1C", linestyle="--", lw=1.4, label=f"Mean Regret = {np.mean(reg):.2f}%")
    ax2.set_ylabel("Regret vs Oracle (%)", fontsize=9.4, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.6, fontweight="bold", rotation=18, ha="right")
    ax2.grid(axis="y", alpha=0.28)
    ax2.legend(loc="upper right", fontsize=8.4)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi, facecolor="white")
    plt.close(fig)
    return out_path


def generate_all_scenario2_plots(payload: dict[str, Any], out_dir: pathlib.Path, tag: str) -> list[pathlib.Path]:
    """Generate and save all per-trial + aggregate plots for Scenario 2."""
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: list[pathlib.Path] = []
    cfg = payload.get("config", {})
    for tr in payload.get("trials", []):
        tid = int(tr.get("trial_id", len(saved) + 1))
        p = plot_scenario2_trial(tr, cfg, plots_dir / f"{tag}_trial{tid}_drift_gate.png")
        saved.append(p)
    agg = plot_scenario2_aggregate(payload, plots_dir / f"{tag}_all_trials_summary.png")
    if agg is not None:
        saved.append(agg)
    return saved
