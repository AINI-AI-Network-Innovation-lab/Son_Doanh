"""Asymmetric Risk-Aware Drift Gate combining data drift `d_t` (tau) and model loss shock (mean, std, max)."""

from __future__ import annotations

from typing import Any


class RiskAwareDriftGate:
    """Asymmetric risk-aware gate for dynamic FL aggregator switching.

    Primary & auxiliary loss-shock triggers on Signal #16 (`pre_update_loss`):
      - Primary: `delta_pre_loss_mean > tau_loss` (network-wide shock).
      - Auxiliary std: `delta_pre_loss_std > tau_loss_std` (cross-client dispersion shock).
      - Auxiliary max: `delta_pre_loss_max > tau_loss_max` (severe localized shock on a subset of clients).

    Decisions:
      - `"call_llm"`: genuine shock (`loss_shock` OR `d_t > tau` with rising loss).
      - `"fallback_fedavg"`: moved to an easy `approx-IID` regime (`delta_pre_loss <= 0`) -> 0 API calls.
      - `"hold"`: stable regime -> keep the previous aggregator (0 API calls).
    """

    def __init__(
        self,
        tau: float = 0.75,
        tau_loss: float = 0.12,
        tau_loss_std: float = 0.15,
        tau_loss_max: float = 0.25,
        enable_risk_gate: bool = True,
        enable_approx_iid_fallback: bool = True,
        enable_shock_damping: bool = True,
        iid_entropy_min: float = 0.85,
        iid_hd_max: float = 0.20,
        cooldown: int = 1,
    ) -> None:
        self.tau = float(tau)
        self.tau_loss = float(tau_loss)
        self.tau_loss_std = float(tau_loss_std)
        self.tau_loss_max = float(tau_loss_max)
        self.enable_risk_gate = bool(enable_risk_gate)
        self.enable_approx_iid_fallback = bool(enable_approx_iid_fallback)
        self.enable_shock_damping = bool(enable_shock_damping)
        self.iid_entropy_min = float(iid_entropy_min)
        self.iid_hd_max = float(iid_hd_max)
        self.cooldown = int(cooldown)

        self.prev_pre_loss_mean: float | None = None
        self.prev_pre_loss_std: float | None = None
        self.prev_pre_loss_max: float | None = None
        self.rounds_since_switch: int = 0

    def is_approx_iid(self, summary: dict[str, dict[str, float]]) -> bool:
        """Check whether current round signals indicate an easy approx-IID regime."""
        s_ent = float(summary.get("S_entropy", {}).get("mean", 0.0))
        hd = float(summary.get("HD_uniform", {}).get("mean", 1.0))
        return s_ent >= self.iid_entropy_min and hd <= self.iid_hd_max

    def evaluate(
        self,
        server_round: int,
        d_t: float,
        cur_summary: dict[str, dict[str, float]],
    ) -> dict[str, Any]:
        """Evaluate gating decision for `server_round`."""
        loss_stats = cur_summary.get("pre_update_loss", {})
        cur_mean = float(loss_stats.get("mean", 1.0))
        cur_std = float(loss_stats.get("std", 0.0))
        cur_max = float(loss_stats.get("max", cur_mean))

        delta_mean = 0.0 if self.prev_pre_loss_mean is None else (cur_mean - self.prev_pre_loss_mean)
        delta_std = 0.0 if self.prev_pre_loss_std is None else (cur_std - self.prev_pre_loss_std)
        delta_max = 0.0 if self.prev_pre_loss_max is None else (cur_max - self.prev_pre_loss_max)

        self.prev_pre_loss_mean = cur_mean
        self.prev_pre_loss_std = cur_std
        self.prev_pre_loss_max = cur_max

        approx_iid = self.is_approx_iid(cur_summary)
        data_drift = float(d_t) > self.tau

        shock_triggers: list[str] = []
        if delta_mean > self.tau_loss:
            shock_triggers.append("mean")
        if delta_std > self.tau_loss_std and delta_max > self.tau_loss_max:
            shock_triggers.append("std_and_max")
        loss_shock = bool(shock_triggers)

        if server_round == 1:
            action = "call_llm"
        elif self.rounds_since_switch < self.cooldown:
            action = "hold"
        elif not self.enable_risk_gate:
            action = "call_llm" if data_drift else "hold"
        else:
            if loss_shock:
                action = "call_llm"
            elif data_drift and approx_iid and self.enable_approx_iid_fallback:
                action = "fallback_fedavg"
            elif data_drift and delta_mean > 0.0:
                action = "call_llm"
            else:
                action = "hold"

        if action in ("call_llm", "fallback_fedavg"):
            self.rounds_since_switch = 0
        else:
            self.rounds_since_switch += 1

        return {
            "server_round": int(server_round),
            "action": action,
            "llm_called": action == "call_llm",
            "trigger_shock_damping": bool(self.enable_shock_damping and loss_shock),
            "shock_triggers": shock_triggers,
            "d_t": round(float(d_t), 4),
            "pre_loss_mean": round(cur_mean, 4),
            "pre_loss_std": round(cur_std, 4),
            "pre_loss_max": round(cur_max, 4),
            "delta_pre_loss": round(delta_mean, 4),
            "delta_pre_loss_std": round(delta_std, 4),
            "delta_pre_loss_max": round(delta_max, 4),
            "is_approx_iid": approx_iid,
        }
