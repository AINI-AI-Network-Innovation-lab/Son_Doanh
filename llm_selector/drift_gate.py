"""Server-side privacy-preserving Signal Drift Gate for Event-Triggered LLM Algorithm Selection.

Architecture:
  - Clients compute only the 15 local data signals (`~60 bytes/client`) before training (`t = 0`).
  - The Server aggregates them into the 60-dim standardized summary vector `s_t` (`mean/std/min/max`
    across the 15 signals), keeps ONLY the reference anchor `s_ref` (`480 bytes`) in server RAM,
    and computes the RMS z-score drift distance:

        d_t = sqrt( mean_j ( (z(s_t)[j] - z(s_ref)[j])^2 ) )

  - If `d_t <= threshold` (default `tau = 0.90`, calibrated on the 550-sample benchmark at
    92.2% TPR / 95.0% TNR / 93.6% Balanced Accuracy):
      -> 0 LLM API calls; Server keeps the active aggregation strategy and its internal state.
  - If `d_t > threshold` (or `server_round == 1`):
      -> Server triggers the LLM to select a new strategy `a*_t`, updates `s_ref <- s_t`,
         and (if `drift_reset_mode` is enabled) immediately loads `w_iid` / `w_best_anchor`
         BEFORE `configure_train()` (0-round lag!).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from llm_selector.client_signals import SIGNAL_NAMES

DEFAULT_DRIFT_THRESHOLD: float = 0.90
SUMMARY_STATS_ORDER: tuple[str, ...] = ("mean", "std", "min", "max")


@dataclass(frozen=True)
class DriftCheckResult:
    """Structured server-side drift decision for a single FL communication round."""

    server_round: int
    drift_score: float
    threshold: float
    triggered: bool
    reason: str  # "gate_disabled" | "initial_round" | "drift_exceeded" | "within_threshold" | "cooldown"
    anchor_round: int


def flatten_signal_summary(
    summary: dict[str, Any] | None,
    *,
    signal_matrix: Sequence[Sequence[float]] | np.ndarray | None = None,
    signal_names: Sequence[str] | None = None,
) -> np.ndarray:
    """Convert `data_signals_summary` (`15 × {mean,std,min,max}`) into a fixed 60-dim float64 vector."""
    ordered_names = list(signal_names) if signal_names else list(SIGNAL_NAMES)

    if isinstance(summary, dict) and summary:
        keys = sorted(summary.keys())
        vals: list[float] = []
        for k in keys:
            entry = summary[k]
            if isinstance(entry, dict):
                for stat_key in SUMMARY_STATS_ORDER:
                    if stat_key in entry:
                        vals.append(float(entry[stat_key]))
                # Include any extra keys deterministically if schema ever expands
                for extra_k in sorted(entry.keys()):
                    if extra_k not in SUMMARY_STATS_ORDER:
                        vals.append(float(entry[extra_k]))
            else:
                vals.append(float(entry))
        return np.asarray(vals, dtype=np.float64)

    if signal_matrix is not None:
        mat = np.asarray(signal_matrix, dtype=np.float64)
        if mat.ndim != 2:
            raise ValueError(f"Expected 2D signal_matrix [S, K], got shape {mat.shape}")
        # Match sorted signal name ordering so summary and matrix paths produce identical coordinates
        name_to_idx = {name: i for i, name in enumerate(ordered_names[: mat.shape[0]])}
        vals = []
        for name in sorted(name_to_idx.keys()):
            row = mat[name_to_idx[name]]
            vals.extend(
                [
                    float(np.mean(row)),
                    float(np.std(row)),
                    float(np.min(row)),
                    float(np.max(row)),
                ]
            )
        return np.asarray(vals, dtype=np.float64)

    raise ValueError("Either `summary` or `signal_matrix` must be provided to flatten_signal_summary().")


class SignalDriftDetector:
    """Server-side z-score RMS drift gate comparing live round signals `s_t` against anchor `s_ref`."""

    def __init__(
        self,
        *,
        threshold: float = DEFAULT_DRIFT_THRESHOLD,
        reference_examples: Sequence[dict[str, Any]] | None = None,
        cooldown_rounds: int = 0,
        eps: float = 1e-8,
    ) -> None:
        self.threshold = float(threshold)
        self.cooldown_rounds = max(0, int(cooldown_rounds))
        self.eps = float(eps)

        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None
        self._anchor_z: np.ndarray | None = None
        self._anchor_round: int = 0
        self.history: list[DriftCheckResult] = []

        if reference_examples:
            self.fit_reference_stats(reference_examples)

    @property
    def enabled(self) -> bool:
        return self.threshold > 0.0

    @property
    def anchor_round(self) -> int:
        return int(self._anchor_round)

    def fit_reference_stats(self, reference_examples: Sequence[dict[str, Any]]) -> None:
        """Fit per-feature `(mean, std)` once from the 550-sample reference dataset."""
        vecs: list[np.ndarray] = []
        for row in reference_examples:
            s_dict = row.get("data_signals_summary") or row.get("X_summary")
            s_mat = row.get("data_signals") or row.get("X_signals")
            s_names = row.get("signal_names")
            if s_dict is not None or s_mat is not None:
                vecs.append(flatten_signal_summary(s_dict, signal_matrix=s_mat, signal_names=s_names))
        if not vecs:
            return
        mat = np.vstack(vecs)
        self._mean = np.mean(mat, axis=0)
        self._std = np.std(mat, axis=0) + self.eps

    def _standardize(self, raw_vec: np.ndarray) -> np.ndarray:
        if self._mean is not None and self._std is not None and self._mean.shape == raw_vec.shape:
            return (raw_vec - self._mean) / self._std
        return raw_vec.astype(np.float64)

    def reset_anchor(self) -> None:
        self._anchor_z = None
        self._anchor_round = 0

    def compute_distance_to_anchor(
        self,
        summary: dict[str, Any] | None,
        *,
        signal_matrix: Sequence[Sequence[float]] | np.ndarray | None = None,
        signal_names: Sequence[str] | None = None,
    ) -> float:
        """Return RMS z-score drift distance `d_t` from current `s_t` to stored server anchor `s_ref`."""
        vec = flatten_signal_summary(summary, signal_matrix=signal_matrix, signal_names=signal_names)
        z = self._standardize(vec)
        if self._anchor_z is None or self._anchor_z.shape != z.shape:
            return 0.0
        diff = z - self._anchor_z
        return float(np.sqrt(np.mean(diff * diff)))

    def check_and_update(
        self,
        *,
        server_round: int,
        summary: dict[str, Any] | None,
        signal_matrix: Sequence[Sequence[float]] | np.ndarray | None = None,
        signal_names: Sequence[str] | None = None,
    ) -> DriftCheckResult:
        """Evaluate whether `s_t` drifted past `threshold` relative to `s_ref`, updating `s_ref` on trigger."""
        rnd = int(server_round)
        vec = flatten_signal_summary(summary, signal_matrix=signal_matrix, signal_names=signal_names)
        z = self._standardize(vec)

        if self._anchor_z is None or self._anchor_z.shape != z.shape:
            self._anchor_z = z.copy()
            self._anchor_round = rnd
            res = DriftCheckResult(
                server_round=rnd,
                drift_score=0.0,
                threshold=self.threshold,
                triggered=True,
                reason="initial_round",
                anchor_round=rnd,
            )
            self.history.append(res)
            return res

        diff = z - self._anchor_z
        drift_score = float(np.sqrt(np.mean(diff * diff)))

        if not self.enabled:
            self._anchor_z = z.copy()
            self._anchor_round = rnd
            res = DriftCheckResult(
                server_round=rnd,
                drift_score=round(drift_score, 6),
                threshold=self.threshold,
                triggered=True,
                reason="gate_disabled",
                anchor_round=rnd,
            )
            self.history.append(res)
            return res

        if self.cooldown_rounds > 0 and (rnd - self._anchor_round) < self.cooldown_rounds:
            res = DriftCheckResult(
                server_round=rnd,
                drift_score=round(drift_score, 6),
                threshold=self.threshold,
                triggered=False,
                reason="cooldown",
                anchor_round=self._anchor_round,
            )
            self.history.append(res)
            return res

        if drift_score > self.threshold:
            self._anchor_z = z.copy()
            self._anchor_round = rnd
            res = DriftCheckResult(
                server_round=rnd,
                drift_score=round(drift_score, 6),
                threshold=self.threshold,
                triggered=True,
                reason="drift_exceeded",
                anchor_round=rnd,
            )
        else:
            res = DriftCheckResult(
                server_round=rnd,
                drift_score=round(drift_score, 6),
                threshold=self.threshold,
                triggered=False,
                reason="within_threshold",
                anchor_round=self._anchor_round,
            )

        self.history.append(res)
        return res
