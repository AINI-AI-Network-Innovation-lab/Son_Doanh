"""Formal specifications and constants for the 16 privacy-preserving pre-aggregation client signals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

PUBLIC_RFF_SEED: int = 20260418
DEFAULT_CLIENT_SKETCH_SEED: int = 20260818
PUBLIC_RFF_HALF_DIM: int = 16  # m = 16 -> 2m = 32-D unit-norm RFF sketch (64 bytes in fp16)
PUBLIC_RFF_SIGMA: float = 0.60
PRIVACY_MIN_CLASS_COUNT: int = 5
LOG_IR_CAP: float = 6.0
LOG_N_EFF_REF: float = 5000.0

# Fixed public feature standardization constants for the 20-D spatial-color-gradient image descriptor:
# [TL_rgb(3), TR_rgb(3), BL_rgb(3), BR_rgb(3), CTR_rgb(3), STD_rgb(3), RMS_dx(1), RMS_dy(1)]
PUBLIC_20D_OFFSET_TUPLE: tuple[float, ...] = (
    0.50, 0.50, 0.50,
    0.50, 0.50, 0.50,
    0.50, 0.50, 0.50,
    0.50, 0.50, 0.50,
    0.50, 0.50, 0.50,
    0.22, 0.22, 0.22,
    0.08, 0.08,
)
PUBLIC_20D_SCALE_TUPLE: tuple[float, ...] = (
    4.0, 4.0, 4.0,
    4.0, 4.0, 4.0,
    4.0, 4.0, 4.0,
    4.0, 4.0, 4.0,
    4.0, 4.0, 4.0,
    6.0, 6.0, 6.0,
    8.0, 8.0,
)


@dataclass(frozen=True)
class ClientSignalSpec:
    """Formal specification and DP sensitivity bound for one privacy-safe client signal."""

    index: int
    code: str
    name: str
    branch: str
    needs_labels: bool
    value_range: str
    dp_norm: str
    dp_sensitivity: str
    formula: str
    privacy_note: str
    diagnostic_role: str


CLIENT_SIGNAL_SPECS: tuple[ClientSignalSpec, ...] = (
    # --- Branch 1A: Quantity & Duplication (Unlabeled) ---
    ClientSignalSpec(
        index=0,
        code="1A-1",
        name="log_n_eff",
        branch="1A",
        needs_labels=False,
        value_range="[0, ~1.27]",
        dp_norm="L1",
        dp_sensitivity="Delta_1(n_eff) <= 2; Delta_1(log_n_eff) <= 2 / ((n_eff_k + 1) * ln(5001))",
        formula="ln(1 + n_eff_k) / ln(1 + 5000), n_eff_k = |unique(MeanHash_8x8(X_k))|",
        privacy_note="Unlabeled scalar effective sample size with bounded single-sample sensitivity Delta_1(n_eff) <= 2.",
        diagnostic_role="Measures deduplicated sample scale; distinguishes tiny left-tail clients and quantity skew.",
    ),
    ClientSignalSpec(
        index=1,
        code="1A-2",
        name="r_dup",
        branch="1A",
        needs_labels=False,
        value_range="[0, 1]",
        dp_norm="L1",
        dp_sensitivity="Delta_1 <= 2 / n_k",
        formula="1 - |unique(MeanHash_8x8(X_k))| / n_k",
        privacy_note="Local 64-bit perceptual hash collision ratio; reveals no raw pixels or class labels.",
        diagnostic_role="Detects duplicated frames or oversampled instances that distort sample-size weights.",
    ),
    # --- Branch 1B: Class-Permutation-Invariant Label Shape & Anonymized Peer Sketch ---
    ClientSignalSpec(
        index=2,
        code="1B-1",
        name="S_entropy",
        branch="1B",
        needs_labels=True,
        value_range="[0, 1]",
        dp_norm="L1",
        dp_sensitivity="Delta_1 <= 2 * ln(n_k) / (n_k * ln(C))",
        formula="-(1 / ln C) * sum_{c: q_{k,c} > 0} q_{k,c} * ln(q_{k,c})",
        privacy_note="Strictly invariant to class-index permutations; hides all specific class identities.",
        diagnostic_role="Measures local label diversity (0 for single-class extreme skew, 1 for uniform balance).",
    ),
    ClientSignalSpec(
        index=3,
        code="1B-2",
        name="HD_uniform",
        branch="1B",
        needs_labels=True,
        value_range="[0, 1]",
        dp_norm="L1",
        dp_sensitivity="Delta_1 <= sqrt(2 / n_k)",
        formula="(1 / sqrt(2)) * ||sqrt(q_k) - sqrt(u)||_2, u = (1/C) * 1_C",
        privacy_note="Class-symmetric scalar Hellinger distance bounded in [0, 1] even with missing classes.",
        diagnostic_role="Quantifies local label distribution deviation P_k(Y) from the uniform baseline 1/C.",
    ),
    ClientSignalSpec(
        index=4,
        code="1B-3",
        name="m_missing_tau5",
        branch="1B",
        needs_labels=True,
        value_range="[0, 1]",
        dp_norm="L1",
        dp_sensitivity="Delta_1 <= 1 / C (non-zero only at boundary n_{k,c} in {4, 5})",
        formula="(1 / C) * sum_{c=1}^C I[n_{k,c} < 5]",
        privacy_note="Threshold tau = 5 protects rare singleton classes (n_{k,c} in 1..4) against presence inference.",
        diagnostic_role="Identifies hard missing-class regimes such as pathological shards and isolated rare classes.",
    ),
    ClientSignalSpec(
        index=5,
        code="1B-4",
        name="log_IR_capped",
        branch="1B",
        needs_labels=True,
        value_range="[0, 1]",
        dp_norm="L1",
        dp_sensitivity="Delta_1 <= ln(6 / 5) / 6.0 approx 0.0304",
        formula="min(ln(max_{c: n>=5} n_{k,c} / min_{c: n>=5} n_{k,c}), 6.0) / 6.0",
        privacy_note="Restricted to classes with n_{k,c} >= 5 and capped at 6.0 to prevent rare-class sensitivity blowup.",
        diagnostic_role="Separates balanced pathological shards (low log_IR) from long-tailed Dirichlet skew (high log_IR).",
    ),
    ClientSignalSpec(
        index=6,
        code="1B-5",
        name="label_peer_align",
        branch="1B",
        needs_labels=True,
        value_range="[-1, 1]",
        dp_norm="L2 (on sketch q_tilde_k)",
        dp_sensitivity="Delta_2(q_tilde_k) = sqrt(2) / n_k",
        formula="mean_{j != k} cos(Q(q_k - u), Q(q_j - u)), Q in O(C) client-shared Haar orthogonal matrix",
        privacy_note="Client-shared Haar rotation Q yields zero mutual information about class names to the server.",
        diagnostic_role="Detects shared majority-class collapse (> 0) versus isolated complementary client silos (< 0).",
    ),
    # --- Branch 1C: Unlabeled Feature & Domain Geometry P_k(X) ---
    ClientSignalSpec(
        index=7,
        code="1C-1",
        name="mu_luminance",
        branch="1C",
        needs_labels=False,
        value_range="[0, 1]",
        dp_norm="L1",
        dp_sensitivity="Delta_1 <= 1 / n_k",
        formula="E[X_k]",
        privacy_note="Unlabeled global pixel luminance mean with minimal single-sample sensitivity 1 / n_k.",
        diagnostic_role="Detects sensor brightness shifts across clients.",
    ),
    ClientSignalSpec(
        index=8,
        code="1C-2",
        name="sigma_contrast",
        branch="1C",
        needs_labels=False,
        value_range="[0, 0.5]",
        dp_norm="L1",
        dp_sensitivity="Delta_1(Var) <= 1 / n_k",
        formula="Std[X_k]",
        privacy_note="Unlabeled global pixel standard deviation bounded in [0, 0.5].",
        diagnostic_role="Measures contrast variation and photometric dynamic range shift.",
    ),
    ClientSignalSpec(
        index=9,
        code="1C-3",
        name="r_clip_sat",
        branch="1C",
        needs_labels=False,
        value_range="[0, 1]",
        dp_norm="L1",
        dp_sensitivity="Delta_1 <= 1 / n_k",
        formula="E[I[X_k <= 0.01 or X_k >= 0.99]]",
        privacy_note="Mean fraction of saturated boundary pixels across the local dataset.",
        diagnostic_role="Directly captures brightness/contrast clamping and out-of-range noise saturation.",
    ),
    ClientSignalSpec(
        index=10,
        code="1C-4",
        name="r_hf_noise",
        branch="1C",
        needs_labels=False,
        value_range="[0, 2]",
        dp_norm="L1",
        dp_sensitivity="Delta_1 <= 2 / n_k (capped in [0, 2])",
        formula="min(0.5 * (E[dx^2] + E[dy^2]) / (Var(X_k) + 1e-8), 2.0)",
        privacy_note="Unlabeled first-order spatial difference energy ratio strictly bounded in [0, 2].",
        diagnostic_role="Quantifies high-frequency Gaussian or sensor noise intensity.",
    ),
    ClientSignalSpec(
        index=11,
        code="1C-5",
        name="edge_anisotropy",
        branch="1C",
        needs_labels=False,
        value_range="[-1, 1]",
        dp_norm="L1",
        dp_sensitivity="Delta_1 <= 2 / n_k",
        formula="(E[dx^2] - E[dy^2]) / (E[dx^2] + E[dy^2] + 1e-8)",
        privacy_note="Unlabeled horizontal-vs-vertical edge energy anisotropy bounded in [-1, 1].",
        diagnostic_role="Flips sign under 90/270-degree geometric rotations relative to 0/180-degree orientations.",
    ),
    ClientSignalSpec(
        index=12,
        code="1C-6",
        name="vendi_diversity",
        branch="1C",
        needs_labels=False,
        value_range="[0, 1]",
        dp_norm="Frobenius (on matrix C_k)",
        dp_sensitivity="Delta_F(C_k) <= 2 / n_k",
        formula="ln(VS_k) / ln(20), VS_k = exp(-sum_{j=1}^{20} lambda_j * ln(lambda_j))",
        privacy_note="Eigenvalue entropy of the normalized 20x20 cosine covariance matrix; reveals no individual samples.",
        diagnostic_role="Drops sharply on narrow feature-clustered silos even when local sample counts are large.",
    ),
    ClientSignalSpec(
        index=13,
        code="1C-7",
        name="feat_mmd_peer",
        branch="1C",
        needs_labels=False,
        value_range="[0, 2]",
        dp_norm="L2 (on RFF sketch psi_k)",
        dp_sensitivity="Delta_2(psi_k) = 2 / n_k (exact per Balog et al., ICML 2018)",
        formula="mean_{j != k} ||psi_k - psi_j||_2, psi_k in R^{32} from 2x2-quadrant 20-D DP-RFF",
        privacy_note="Unit-norm RFF kernel mean embedding compresses P_k(X) into 32 floats with exact L2 sensitivity.",
        diagnostic_role="Measures inter-client domain MMD distance across rotations and multi-domain feature shifts.",
    ),
    # --- Branch 1D: Label-Feature Consistency P_k(X, Y) at t = 0 ---
    ClientSignalSpec(
        index=14,
        code="1D-1",
        name="r_knn_disagree",
        branch="1D",
        needs_labels=True,
        value_range="[0, 1]",
        dp_norm="L1",
        dp_sensitivity="Delta_1 <= 2 * (r_max + 1) / n_k",
        formula="(1 / n_s) * sum_{i=1}^{n_s} (1 / k) * sum_{j in N_k(phi(x_i))} I[y_j != y_i] (k = 5)",
        privacy_note="Checks only local label inequality y_j != y_i; 100% invariant to class-name permutations.",
        diagnostic_role="Exposes local label-flipping noise at t=0, breaking the false high-entropy trap.",
    ),
    # --- Branch 1E: Pre-SGD Model-Aware Shock Signal on Broadcast w_{t-1} ---
    ClientSignalSpec(
        index=15,
        code="1E-1",
        name="pre_update_loss",
        branch="1E",
        needs_labels=True,
        value_range="[0, 2]",
        dp_norm="L1",
        dp_sensitivity="Delta_1 <= 2 / n_k (normalized by ln(C) and capped at 2.0)",
        formula="min(E[CE(w_{t-1}(x_i), y_i)] / ln(C), 2.0) (single no_grad forward pass before SGD)",
        privacy_note="Scalar mean cross-entropy loss on broadcast model w_{t-1}; reveals no raw images or labels.",
        diagnostic_role="Directly measures model shock on round-t data; closes Non-IID A -> Non-IID B blind spots.",
    ),
)

SIGNAL_NAMES: list[str] = [spec.name for spec in CLIENT_SIGNAL_SPECS]
SIGNAL_SPEC_BY_NAME: dict[str, ClientSignalSpec] = {spec.name: spec for spec in CLIENT_SIGNAL_SPECS}


def get_signal_catalog_dicts() -> list[dict[str, Any]]:
    """Return `CLIENT_SIGNAL_SPECS` as JSON-serializable dictionaries."""
    return [
        {
            "index": s.index,
            "code": s.code,
            "name": s.name,
            "branch": s.branch,
            "needs_labels": s.needs_labels,
            "value_range": s.value_range,
            "dp_norm": s.dp_norm,
            "dp_sensitivity": s.dp_sensitivity,
            "formula": s.formula,
            "privacy_note": s.privacy_note,
            "diagnostic_role": s.diagnostic_role,
        }
        for s in CLIENT_SIGNAL_SPECS
    ]
