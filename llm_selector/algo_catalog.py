"""Indexed catalog of the 12 candidate FL aggregation algorithms (T1 through T6) in English.

Groups:
  - T1 (Data & Label Distribution): FedDisco, FedImp, FedLA
  - T2 (Loss-Based): FedGBE, FedA2W
  - T3 (Pre-Update Gradient): FedAAW
  - T4 (Update Gradient Alignment): FedAWARE, FedAWA, FedMGDA+
  - T5 (Parameter Cloud): RegSimAgg, FedCW
  - T6 (Last-Layer Geometry): ShapFed-WA
"""

from __future__ import annotations

import importlib.util
import inspect
import pathlib
import tomllib
from dataclasses import dataclass
from typing import Any

from common.partition_methods import PARTITIONERS
from common.transform_methods import TRANSFORM

PARTITION_LIST = list(PARTITIONERS.items())
TRANSFORM_LIST = list(TRANSFORM.items())

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

DEFAULT_10_SEEDS: list[int] = [42, 101, 202, 303, 404, 505, 606, 707, 808, 909]


@dataclass(frozen=True)
class AlgoEntry:
    """Indexed specification of one candidate FL aggregation algorithm."""

    algo_id: int
    name: str
    group: str
    rel_dir: str
    strategy_class: str
    strategy_kwargs_from_cfg: dict[str, str]
    fixed_strategy_kwargs: dict[str, Any]
    signal_key: str
    paper_ref: str
    signal_desc: str
    mechanism_desc: str

    @property
    def signal_desc_vi(self) -> str:
        """Backward-compatible alias for `signal_desc`."""
        return self.signal_desc

    @property
    def mechanism_desc_vi(self) -> str:
        """Backward-compatible alias for `mechanism_desc`."""
        return self.mechanism_desc


ALGO_CATALOG: list[AlgoEntry] = [
    AlgoEntry(
        algo_id=1,
        name="FedDisco",
        group="T1_Data_Label_Distribution",
        rel_dir="algo/T1_Data_Label_Distribution/FedDisco",
        strategy_class="FedDisco",
        strategy_kwargs_from_cfg={
            "temperature": "temperature",
            "disco_a": "disco-a",
            "disco_b": "disco-b",
        },
        fixed_strategy_kwargs={"moon_mu": 0.0},
        signal_key="discrepancy",
        paper_ref="FedDisco (Ye et al., ICML 2023)",
        signal_desc="Label distribution discrepancy d_k = sum_c |p_k(c) - 1/C| computed locally by client k.",
        mechanism_desc="Computes aggregation weights via ReLU(n_k / N - a * d_k + b).",
    ),
    AlgoEntry(
        algo_id=2,
        name="FedImp",
        group="T1_Data_Label_Distribution",
        rel_dir="algo/T1_Data_Label_Distribution/FedImp",
        strategy_class="FedImp",
        strategy_kwargs_from_cfg={"tau": "impurity-tau"},
        fixed_strategy_kwargs={},
        signal_key="label_entropy",
        paper_ref="FedImp (IEEE TAI 2026, Eqs. 5-7, Alg. 1)",
        signal_desc="Normalized Shannon label entropy S_k = -(1 / ln C) * sum_c p_k(c) ln p_k(c) in [0, 1].",
        mechanism_desc="Assigns exponential entropy-weighted coefficients psi_k proportional to n_k * exp(S_k / tau).",
    ),
    AlgoEntry(
        algo_id=3,
        name="FedLA",
        group="T1_Data_Label_Distribution",
        rel_dir="algo/T1_Data_Label_Distribution/FedLA",
        strategy_class="FedLA",
        strategy_kwargs_from_cfg={"num_classes": "num-classes"},
        fixed_strategy_kwargs={},
        signal_key="label_share_W",
        paper_ref="FedLA (Sec. III.A, Alg. 1)",
        signal_desc="Per-class label share contribution W(c_k) = sum_{j: S(l_j)>0} S(c_k, l_j) / S(l_j).",
        mechanism_desc="Normalizes label contribution scores directly via W(c_k) / sum_i W(c_i).",
    ),
    AlgoEntry(
        algo_id=4,
        name="FedGBE",
        group="T2_Loss_Based",
        rel_dir="algo/T2_Loss_Based/FedGBE",
        strategy_class="FedGBE",
        strategy_kwargs_from_cfg={"gbe_eps": "gbe-eps"},
        fixed_strategy_kwargs={},
        signal_key="bound_disagreement",
        paper_ref="FedGBE (Eqs. 8-11, 16-20, Alg. 1)",
        signal_desc="Generalization bound disagreement eta_k derived from JSD loss on the broadcast global model.",
        mechanism_desc="Applies inverse-disagreement weighting w_k proportional to 1 / (eta_k + eps).",
    ),
    AlgoEntry(
        algo_id=5,
        name="FedA2W",
        group="T2_Loss_Based",
        rel_dir="algo/T2_Loss_Based/FedA2W",
        strategy_class="FedA2W",
        strategy_kwargs_from_cfg={
            "push_factor": "push-factor",
            "skew_threshold": "skew-threshold",
        },
        fixed_strategy_kwargs={},
        signal_key="train_loss",
        paper_ref="FedA2W (Sec. 3, Alg. 1)",
        signal_desc="Mean local training cross-entropy loss l_k reported by client k after local SGD.",
        mechanism_desc="Checks loss skewness to select center cv (mean or median) and weights by exp(-pf * |l_k - cv|).",
    ),
    AlgoEntry(
        algo_id=6,
        name="FedAAW",
        group="T3_Pre_Update_Gradient",
        rel_dir="algo/T3_Pre_Update_Gradient/FedAAW",
        strategy_class="FedAAW",
        strategy_kwargs_from_cfg={
            "beta": "aaw-beta",
            "gamma": "aaw-gamma",
            "eps": "aaw-eps",
        },
        fixed_strategy_kwargs={},
        signal_key="grad_norm_sq",
        paper_ref="FedAAW (Eqs. 19-20, Alg. 1)",
        signal_desc="Squared L2 norm of the pre-update full-batch gradient ||grad F_k(w_{t,0})||_2^2.",
        mechanism_desc="Maintains cumulative gradient norm average R_k^t and applies Softmax(n_k/N + beta/(R_k^t + eps) - gamma).",
    ),
]

ALGO_BY_ID: dict[int, AlgoEntry] = {e.algo_id: e for e in ALGO_CATALOG}
ALGO_BY_NAME: dict[str, AlgoEntry] = {e.name.lower(): e for e in ALGO_CATALOG}

T456_CATALOG: list[AlgoEntry] = [
    AlgoEntry(
        algo_id=7,
        name="FedAWARE",
        group="T4_Update_Gradient_Alignment",
        rel_dir="algo/T4_Update_Gradient_Alignment/FedAWARE",
        strategy_class="FedAWARE",
        strategy_kwargs_from_cfg={
            "momentum_alpha": "momentum-alpha",
            "server_lr": "server-lr",
            "frank_wolfe_iters": "frank-wolfe-iters",
        },
        fixed_strategy_kwargs={},
        signal_key="frank_wolfe_lambda",
        paper_ref="FedAWARE (Sec. 3, Alg. 1, App. B.1)",
        signal_desc="Frank-Wolfe quadratic programming weights over the server-side momentum update Gram matrix.",
        mechanism_desc="Updates per-client displacement momentum m_i^t and solves min_{lambda in Delta} lambda^T G lambda.",
    ),
    AlgoEntry(
        algo_id=8,
        name="FedAWA",
        group="T4_Update_Gradient_Alignment",
        rel_dir="algo/T4_Update_Gradient_Alignment/FedAWA",
        strategy_class="FedAWA",
        strategy_kwargs_from_cfg={
            "awa_lr": "awa-lr",
            "awa_steps": "awa-steps",
            "reg_gamma": "reg-gamma",
        },
        fixed_strategy_kwargs={},
        signal_key="awa_opt_lambda",
        paper_ref="FedAWA (CVPR 2025, Eqs. 1-3, Alg. 1)",
        signal_desc="Adam-optimized aggregation weights minimizing update distance ||tau_k - tau_g||_2 with cosine regularization.",
        mechanism_desc="Runs 20 Adam steps minimizing update distance plus 1 - cos(sum lambda_k theta_k, theta_g).",
    ),
    AlgoEntry(
        algo_id=9,
        name="FedMGDA+",
        group="T4_Update_Gradient_Alignment",
        rel_dir="algo/T4_Update_Gradient_Alignment/FedMGDA+",
        strategy_class="FedMGDAPlus",
        strategy_kwargs_from_cfg={
            "epsilon": "epsilon",
            "server_lr": "server-lr",
        },
        fixed_strategy_kwargs={},
        signal_key="mgda_pareto_lambda",
        paper_ref="FedMGDA+ (Sec. 3, Eq. 14, Alg. 1)",
        signal_desc="Epsilon-constrained Pareto multi-objective weights over unit-normalized client pseudo-gradients.",
        mechanism_desc="Unit-normalizes g_i / ||g_i||_2 and solves the constrained QP ||lambda - lambda_0||_inf <= epsilon via SLSQP.",
    ),
    AlgoEntry(
        algo_id=10,
        name="RegSimAgg",
        group="T5_Parameter_Cloud",
        rel_dir="algo/T5_Parameter_Cloud/RegSimAgg",
        strategy_class="RegSimAgg",
        strategy_kwargs_from_cfg={
            "window_size": "window-size",
            "reg_start_round": "reg-start-round",
            "reg_eps": "reg-eps",
        },
        fixed_strategy_kwargs={},
        signal_key="cloud_l1_similarity",
        paper_ref="RegSimAgg (Sec. 2.2, Eqs. 1-7, Alg. 1)",
        signal_desc="L1 distance from client parameters to the parameter cloud centroid ||p_c - p_hat||_1.",
        mechanism_desc="Selects clients via a sliding window and weights by inverse L1 cloud distance combined with sample ratio.",
    ),
    AlgoEntry(
        algo_id=11,
        name="FedCW",
        group="T5_Parameter_Cloud",
        rel_dir="algo/T5_Parameter_Cloud/FedCW",
        strategy_class="FedCW",
        strategy_kwargs_from_cfg={
            "alpha_init": "alpha-init",
            "decay_lambda": "decay-lambda",
            "min_clients": "min-clients",
            "beta": "beta",
        },
        fixed_strategy_kwargs={},
        signal_key="global_l2_divergence",
        paper_ref="FedCW (Sec. 5, Eqs. 4-9, Alg. 1)",
        signal_desc="Server-side Euclidean parameter divergence d_k = ||w_k - w_global||_2.",
        mechanism_desc="Uses uniform averaging in round 1; from round 2 selects top-n_t divergent clients weighted by n_k * exp(beta * d_k / d_max).",
    ),
    AlgoEntry(
        algo_id=12,
        name="ShapFed-WA",
        group="T6_Last_Layer_Geometry",
        rel_dir="algo/T6_Last_Layer_Geometry/ShapFed-WA",
        strategy_class="ShapFedWA",
        strategy_kwargs_from_cfg={"mu": "cssv-mu"},
        fixed_strategy_kwargs={},
        signal_key="last_layer_cssv_gamma",
        paper_ref="ShapFed-WA (Sec. 4.1-4.2, Eqs. 5-7, Alg. 1)",
        signal_desc="Class-wise Shapley contribution score gamma_i from classifier last-layer row cosine similarity.",
        mechanism_desc="Computes row-wise cosine similarity on the final classifier layer against the global mean with EMA smoothing.",
    ),
]

ALL12_CATALOG: list[AlgoEntry] = list(ALGO_CATALOG) + list(T456_CATALOG)
ALL12_BY_ID: dict[int, AlgoEntry] = {e.algo_id: e for e in ALL12_CATALOG}
ALL12_BY_NAME: dict[str, AlgoEntry] = {e.name.lower(): e for e in ALL12_CATALOG}
_STRATEGY_CLS_CACHE: dict[int, tuple[type, dict[str, Any]]] = {}


def get_algo_index_map(entries: list[AlgoEntry] | None = None) -> dict[str, str]:
    """Return `{'1': 'FedDisco', ..., '12': 'ShapFed-WA'}` mapping string IDs to canonical names."""
    items = entries if entries is not None else ALL12_CATALOG
    return {str(e.algo_id): e.name for e in items}


def load_strategy_class_and_cfg(entry: AlgoEntry) -> tuple[type, dict[str, Any]]:
    """Dynamically load and cache `(StrategyClass, app_config_dict)` for `entry`."""
    if entry.algo_id in _STRATEGY_CLS_CACHE:
        return _STRATEGY_CLS_CACHE[entry.algo_id]

    app_dir = REPO_ROOT / entry.rel_dir
    with (app_dir / "pyproject.toml").open("rb") as f:
        app_cfg = dict(tomllib.load(f).get("tool", {}).get("flwr", {}).get("app", {}).get("config", {}))

    strat_file = app_dir / "source" / "strategy.py"
    mod_name = f"_llm_selector_strat_{entry.algo_id}"
    spec = importlib.util.spec_from_file_location(mod_name, strat_file)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load strategy module at {strat_file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    strat_cls = getattr(module, entry.strategy_class)
    _STRATEGY_CLS_CACHE[entry.algo_id] = (strat_cls, app_cfg)
    return strat_cls, app_cfg


def instantiate_strategy(
    entry: AlgoEntry,
    seed: int = 42,
    fraction_train: float = 1.0,
    fraction_evaluate: float = 1.0,
) -> tuple[Any, dict[str, Any]]:
    """Create a fresh Flower strategy instance for `entry` and return `(strategy, app_cfg)`."""
    strat_cls, app_cfg = load_strategy_class_and_cfg(entry)
    kwargs: dict[str, Any] = {
        "fraction_train": float(fraction_train),
        "fraction_evaluate": float(fraction_evaluate),
        **entry.fixed_strategy_kwargs,
    }
    for param_name, cfg_key in entry.strategy_kwargs_from_cfg.items():
        if cfg_key in app_cfg:
            kwargs[param_name] = app_cfg[cfg_key]
    init_params = inspect.signature(strat_cls.__init__).parameters
    if "seed" in init_params and "seed" not in kwargs:
        kwargs["seed"] = int(seed)
    return strat_cls(**kwargs), app_cfg


def build_55_combos() -> list[dict[str, Any]]:
    """Return all 55 `(transform, partition)` combinations grouped into 5 blocks of 11."""
    combos: list[dict[str, Any]] = []
    combo_id = 0
    for session_idx, (t_name, _) in enumerate(TRANSFORM_LIST, start=1):
        for p_name, _ in PARTITION_LIST:
            combos.append(
                {
                    "combo_id": combo_id,
                    "session_id": session_idx,
                    "partition_name": p_name,
                    "transform_name": t_name,
                }
            )
            combo_id += 1
    return combos
