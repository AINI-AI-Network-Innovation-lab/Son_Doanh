"""Indexed catalog of the 6 client-signal FL algorithms (T1, T2, T3) strictly per original papers.

Note: Algorithms in T4 (FedAWARE, FedAWA, FedMGDA+), T5 (RegSimAgg, FedCW), and T6 (ShapFed-WA)
run plain local SGD on clients and upload full model weights without client-side signal metrics;
they are deferred to a separate server-geometry study so no unverified proxy metrics are invented.
"""

from __future__ import annotations

import importlib.util
import pathlib
import tomllib
from dataclasses import dataclass
from typing import Any

from common.dynamic_data import PARTITION_LIST, TRANSFORM_LIST

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

DEFAULT_10_SEEDS: list[int] = [42, 101, 202, 303, 404, 505, 606, 707, 808, 909]


@dataclass(frozen=True)
class AlgoEntry:
    """Indexed specification of one client-signal FL aggregation algorithm X_m (m in 1..6)."""

    algo_id: int
    name: str
    group: str
    rel_dir: str
    strategy_class: str
    strategy_kwargs_from_cfg: dict[str, str]
    fixed_strategy_kwargs: dict[str, Any]
    signal_key: str
    paper_ref: str
    signal_desc_vi: str
    mechanism_desc_vi: str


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
        signal_desc_vi="Độ lệch phân phối nhãn d_k = sum_c |p_k(c) - 1/C| do client k tính trực tiếp từ phân phối nhãn cục bộ.",
        mechanism_desc_vi="Tính trọng số theo đúng công thức gốc p_k propto ReLU(n_k/N - a * d_k + b).",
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
        paper_ref="FedImp (Eqs. 5-7, Alg. 1)",
        signal_desc_vi="Entropy Shannon chuẩn hóa S_k = -(1 / ln C) * sum_c p_k(c) ln p_k(c) trong [0, 1] tính tại client k.",
        mechanism_desc_vi="Tính trọng số theo đúng Eq. (7): psi_k propto n_k * exp(S_k / tau).",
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
        signal_desc_vi="Điểm đóng góp nhãn W(c_k) = sum_{j: S(l_j)>0} S(c_k, l_j) / S(l_j) tính từ vector đếm mẫu từng lớp S(c_k, l_j) do client k gửi lên.",
        mechanism_desc_vi="Chuẩn hóa trực tiếp W(c_k) / sum_i W(c_i) theo đúng Alg. 1 của bài báo FedLA.",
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
        signal_desc_vi="Độ bất đồng cận tổng quát hóa Hellinger eta_k tính tại client k từ JSD loss trên mô hình toàn cục đầu vòng.",
        mechanism_desc_vi="Tính trọng số nghịch đảo theo đúng Eq. (20): w_k propto 1 / (eta_k + eps).",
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
        signal_desc_vi="Giá trị loss huấn luyện cục bộ trung bình l_k do client k gửi về sau quá trình SGD.",
        mechanism_desc_vi="Kiểm tra độ lệch skewness của {l_k} để chọn tâm cv (Mean hoặc Median) và gán trọng số exp(-pf * |l_k - cv|).",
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
        paper_ref="FedAAW (Eqs. 19-20, Alg. 1 line 9)",
        signal_desc_vi="Bình phương chuẩn L2 gradient toàn cục ||grad F_k(w_{t,0})||_2^2 tính tại client k trước khi cập nhật SGD.",
        mechanism_desc_vi="Cập nhật trung bình tích lũy R_k^t (Eq. 19) và lấy Softmax trên (n_k/N + beta / (R_k^t + eps) - gamma) (Eq. 20).",
    ),
]

ALGO_BY_ID: dict[int, AlgoEntry] = {e.algo_id: e for e in ALGO_CATALOG}
ALGO_BY_NAME: dict[str, AlgoEntry] = {e.name.lower(): e for e in ALGO_CATALOG}
_STRATEGY_CLS_CACHE: dict[int, tuple[type, dict[str, Any]]] = {}


def get_algo_index_map(entries: list[AlgoEntry] | None = None) -> dict[str, str]:
    """Return `{'1': 'FedDisco', ..., '6': 'FedAAW'}` mapping string keys to names."""
    items = entries if entries is not None else ALGO_CATALOG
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
    """Create a fresh strategy instance for `entry` and return `(strategy, app_cfg)`."""
    del seed
    strat_cls, app_cfg = load_strategy_class_and_cfg(entry)
    kwargs: dict[str, Any] = {
        "fraction_train": float(fraction_train),
        "fraction_evaluate": float(fraction_evaluate),
        **entry.fixed_strategy_kwargs,
    }
    for param_name, cfg_key in entry.strategy_kwargs_from_cfg.items():
        if cfg_key in app_cfg:
            kwargs[param_name] = app_cfg[cfg_key]
    return strat_cls(**kwargs), app_cfg


def build_55_combos() -> list[dict[str, Any]]:
    """Return all 55 `(transform, partition)` combinations grouped into 5 balanced blocks of 11."""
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
