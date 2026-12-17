"""Indexed catalog of the 6 client-signal FL algorithms (T1, T2, T3) strictly per original papers.

Note: Algorithms in T4 (FedAWARE, FedAWA, FedMGDA+), T5 (RegSimAgg, FedCW), and T6 (ShapFed-WA)
run plain local SGD on clients and upload full model weights without client-side signal metrics;
they are deferred to a separate server-geometry study so no unverified proxy metrics are invented.
"""

from __future__ import annotations

import importlib.util
import inspect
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

# Server-side weight-geometry algorithms (T4, T5, T6): clients run plain SGD and upload full state_dict.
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
        signal_desc_vi="Nghiệm tỷ trọng quy hoạch bậc hai Frank-Wolfe trên ma trận Gram động lượng độ dời tại server.",
        mechanism_desc_vi="Cập nhật động lượng độ dời m_i^t và giải bài toán chuẩn nhỏ nhất min_{lambda in Delta} lambda^T G lambda.",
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
        signal_desc_vi="Nghiệm tỷ trọng tối ưu Adam + điều chuẩn cosine trên khoảng cách vector cập nhật ||tau_k - tau_g||_2 tại server.",
        mechanism_desc_vi="Tối ưu 20 bước Adam trên hàm mục tiêu khoảng cách cập nhật kết hợp 1 - cos(sum lambda_k theta_k, theta_g).",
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
        signal_desc_vi="Nghiệm tỷ trọng tối ưu đa mục tiêu Pareto ràng buộc bán kính epsilon trên pseudo-gradient chuẩn hóa tại server.",
        mechanism_desc_vi="Chuẩn hóa đơn vị g_i / ||g_i||_2 và giải bài toán QP ràng buộc ||lambda - lambda_0||_inf <= epsilon bằng SLSQP.",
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
        signal_desc_vi="Khoảng cách chuẩn L1 từ tham số client tới tâm đám mây ||p_c - p_hat||_1 (kèm điều chuẩn biến thiên từ vòng 11).",
        mechanism_desc_vi="Chọn client theo cửa sổ trượt và gộp theo nghịch đảo khoảng cách L1 kết hợp tỷ lệ cỡ mẫu.",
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
        signal_desc_vi="Độ phân kỳ Euclid d_k = ||w_k - w_global||_2 tính tại server.",
        mechanism_desc_vi="Vòng 1 gộp đều 1/K và lưu d_k; từ vòng 2 chọn top-n_t client có d_k lớn nhất và gộp theo n_k * exp(beta * d_k / d_max).",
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
        signal_desc_vi="Điểm đóng góp Shapley theo lớp gamma_i trên độ tương đồng cosine hàng lớp phân loại cuối tại server.",
        mechanism_desc_vi="Tính cosine từng hàng ma trận lớp cuối với trung bình toàn cục, làm mượt EMA và gộp theo gamma_i.",
    ),
]

ALL12_CATALOG: list[AlgoEntry] = list(ALGO_CATALOG) + list(T456_CATALOG)
ALL12_BY_ID: dict[int, AlgoEntry] = {e.algo_id: e for e in ALL12_CATALOG}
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
