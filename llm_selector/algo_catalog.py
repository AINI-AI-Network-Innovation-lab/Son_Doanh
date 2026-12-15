"""Indexed catalog of the 12 selected FL aggregation algorithms (X1..X12) and 55 data combos."""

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
    """Indexed specification of one FL aggregation algorithm X_m (m in 1..12)."""

    algo_id: int
    name: str
    group: str
    rel_dir: str
    strategy_class: str
    strategy_kwargs_from_cfg: dict[str, str]
    fixed_strategy_kwargs: dict[str, Any]
    signal_key: str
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
        signal_key="discrepancy_l1",
        signal_desc_vi="Khoảng cách L1 giữa phân phối nhãn cục bộ của client k và phân phối đều toàn cục.",
        mechanism_desc_vi="Gán trọng số theo ReLU(n_k/N - a * d_k + b): giảm ảnh hưởng client lệch nhãn nặng nhưng giữ client nhiều mẫu sạch.",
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
        signal_desc_vi="Entropy Shannon chuẩn hóa trong [0, 1] của phân phối nhãn cục bộ trên client k.",
        mechanism_desc_vi="Gán trọng số tỷ lệ với n_k * exp(S_k / tau): ưu tiên client có độ đa dạng lớp nhãn cao.",
    ),
    AlgoEntry(
        algo_id=3,
        name="FedLA",
        group="T1_Data_Label_Distribution",
        rel_dir="algo/T1_Data_Label_Distribution/FedLA",
        strategy_class="FedLA",
        strategy_kwargs_from_cfg={"num_classes": "num-classes"},
        fixed_strategy_kwargs={},
        signal_key="label_share_score",
        signal_desc_vi="Tổng tỷ phần mẫu theo từng lớp W(c_k) = sum_j S(c_k, l_j) / S(l_j) của client k.",
        mechanism_desc_vi="Cân bằng đóng góp theo từng lớp nhãn trên toàn hệ thống, bảo vệ client giữ lớp hiếm bị cô lập.",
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
        signal_desc_vi="Độ bất đồng cận tổng quát hóa Hellinger eta_k tính từ JSD loss trên mô hình toàn cục đầu vòng.",
        mechanism_desc_vi="Gán trọng số nghịch đảo 1 / (eta_k + eps): hạ trọng số client có phương sai loss hoặc nhiễu nhãn cao.",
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
        signal_desc_vi="Giá trị cross-entropy loss huấn luyện trung bình của client k ở vòng đầu tiên.",
        mechanism_desc_vi="Chọn tâm Mean hoặc Median theo độ lệch phân phối loss liên client, phạt exp(-pf * |loss_k - tâm|) để chặn cả nhiễu nhãn lẫn client ít mẫu quá khớp.",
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
        signal_key="pre_sgd_grad_norm_sq",
        signal_desc_vi="Bình phương chuẩn L2 của gradient toàn cục tính trên tập dữ liệu client k trước khi cập nhật SGD.",
        mechanism_desc_vi="Tính Softmax KKT kết hợp tỷ lệ mẫu n_k/N và nghịch đảo trung bình tích lũy bình phương chuẩn gradient trước cập nhật.",
    ),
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
        signal_key="pseudo_grad_l2_norm",
        signal_desc_vi="Chuẩn L2 của vector độ dời tham số học được ||w_0 - w_k||_2 sau huấn luyện cục bộ vòng 1.",
        mechanism_desc_vi="Lưu bộ đệm động lượng EMA độ dời của từng client và giải bài toán điểm chuẩn nhỏ nhất bằng Frank-Wolfe.",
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
        signal_key="tau_dist_to_global_vec",
        signal_desc_vi="Khoảng cách L2 giữa vector cập nhật của client k và vector cập nhật trung bình có trọng số mẫu.",
        mechanism_desc_vi="Tối ưu trọng số bằng Adam để giảm khoảng cách tới hướng cập nhật chung kèm điều chuẩn cosine với mô hình toàn cục.",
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
        signal_key="unit_grad_cosine_align",
        signal_desc_vi="Độ tương đồng cosine giữa vector cập nhật chuẩn hóa đơn vị của client k và hướng trung bình đơn vị.",
        mechanism_desc_vi="Chuẩn hóa độ dài pseudo-gradient từng client và giải bài toán quy hoạch bậc hai tìm hướng giảm chung Pareto trong lân cận epsilon.",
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
        signal_key="cloud_centroid_l1_dist",
        signal_desc_vi="Khoảng cách L1 từ bộ tham số cục bộ của client k tới tâm trung bình đám mây tham số.",
        mechanism_desc_vi="Chọn client theo cửa sổ trượt, gộp kết hợp nghịch đảo khoảng cách L1 tới tâm đám mây, tỷ lệ mẫu và điều chuẩn độ biến thiên tham số qua vòng.",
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
        signal_key="global_model_l2_div",
        signal_desc_vi="Khoảng cách Euclid (L2) giữa toàn bộ state_dict của client k và mô hình toàn cục đầu vòng.",
        mechanism_desc_vi="Sàng lọc số client tham gia suy giảm dần theo vòng dựa trên độ phân kỳ L2 và nhân trọng số n_k * exp(beta * d_norm).",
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
        signal_desc_vi="Điểm tương đồng cosine trung bình theo từng hàng lớp phân loại cuối (CSSV gamma_k trong [0, 1]).",
        mechanism_desc_vi="Đo đóng góp hình học từng lớp ngay trên ma trận trọng số tầng Linear cuối cùng kết hợp làm mượt EMA.",
    ),
]

ALGO_BY_ID: dict[int, AlgoEntry] = {e.algo_id: e for e in ALGO_CATALOG}
ALGO_BY_NAME: dict[str, AlgoEntry] = {e.name.lower(): e for e in ALGO_CATALOG}
_STRATEGY_CLS_CACHE: dict[int, tuple[type, dict[str, Any]]] = {}


def get_algo_index_map(entries: list[AlgoEntry] | None = None) -> dict[str, str]:
    """Return `{'1': 'FedDisco', ..., '12': 'ShapFed-WA'}` mapping string keys to names."""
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
    if entry.name == "RegSimAgg":
        kwargs["seed"] = int(seed)
    return strat_cls(**kwargs), app_cfg


def build_55_combos() -> list[dict[str, Any]]:
    """Return all 55 `(transform, partition)` combinations grouped into 5 balanced blocks of 11.

    Session s in {1..5} owns combos `[(s-1)*11 .. s*11 - 1]` (1 transform x all 11 partitioners),
    guaranteeing identical computational load across all 5 parallel Colab sessions.
    """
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
