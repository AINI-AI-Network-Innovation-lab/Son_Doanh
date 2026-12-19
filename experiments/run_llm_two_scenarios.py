"""Two-Track, Two-Scenario Zero-Leakage Evaluation Runner for LLM FL Selector (`L-NCA + Manhattan L1`).

Supports both unified architectural tracks requested for experimental comparison:
  - **Track 1 (`--track 1` — Dual-Threshold Coordinator with `w_iid` Fallback):**
      * Threshold 1 (`tau_llm`): Per-client signal drift + `L-NCA (r=16) + Manhattan (L1)` gate decides
        whether to invoke the LLM to switch the aggregation algorithm (with `cooldown` anti-chattering).
      * Threshold 2 (`tau_flip`): Per-client signal-flip detector (directional reversal in `edge_anisotropy`,
        `label_peer_align`, `r_knn_disagree` or extreme per-client L1 shift) confirmed by a zero-training
        1-pass Negative-Transfer Loss Gate (`mean_loss(w_global) > mean_loss(w_iid)` on the new phase) decides
        whether the Server broadcasts a clean `w_iid` model to 100% of clients or continues from `w_global`.
  - **Track 2 (`--track 2` — Practical Single-Threshold Coordinator without `w_iid`):**
      * Omits `w_iid` and Threshold 2 (since clean `w_iid` is rarely available in real-world FL).
      * Keeps Threshold 1 (`tau_llm`) to trigger LLM algorithm switching + strategy accumulator reset while
        always continuing from `w_global`.

Evaluation Metric (Stratified Per-Client Hold-Out 80/20):
  - Every client splits its local partition into 80% train / 20% val using per-class stratified sampling
    (preserving rare classes with count >= 2 in both train and val).
  - Scenario 1 (`10..20` combos, default `12` diverse combos on unseen seed `2026`): trains LLM-selected
    algorithm and all remaining `T1..T6` + `FedAvg` + `MOON` contenders to convergence from the exact same `w_0`,
    measuring Stratified Client Mean Accuracy (plus clean Global Test Accuracy as secondary reference).
  - Scenario 2 (`5..10` independent trials, default `5` trials x `3..4` phases): records Stratified Client
    Mean Accuracy immediately before each data-phase switch (`pre-switch mean_acc`) and averages across phases.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import math
import multiprocessing as mp
import os
import pathlib
import random
import sys
import time
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
VENV_SITE = REPO_ROOT / ".venv" / "Lib" / "site-packages"
for _p in (str(REPO_ROOT), str(VENV_SITE)):
    if pathlib.Path(_p).exists() and _p not in sys.path:
        sys.path.insert(0, _p)

if "--offline" in sys.argv:
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
import torch.nn as nn
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, RecordDict
from flwr.supercore.task_identity import TaskIdentity

from common.dynamic_data import (
    PARTITION_REGISTRY,
    SUPPORTED_DATASETS,
    TRANSFORM_REGISTRY,
    get_dataset_num_classes,
    load_cifar10_test_fast,
    load_dynamic_cifar10_partition,
    normalize_dataset_name,
)
from common.models import MODEL_REGISTRY, get_model_class
from common.strategy_base import StatefulGlobalStrategy
from common.training import get_device, test_model
from experiments.algo12_executor import (
    ALL12_NAMES,
    LocalFlowerGrid,
    build_algo12_strategy_and_cfg,
    build_client_train_fn_for_algo,
    build_fedavg_baseline,
    build_moon_baseline,
    build_moon_client_train_fn,
    resolve_algo_entry,
)
from experiments.extract_client_signals_550 import invoke_client_signal_extractor
from experiments.plot_two_scenarios import (
    generate_all_scenario2_plots,
    plot_scenario1_summary,
)
from llm_selector.algo_catalog import ALL12_CATALOG, build_55_combos
from llm_selector.claude_client import (
    DEFAULT_CLAUDE_CACHE_PATH,
    DEFAULT_CLAUDE_MODEL,
    ClaudeAlgoSelector,
    has_claude_api_key,
)
from llm_selector.lnca_retriever import LNCARetriever, get_or_fit_lnca_retriever
from llm_selector.merger import load_jsonl_samples
from llm_selector.prompt_builder import (
    assert_zero_prompt_leakage,
    build_zero_leakage_prompt_bundle,
    resolve_default_dataset_path,
    select_reference_examples_with_meta,
)

# Default 12 diverse combos (within requested 10..20 samples) spanning all 11 partitioners & all 5 transforms
DEFAULT_SCENARIO1_COMBOS: list[tuple[str, str]] = [
    ("balanced_iid", "identity"),
    ("inner_dirichlet", "brightness_contrast_shift"),
    ("classwise_dirichlet", "identity"),
    ("pathological_k2", "identity"),
    ("majority_skew", "gaussian_noise_graded"),
    ("rare_class_isolated", "gaussian_noise_graded"),
    ("log_normal_quantity", "brightness_contrast_shift"),
    ("coupled_qty_label", "heterogeneous_label_noise"),
    ("fds_embedding", "rotation_clusters"),
    ("dirichlet_sinkhorn", "heterogeneous_label_noise"),
    ("left_tail_overfit", "brightness_contrast_shift"),
    ("inner_dirichlet", "rotation_clusters"),
]


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _compute_cosine_lr(round_idx: int, total_rounds: int, lr: float, min_lr: float) -> float:
    if total_rounds <= 1:
        return float(lr)
    prog = float(round_idx - 1) / float(total_rounds - 1)
    return float(min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog)))


def _parse_combo_specs(raw_specs: list[str] | None) -> list[tuple[str, str]]:
    if not raw_specs:
        return list(DEFAULT_SCENARIO1_COMBOS)
    parsed: list[tuple[str, str]] = []
    for item in raw_specs:
        tok = item.strip()
        if not tok:
            continue
        sep = ":" if ":" in tok else ("__" if "__" in tok else None)
        if sep is None:
            raise ValueError(f"Invalid combo spec '{tok}'. Use 'partition:transform'")
        p_name, t_name = [x.strip() for x in tok.split(sep, 1)]
        if p_name not in PARTITION_REGISTRY:
            raise ValueError(f"Unknown partition '{p_name}'. Valid: {sorted(PARTITION_REGISTRY)}")
        if t_name not in TRANSFORM_REGISTRY:
            raise ValueError(f"Unknown transform '{t_name}'. Valid: {sorted(TRANSFORM_REGISTRY)}")
        parsed.append((p_name, t_name))
    return parsed


def _filter_reference_pool(
    all_samples: list[dict[str, Any]],
    *,
    excluded_combos: set[tuple[str, str]] | None = None,
    excluded_partitions: set[str] | None = None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for s in all_samples:
        p = str(s.get("partition_name", ""))
        t = str(s.get("transform_name", ""))
        if excluded_combos and (p, t) in excluded_combos:
            continue
        if excluded_partitions and p in excluded_partitions:
            continue
        out.append(s)
    return out


def build_stratified_client_loaders(
    *,
    partition_name: str,
    transform_name: str,
    seed: int,
    num_partitions: int,
    alpha: float,
    batch_size: int,
    dataset_name: str,
    stratified_split: bool = True,
) -> tuple[list[Any], list[Any]]:
    """Build per-client stratified `(train_loaders, val_loaders)` matching exact client data splits."""
    train_loaders: list[Any] = []
    val_loaders: list[Any] = []
    for cid in range(int(num_partitions)):
        tr_loader, val_loader, _, _ = load_dynamic_cifar10_partition(
            partition_id=cid,
            num_partitions=int(num_partitions),
            batch_size=int(batch_size),
            server_round=0,
            base_seed=int(seed),
            alpha=float(alpha),
            augment=False,
            cifar_stats=False,
            partition_name_override=partition_name,
            transform_name_override=transform_name,
            dataset_name=dataset_name,
            stratified_split=bool(stratified_split),
        )
        train_loaders.append(tr_loader)
        val_loaders.append(val_loader)
    return train_loaders, val_loaders


def build_stratified_client_valloaders(
    *,
    partition_name: str,
    transform_name: str,
    seed: int,
    num_partitions: int,
    alpha: float,
    batch_size: int,
    dataset_name: str,
    stratified_split: bool = True,
) -> list[Any]:
    """Build per-client stratified validation loaders matching exact client data splits."""
    _, val_loaders = build_stratified_client_loaders(
        partition_name=partition_name,
        transform_name=transform_name,
        seed=seed,
        num_partitions=num_partitions,
        alpha=alpha,
        batch_size=batch_size,
        dataset_name=dataset_name,
        stratified_split=stratified_split,
    )
    return val_loaders


def evaluate_loss_gate_on_train(
    *,
    model_cls: Any,
    global_sd: dict[str, torch.Tensor],
    wiid_sd: dict[str, torch.Tensor],
    client_trainloaders: list[Any],
    device: torch.device,
    margin: float = 0.0,
) -> dict[str, Any]:
    """Zero-training 1-pass Loss Gate strictly on client local TRAIN splits (zero val leakage).

    Opens the gate (broadcast `w_iid` to 100% of clients) iff:
        `mean_train_loss(w_global) > mean_train_loss(w_iid) + margin`
    """
    m_cur = model_cls()
    m_cur.load_state_dict(global_sd)
    _, loss_global, _ = evaluate_stratified_clients_mean_acc(m_cur, client_trainloaders, device)

    m_iid = model_cls()
    m_iid.load_state_dict(wiid_sd)
    _, loss_wiid, _ = evaluate_stratified_clients_mean_acc(m_iid, client_trainloaders, device)

    opened = bool(loss_global > loss_wiid + float(margin))
    return {
        "loss_global_pre": round(float(loss_global), 4),
        "loss_wiid_pre": round(float(loss_wiid), 4),
        "loss_diff": round(float(loss_global - loss_wiid), 4),
        "margin": round(float(margin), 4),
        "loss_gate_opened": opened,
    }


def _resolve_parallel_workers(workers_arg: str) -> tuple[int, int]:
    """Resolve `(num_workers, num_gpus)` cleanly for Kaggle T4 x2 / multi-GPU / single-GPU."""
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    raw = str(workers_arg).strip().lower()
    if raw == "auto":
        # On Kaggle T4 x2 (2 GPUs), spawns 2 persistent GPU workers (1 per T4) -> ~2x speedup, zero OOM
        n_workers = max(1, n_gpus) if n_gpus >= 2 else 1
    else:
        n_workers = max(1, int(raw))
    return n_workers, n_gpus


_WORKER_GPU_ID: int | None = None


def _init_gpu_worker(gpu_queue: Any) -> None:
    """Bind each persistent worker process cleanly to its assigned physical GPU (e.g. T4 #0 or T4 #1)."""
    global _WORKER_GPU_ID
    gpu_id = int(gpu_queue.get())
    _WORKER_GPU_ID = gpu_id
    if torch.cuda.is_available() and gpu_id >= 0:
        torch.cuda.set_device(gpu_id)
        torch.backends.cudnn.benchmark = True


def _run_s1_contender_task(task: dict[str, Any]) -> dict[str, Any]:
    """Execute one Scenario 1 contender to convergence on this worker's bound GPU/CPU."""
    device = get_device()
    c_name = str(task["c_name"])
    combo_seed = int(task["combo_seed"])
    ds_name = str(task["ds_name"])
    num_classes = int(task["num_classes"])
    model_name = str(task["model_name"])
    base_run_cfg = dict(task["base_run_cfg"])
    init_sd = task["init_sd"]
    p_name = str(task["partition_name"])
    t_name = str(task["transform_name"])
    num_partitions = int(task["num_partitions"])
    alpha = float(task["alpha"])
    max_rounds = int(task["max_rounds"])
    patience = int(task["patience"])
    lr = float(task["lr"])
    min_lr = float(task["min_lr"])
    moon_mu = float(task["moon_mu"])
    moon_temp = float(task["moon_temp"])
    stratified_eval = bool(task["stratified_client_eval"])

    set_global_seed(combo_seed)
    model_cls = get_model_class(model_name, num_classes=num_classes)
    global_testloader = load_cifar10_test_fast(batch_size=256, cifar_stats=False, dataset_name=ds_name)
    client_valloaders = build_stratified_client_valloaders(
        partition_name=p_name,
        transform_name=t_name,
        seed=combo_seed,
        num_partitions=num_partitions,
        alpha=alpha,
        batch_size=256,
        dataset_name=ds_name,
        stratified_split=stratified_eval,
    )

    set_global_seed(combo_seed)
    canon_name, grp, strat, run_cfg, train_fn = _instantiate_contender(
        c_name,
        base_run_cfg,
        model_cls=model_cls,
        seed=combo_seed,
        total_rounds=max_rounds,
        moon_mu=moon_mu,
        moon_temp=moon_temp,
    )
    grid = LocalFlowerGrid(num_partitions)
    arrays = ArrayRecord({k: v.clone() for k, v in init_sd.items()})
    node_states = {cid: RecordDict() for cid in range(num_partitions)}
    TaskIdentity.run_id = 1
    TaskIdentity.task_id = 1

    best_acc = -1.0
    best_global_acc = -1.0
    best_round = 0
    no_imp = 0
    hist: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for rnd in range(1, max_rounds + 1):
        lr_t = _compute_cosine_lr(rnd, max_rounds, lr, min_lr)
        arrays, m = _run_one_fl_round_with_strategy(
            server_round=rnd,
            strategy=strat,
            train_fn=train_fn,
            run_cfg=run_cfg,
            arrays=arrays,
            lr=lr_t,
            grid=grid,
            node_states=node_states,
        )
        ev_m = model_cls()
        ev_m.load_state_dict(arrays.to_torch_state_dict())
        c_mean_acc, c_mean_loss, _ = evaluate_stratified_clients_mean_acc(ev_m, client_valloaders, device)
        g_loss, g_acc = test_model(ev_m, global_testloader, device)
        primary_acc = c_mean_acc if stratified_eval else float(g_acc)
        hist.append(
            {
                "round": rnd,
                "train_loss": round(float(m["train_loss"]), 4),
                "client_val_loss": round(c_mean_loss, 4),
                "client_mean_acc": round(c_mean_acc, 4),
                "global_test_loss": round(float(g_loss), 4),
                "global_test_acc": round(float(g_acc), 4),
            }
        )
        if primary_acc > best_acc + 1e-6:
            best_acc = primary_acc
            best_global_acc = float(g_acc)
            best_round = rnd
            no_imp = 0
        else:
            no_imp += 1
        if patience > 0 and no_imp >= patience:
            break

    elapsed = round(time.perf_counter() - t0, 1)
    return {
        "algorithm": canon_name,
        "group": grp,
        "gpu_device": str(device),
        "best_acc": round(best_acc, 6),
        "best_global_test_acc": round(best_global_acc, 6),
        "best_round": best_round,
        "stopped_round": len(hist),
        "final_client_mean_acc": round(float(hist[-1]["client_mean_acc"]), 6),
        "final_global_test_acc": round(float(hist[-1]["global_test_acc"]), 6),
        "elapsed_sec": elapsed,
        "history": hist,
    }


def _run_s2_contender_task(task: dict[str, Any]) -> dict[str, Any]:
    """Execute one Scenario 2 fixed contender across all phases on this worker's bound GPU/CPU."""
    device = get_device()
    c_name = str(task["c_name"])
    trial_seed = int(task["trial_seed"])
    ds_name = str(task["ds_name"])
    num_classes = int(task["num_classes"])
    model_name = str(task["model_name"])
    phase_specs = list(task["phase_specs"])
    phase_cfgs = list(task["phase_cfgs"])
    init_sd = task["init_sd"]
    num_partitions = int(task["num_partitions"])
    alpha = float(task["alpha"])
    rounds_per_phase = int(task["rounds_per_phase"])
    total_rounds = int(task["total_rounds"])
    lr = float(task["lr"])
    min_lr = float(task["min_lr"])
    moon_mu = float(task["moon_mu"])
    moon_temp = float(task["moon_temp"])
    stratified_eval = bool(task["stratified_client_eval"])

    model_cls = get_model_class(model_name, num_classes=num_classes)
    global_testloader = load_cifar10_test_fast(batch_size=256, cifar_stats=False, dataset_name=ds_name)
    phase_valloaders: dict[int, list[Any]] = {}
    for ps in phase_specs:
        phase_valloaders[int(ps["phase"])] = build_stratified_client_valloaders(
            partition_name=ps["partition_name"],
            transform_name=ps["transform_name"],
            seed=int(ps["phase_seed"]),
            num_partitions=num_partitions,
            alpha=alpha,
            batch_size=256,
            dataset_name=ds_name,
            stratified_split=stratified_eval,
        )

    set_global_seed(trial_seed)
    canon_name, grp, strat, run_cfg, train_fn = _instantiate_contender(
        c_name,
        phase_cfgs[0],
        model_cls=model_cls,
        seed=trial_seed,
        total_rounds=total_rounds,
        moon_mu=moon_mu,
        moon_temp=moon_temp,
    )
    grid = LocalFlowerGrid(num_partitions)
    arrays = ArrayRecord({k: v.clone() for k, v in init_sd.items()})
    node_states = {cid: RecordDict() for cid in range(num_partitions)}
    TaskIdentity.run_id = 1
    TaskIdentity.task_id = 1
    hist_c: list[dict[str, Any]] = []
    t0_c = time.perf_counter()

    for rnd in range(1, total_rounds + 1):
        ph_idx = min((rnd - 1) // rounds_per_phase, len(phase_specs) - 1)
        ps = phase_specs[ph_idx]
        cur_cfg = {**run_cfg, **phase_cfgs[ph_idx]}
        phase_local_rnd = ((rnd - 1) % rounds_per_phase) + 1
        lr_start = lr if int(ps["phase"]) == 1 else (lr * 0.6)
        lr_t = _compute_cosine_lr(phase_local_rnd, rounds_per_phase, lr_start, min_lr)
        arrays, _ = _run_one_fl_round_with_strategy(
            server_round=rnd,
            strategy=strat,
            train_fn=train_fn,
            run_cfg=cur_cfg,
            arrays=arrays,
            lr=lr_t,
            grid=grid,
            node_states=node_states,
        )
        ev_m = model_cls()
        ev_m.load_state_dict(arrays.to_torch_state_dict())
        c_mean_acc, c_mean_loss, _ = evaluate_stratified_clients_mean_acc(
            ev_m, phase_valloaders[int(ps["phase"])], device
        )
        _, g_acc = test_model(ev_m, global_testloader, device)
        hist_c.append(
            {
                "round": rnd,
                "phase": int(ps["phase"]),
                "is_pre_switch_round": bool(rnd == int(ps["end_round"])),
                "partition": ps["partition_name"],
                "transform": ps["transform_name"],
                "client_mean_acc": round(c_mean_acc, 4),
                "global_test_acc": round(float(g_acc), 4),
                "client_val_loss": round(c_mean_loss, 4),
            }
        )

    el_c = round(time.perf_counter() - t0_c, 1)
    ps_accs = [round(float(hist_c[int(ps["end_round"]) - 1]["client_mean_acc"]), 6) for ps in phase_specs]
    mps = round(float(np.mean(ps_accs)), 6)
    return {
        "algorithm": canon_name,
        "group": grp,
        "gpu_device": str(device),
        "pre_switch_accs": ps_accs,
        "mean_pre_switch_acc": mps,
        "final_client_mean_acc": round(float(hist_c[-1]["client_mean_acc"]), 6),
        "final_global_test_acc": round(float(hist_c[-1]["global_test_acc"]), 6),
        "elapsed_sec": el_c,
        "history": hist_c,
    }


def evaluate_stratified_clients_mean_acc(
    model: nn.Module,
    client_valloaders: list[Any],
    device: torch.device,
) -> tuple[float, float, list[float]]:
    """Compute unweighted mean accuracy & mean CE loss across all K clients' stratified val splits."""
    accs: list[float] = []
    losses: list[float] = []
    for vl in client_valloaders:
        loss_k, acc_k = test_model(model, vl, device)
        losses.append(float(loss_k))
        accs.append(float(acc_k))
    mean_acc = float(np.mean(accs)) if accs else 0.0
    mean_loss = float(np.mean(losses)) if losses else 0.0
    return mean_acc, mean_loss, [round(a, 4) for a in accs]


def reset_batchnorm_running_stats(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Reset BatchNorm running_mean/running_var without touching learned weights (mitigates domain shift)."""
    out: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        if k.endswith("running_mean"):
            out[k] = torch.zeros_like(v)
        elif k.endswith("running_var"):
            out[k] = torch.ones_like(v)
        elif k.endswith("num_batches_tracked"):
            out[k] = torch.zeros_like(v)
        else:
            out[k] = v.clone()
    return out


def detect_per_client_signal_flip(
    prev_signals: list[list[float]],
    cur_signals: list[list[float]],
    signal_names: list[str],
    *,
    per_client_l1_thresh: float = 1.25,
    flip_client_ratio_thresh: float = 0.40,
) -> dict[str, Any]:
    """Per-client signal-flip & severe shift detector across `[15 x K]` privacy-safe matrices.

    Flags client `k` as experiencing a directional/regime flip if ANY of:
      1. Geometric orientation reversal: `edge_anisotropy` flips sign with `|prev - cur| >= 0.08`.
      2. Label-feature consistency shock: `|r_knn_disagree_cur - r_knn_disagree_prev| >= 0.10`.
      3. Peer label structure reversal: `|label_peer_align_cur - label_peer_align_prev| >= 0.35`.
      4. Overall per-client L1 signal shift across all 15 signals exceeds `per_client_l1_thresh`.
    """
    prev_m = np.asarray(prev_signals, dtype=np.float64)
    cur_m = np.asarray(cur_signals, dtype=np.float64)
    k_clients = cur_m.shape[1]
    idx_map = {str(n): i for i, n in enumerate(signal_names)}

    aniso_i = idx_map.get("edge_anisotropy")
    knn_i = idx_map.get("r_knn_disagree")
    align_i = idx_map.get("label_peer_align")

    per_client_l1 = np.sum(np.abs(cur_m - prev_m), axis=0)
    flipped_clients: list[int] = []
    geometric_flip_count = 0
    label_noise_shock_count = 0

    for k in range(k_clients):
        is_flip = False
        if aniso_i is not None:
            a_p, a_c = float(prev_m[aniso_i, k]), float(cur_m[aniso_i, k])
            if (a_p * a_c < 0.0) and abs(a_c - a_p) >= 0.08:
                is_flip = True
                geometric_flip_count += 1
        if knn_i is not None and abs(float(cur_m[knn_i, k]) - float(prev_m[knn_i, k])) >= 0.10:
            is_flip = True
            label_noise_shock_count += 1
        if align_i is not None and abs(float(cur_m[align_i, k]) - float(prev_m[align_i, k])) >= 0.35:
            is_flip = True
        if float(per_client_l1[k]) >= float(per_client_l1_thresh):
            is_flip = True
        if is_flip:
            flipped_clients.append(k)

    flip_ratio = float(len(flipped_clients)) / max(1, k_clients)
    return {
        "flipped_clients": flipped_clients,
        "flip_client_ratio": round(flip_ratio, 4),
        "mean_client_l1_shift": round(float(np.mean(per_client_l1)), 4),
        "max_client_l1_shift": round(float(np.max(per_client_l1)), 4),
        "geometric_flip_clients": geometric_flip_count,
        "label_noise_shock_clients": label_noise_shock_count,
        "flip_threshold_exceeded": bool(flip_ratio >= float(flip_client_ratio_thresh)),
    }


def pretrain_clean_wiid_model(
    *,
    model_cls: Any,
    init_sd: dict[str, torch.Tensor],
    dataset_name: str,
    num_classes: int,
    num_partitions: int,
    local_epochs: int,
    batch_size: int,
    lr: float,
    wiid_rounds: int,
    wiid_seed: int = 7777,
) -> dict[str, torch.Tensor]:
    """Pretrain a clean balanced `w_iid` baseline model (separate seed 7777) for Track 1 rollback."""
    set_global_seed(wiid_seed)
    cfg = {
        "dataset-name": dataset_name,
        "num-classes": num_classes,
        "num-server-rounds": wiid_rounds,
        "num-partitions": num_partitions,
        "fraction-train": 1.0,
        "fraction-evaluate": 1.0,
        "local-epochs": local_epochs,
        "learning-rate": lr,
        "batch-size": batch_size,
        "dataset-alpha": 0.3,
        "seed": wiid_seed,
        "weight-decay": 5e-4,
        "data-augment": False,
        "cifar-stats": False,
        "dynamic-partition": False,
        "static-partition-name": "balanced_iid",
        "static-transform-name": "identity",
        "use-raw-combo-seed": True,
        "stratified-client-split": True,
    }
    strat = build_fedavg_baseline(1.0, 1.0)
    train_fn = build_client_train_fn_for_algo(None, model_cls=model_cls)
    grid = LocalFlowerGrid(num_partitions)
    arrays = ArrayRecord({k: v.clone() for k, v in init_sd.items()})
    node_states = {cid: RecordDict() for cid in range(num_partitions)}
    TaskIdentity.run_id = 1
    TaskIdentity.task_id = 1
    for rnd in range(1, max(1, int(wiid_rounds)) + 1):
        lr_t = _compute_cosine_lr(rnd, max(1, int(wiid_rounds)), lr, lr * 0.2)
        arrays, _ = _run_one_fl_round_with_strategy(
            server_round=rnd,
            strategy=strat,
            train_fn=train_fn,
            run_cfg=cfg,
            arrays=arrays,
            lr=lr_t,
            grid=grid,
            node_states=node_states,
        )
    return {k: v.detach().cpu().clone() for k, v in arrays.to_torch_state_dict().items()}


def _run_one_fl_round_with_strategy(
    *,
    server_round: int,
    strategy: Any,
    train_fn: Any,
    run_cfg: dict[str, Any],
    arrays: ArrayRecord,
    lr: float,
    grid: LocalFlowerGrid,
    node_states: dict[int, RecordDict],
) -> tuple[ArrayRecord, dict[str, Any]]:
    if isinstance(strategy, StatefulGlobalStrategy):
        strategy._cache_arrays(arrays)
    cfg = ConfigRecord({"lr": float(lr), "server-round": int(server_round)})
    TaskIdentity.node_id = 0
    msgs = list(strategy.configure_train(server_round, arrays, cfg, grid))
    replies: list[Message] = []
    for msg in msgs:
        if "server-round" not in msg.content["config"]:
            msg.content["config"]["server-round"] = int(server_round)
        cid = int(msg.metadata.dst_node_id)
        TaskIdentity.node_id = cid
        ctx = Context(
            run_id=1,
            node_id=cid,
            node_config={"partition-id": cid, "num-partitions": int(run_cfg["num-partitions"])},
            state=node_states[cid],
            run_config=run_cfg,
        )
        replies.append(train_fn(msg, ctx))
    TaskIdentity.node_id = 0
    agg_arrays, agg_metrics = strategy.aggregate_train(server_round, replies)
    next_arrays = agg_arrays if agg_arrays is not None else arrays
    tr_loss = float(agg_metrics.get("train_loss", 0.0)) if agg_metrics else 0.0
    return next_arrays, {"train_loss": tr_loss}


def _instantiate_contender(
    name: str,
    base_run_cfg: dict[str, Any],
    *,
    model_cls: Any,
    seed: int,
    total_rounds: int,
    moon_mu: float,
    moon_temp: float,
) -> tuple[str, str, Any, dict[str, Any], Any]:
    low = name.strip().lower()
    if low == "fedavg":
        return (
            "FedAvg",
            "Baseline",
            build_fedavg_baseline(1.0, 1.0),
            dict(base_run_cfg),
            build_client_train_fn_for_algo(None, model_cls=model_cls),
        )
    if low == "moon":
        return (
            "MOON",
            f"Baseline(mu={moon_mu:g})",
            build_moon_baseline(moon_mu=moon_mu, temperature=moon_temp, fraction_train=1.0, fraction_evaluate=1.0),
            dict(base_run_cfg),
            build_moon_client_train_fn(model_cls=model_cls),
        )
    entry = resolve_algo_entry(name)
    strat, run_cfg = build_algo12_strategy_and_cfg(
        entry,
        base_run_cfg,
        seed=seed,
        reg_window_size=int(base_run_cfg["num-partitions"]),
        reg_start_round=max(3, total_rounds // 2),
    )
    train_fn = build_client_train_fn_for_algo(entry.algo_id, model_cls=model_cls)
    return entry.name, entry.group, strat, run_cfg, train_fn


# ---------------------------------------------------------------------------
# Mode 1: Self-Check (Zero API Quota)
# ---------------------------------------------------------------------------


def run_self_check(args: argparse.Namespace) -> None:
    ds_path = resolve_default_dataset_path(args.dataset)
    if not ds_path.is_file():
        raise FileNotFoundError(f"Dataset not found at {ds_path}")
    samples = load_jsonl_samples([ds_path])
    ok_key, key_src = has_claude_api_key()
    selector = ClaudeAlgoSelector(model=args.claude_model, base_url=args.claude_base_url)

    q = samples[0]
    q_p, q_t = str(q["partition_name"]), str(q["transform_name"])
    sig_names = list(q["signal_names"])
    refs, dists, meta = select_reference_examples_with_meta(
        samples,
        query_X=q["data_signals"],
        signal_names=sig_names,
        query_X_summary=q["data_signals_summary"],
        retrieval_mode=args.retrieval_mode,
        top_k=args.top_k_examples,
        exclude_partition_transform=(q_p, q_t),
    )
    bundle = build_zero_leakage_prompt_bundle(
        nearest_examples=refs,
        nearest_dists=dists,
        retrieval_meta=meta,
        query_X=q["data_signals"],
        signal_names=sig_names,
        query_X_summary=q["data_signals_summary"],
        verify_zero_leakage=True,
    )
    assert_zero_prompt_leakage(bundle["system_prompt"], bundle["context_json_str"])

    held_pool = _filter_reference_pool(samples, excluded_combos={(q_p, q_t)})
    target_mode = "accuracy" if "_acc_" in args.retrieval_mode else "combo"
    lnca = get_or_fit_lnca_retriever(held_pool, sig_names, rank=16, target_mode=target_mode)
    metric = "l2" if args.retrieval_mode.endswith("_l2") else "l1"

    # Also test per-client signal-flip detector between clean IID and rotation/label-noise
    s_alt = next(
        s for s in samples if s["partition_name"] == "coupled_qty_label" and s["transform_name"] == "heterogeneous_label_noise"
    )
    flip_chk = detect_per_client_signal_flip(q["data_signals"], s_alt["data_signals"], sig_names)

    n_workers, n_gpus = _resolve_parallel_workers(args.workers)
    use_loss_gate = (int(args.track) == 1) and bool(args.loss_gate)
    print(f"=== TRACK {args.track} SELF-CHECK (ZERO-LEAKAGE + L-NCA + STRATIFIED EVAL) ===")
    print(f"PyTorch / Device     : {torch.__version__} | {get_device()} (GPUs={n_gpus}, parallel_workers={n_workers})")
    print(f"Dataset 550 JSONL    : {ds_path} (rows={len(samples)})")
    print(f"Stratified 80/20 Eval: enabled={bool(args.stratified_client_eval)} (per-class stratified client hold-out)")
    print(f"API_KEY Status       : configured={ok_key} (source={key_src}) | base_url={selector.base_url}")
    print(f"Retrieval Mode       : {meta['method']} | Top-K={len(refs)} | nearest_dist={meta['nearest_dist']}")
    print(
        f"Threshold 1 (LLM)    : intra_p95={lnca.intra_p95_l1 if metric == 'l1' else lnca.intra_p95_l2:.3f} | "
        f"tau_llm(p99)={lnca.drift_threshold(metric):.3f} | "
        f"inter_p05={lnca.inter_p05_l1 if metric == 'l1' else lnca.inter_p05_l2:.3f}"
    )
    print(
        f"Threshold 2 (Flip)   : enabled={args.track == 1} | sample flip_ratio={flip_chk['flip_client_ratio']:.2f} "
        f"(mean_client_L1={flip_chk['mean_client_l1_shift']:.3f}, exceeded={flip_chk['flip_threshold_exceeded']})"
    )
    print(
        f"Loss Gate (w_iid)    : enabled={use_loss_gate} | scope={args.loss_gate_scope} | "
        f"margin={args.loss_gate_margin:.3f} | eval_split=client_train_only (zero val leakage)"
    )
    print(
        f"Prompt Leakage Check : PASS (0 forbidden names | "
        f"SystemPrompt={len(bundle['system_prompt'])} chars | ContextJSON={len(bundle['context_json_str'])} chars)"
    )


# ---------------------------------------------------------------------------
# Mode 2: Scenario 1 (Static Convergence on 10..20 Unseen-Seed Combos)
# ---------------------------------------------------------------------------


def run_scenario1(args: argparse.Namespace) -> dict[str, Any]:
    ds_name = normalize_dataset_name(args.dataset_name)
    num_classes = get_dataset_num_classes(ds_name)
    device = get_device()
    ds_path = resolve_default_dataset_path(args.dataset)
    all_samples = load_jsonl_samples([ds_path])
    global_testloader = load_cifar10_test_fast(batch_size=256, cifar_stats=False, dataset_name=ds_name)

    if args.num_random_combos and args.num_random_combos > 0:
        rng = random.Random(int(args.seed))
        grid55 = [(p, t) for _, _, p, t in build_55_combos()]
        combos = rng.sample(grid55, k=min(int(args.num_random_combos), len(grid55)))
    else:
        combos = _parse_combo_specs(args.combos)

    contender_names = (["FedAvg", "MOON"] if args.include_baselines else []) + list(ALL12_NAMES)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"track{args.track}_scenario1_{ds_name}_{args.model}"
    res_json = out_dir / f"{tag}_results.json"
    summary_csv = out_dir / f"{tag}_summary.csv"
    cache_path = pathlib.Path(args.cache_path) if args.cache_path else DEFAULT_CLAUDE_CACHE_PATH

    selector = ClaudeAlgoSelector(
        model=args.claude_model,
        base_url=args.claude_base_url,
        entries=ALL12_CATALOG,
        temperature=args.temperature,
        thinking_budget=args.thinking_budget,
        use_cache=not args.no_cache,
        cache_path=cache_path,
        min_interval_sec=args.min_interval_sec,
    )

    completed: dict[str, dict[str, Any]] = {}
    if not args.no_resume and res_json.is_file():
        try:
            prev = json.loads(res_json.read_text(encoding="utf-8"))
            for row in prev.get("combos", []):
                if row.get("combo_key") and len(row.get("contender_results", {})) >= len(contender_names):
                    completed[str(row["combo_key"])] = row
        except Exception:
            completed = {}

    n_workers, n_gpus = _resolve_parallel_workers(args.workers)
    run_start_wall = time.perf_counter()
    eval_label = "Stratified 80/20 Client Mean Acc" if args.stratified_client_eval else "Global Clean Test Acc"
    print(
        f"=== TRACK {args.track} | SCENARIO 1: STATIC CONVERGENCE ({ds_name.upper()}, {args.model}, seed={args.seed}) ===\n"
        f"Combos={len(combos)} | Eval={eval_label} | Retrieval={args.retrieval_mode} (Top-{args.top_k_examples}) | "
        f"Holdout={args.holdout_level} | MaxRounds={args.max_rounds} (patience={args.patience}) | "
        f"GPUs={n_gpus}, Workers={n_workers}"
    )

    pool: concurrent.futures.ProcessPoolExecutor | None = None
    if n_workers > 1 and n_gpus >= 1:
        ctx = mp.get_context("spawn")
        gpu_q = ctx.Queue()
        for w_i in range(n_workers):
            gpu_q.put(w_i % max(1, n_gpus))
        pool = concurrent.futures.ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=ctx,
            initializer=_init_gpu_worker,
            initargs=(gpu_q,),
        )

    combo_records: list[dict[str, Any]] = []
    try:
        for c_idx, (p_name, t_name) in enumerate(combos, start=1):
            if args.max_runtime_minutes and args.max_runtime_minutes > 0:
                el_min = (time.perf_counter() - run_start_wall) / 60.0
                if el_min >= float(args.max_runtime_minutes):
                    print(f"\n[TIME GUARD] Reached {el_min:.1f}m >= {args.max_runtime_minutes}m. Stopping cleanly (checkpoint saved).")
                    break
            combo_seed = int(args.seed) + (c_idx - 1) * 17
            combo_key = f"{p_name}__{t_name}__seed{combo_seed}"
            if combo_key in completed:
                rec = completed[combo_key]
                combo_records.append(rec)
                print(
                    f"\n[RESUME {c_idx}/{len(combos)}] {combo_key} | "
                    f"Claude=#{rec['claude_algo_id']:02d} {rec['claude_algo_name']} ({rec['claude_best_acc']*100:.2f}%) vs "
                    f"Oracle=#{rec['oracle_algo_id']:02d} {rec['oracle_algo_name']} ({rec['oracle_best_acc']*100:.2f}%)"
                )
                continue

            print(f"\n--- [Track {args.track} | Scenario 1 | Combo {c_idx}/{len(combos)}] {combo_key} ---", flush=True)
            # Step 1: Extract 15 privacy-safe client signals at t = 0
            sig_out = invoke_client_signal_extractor(
                partition_name=p_name,
                transform_name=t_name,
                seed=combo_seed,
                num_partitions=args.num_partitions,
                alpha=args.alpha,
                device=device,
                dataset_name=ds_name,
            )
            sig_names = sig_out["signal_names"]
            sig_mat = sig_out["data_signals"]
            sig_sum = sig_out["data_signals_summary"]

            # Step 2: Strict holdout + L-NCA + Manhattan L1 Top-60 + Zero-Leakage Prompt -> 1 LLM call
            excl_pt = (p_name, t_name) if (args.holdout_level == "combo" and ds_name == "cifar10") else None
            excl_part = p_name if (args.holdout_level == "partition" and ds_name == "cifar10") else None
            llm_choice = selector.select_algorithm(
                reference_examples=all_samples,
                query_X=sig_mat,
                signal_names=sig_names,
                query_X_summary=sig_sum,
                retrieval_mode=args.retrieval_mode,
                top_k_examples=args.top_k_examples,
                signal_repr="summary",
                exclude_partition_transform=excl_pt,
                exclude_partition_name=excl_part,
                zero_leakage_prompt=True,
                metadata={"track": args.track, "scenario": "scenario1", "combo_key": combo_key, "dataset_name": ds_name},
            )
            sel_id = int(llm_choice["selected_algo_id"])
            sel_name = str(llm_choice["selected_algo_name"])
            rmeta = llm_choice.get("retrieval_meta", {})
            print(
                f"  [LLM t=0] Selected #{sel_id:02d} {sel_name} | "
                f"L-NCA nearest_dist={rmeta.get('nearest_dist')} (tau={rmeta.get('intra_regime_p99_threshold')}, "
                f"ood={rmeta.get('ood_status')}) | cached={llm_choice['cached']} ({llm_choice['latency_sec']:.1f}s)",
                flush=True,
            )

            set_global_seed(combo_seed)
            model_cls = get_model_class(args.model, num_classes=num_classes)
            init_sd = {k: v.detach().cpu().clone() for k, v in model_cls().state_dict().items()}
            base_run_cfg: dict[str, Any] = {
                "dataset-name": ds_name,
                "num-classes": num_classes,
                "num-server-rounds": args.max_rounds,
                "num-partitions": args.num_partitions,
                "fraction-train": 1.0,
                "fraction-evaluate": 1.0,
                "local-epochs": args.local_epochs,
                "learning-rate": args.lr,
                "batch-size": args.batch_size,
                "dataset-alpha": args.alpha,
                "seed": combo_seed,
                "model-name": args.model,
                "weight-decay": 5e-4,
                "data-augment": False,
                "cifar-stats": False,
                "dynamic-partition": False,
                "static-partition-name": p_name,
                "static-transform-name": t_name,
                "use-raw-combo-seed": True,
                "stratified-client-split": bool(args.stratified_client_eval),
                "moon-mu": args.moon_mu,
                "moon-temperature": args.moon_temp,
            }

            ordered_contenders = [sel_name] + [c for c in contender_names if c != sel_name]
            contender_results: dict[str, dict[str, Any]] = {}
            task_payloads = [
                {
                    "c_name": c_name,
                    "combo_seed": combo_seed,
                    "ds_name": ds_name,
                    "num_classes": num_classes,
                    "model_name": args.model,
                    "base_run_cfg": base_run_cfg,
                    "init_sd": init_sd,
                    "partition_name": p_name,
                    "transform_name": t_name,
                    "num_partitions": args.num_partitions,
                    "alpha": args.alpha,
                    "max_rounds": args.max_rounds,
                    "patience": args.patience,
                    "lr": args.lr,
                    "min_lr": args.min_lr,
                    "moon_mu": args.moon_mu,
                    "moon_temp": args.moon_temp,
                    "stratified_client_eval": bool(args.stratified_client_eval),
                }
                for c_name in ordered_contenders
            ]

            if pool is not None:
                fut_map = {pool.submit(_run_s1_contender_task, tp): tp["c_name"] for tp in task_payloads}
                done_i = 0
                for fut in concurrent.futures.as_completed(fut_map):
                    done_i += 1
                    res_c = fut.result()
                    canon_name = res_c["algorithm"]
                    tag_pick = " [LLM PICK]" if canon_name == sel_name else ""
                    print(
                        f"    [{done_i:2d}/{len(ordered_contenders):2d} @{res_c['gpu_device']}] {canon_name:<12}{tag_pick:<11} | "
                        f"BestClientMean={res_c['best_acc']*100:5.2f}% (r={res_c['best_round']:02d}, stop={res_c['stopped_round']:02d}) | "
                        f"GlobalTest={res_c['best_global_test_acc']*100:5.2f}% | {res_c['elapsed_sec']:5.1f}s",
                        flush=True,
                    )
                    contender_results[canon_name] = res_c
            else:
                client_valloaders = build_stratified_client_valloaders(
                    partition_name=p_name,
                    transform_name=t_name,
                    seed=combo_seed,
                    num_partitions=args.num_partitions,
                    alpha=args.alpha,
                    batch_size=256,
                    dataset_name=ds_name,
                    stratified_split=args.stratified_client_eval,
                )
                for idx_c, c_name in enumerate(ordered_contenders, start=1):
                    set_global_seed(combo_seed)
                    canon_name, grp, strat, run_cfg, train_fn = _instantiate_contender(
                        c_name,
                        base_run_cfg,
                        model_cls=model_cls,
                        seed=combo_seed,
                        total_rounds=args.max_rounds,
                        moon_mu=args.moon_mu,
                        moon_temp=args.moon_temp,
                    )
                    grid = LocalFlowerGrid(args.num_partitions)
                    arrays = ArrayRecord({k: v.clone() for k, v in init_sd.items()})
                    node_states = {cid: RecordDict() for cid in range(args.num_partitions)}
                    TaskIdentity.run_id = 1
                    TaskIdentity.task_id = 1

                    best_acc = -1.0
                    best_global_acc = -1.0
                    best_round = 0
                    no_imp = 0
                    hist: list[dict[str, Any]] = []
                    t0 = time.perf_counter()

                    for rnd in range(1, args.max_rounds + 1):
                        lr_t = _compute_cosine_lr(rnd, args.max_rounds, args.lr, args.min_lr)
                        arrays, m = _run_one_fl_round_with_strategy(
                            server_round=rnd,
                            strategy=strat,
                            train_fn=train_fn,
                            run_cfg=run_cfg,
                            arrays=arrays,
                            lr=lr_t,
                            grid=grid,
                            node_states=node_states,
                        )
                        ev_m = model_cls()
                        ev_m.load_state_dict(arrays.to_torch_state_dict())
                        c_mean_acc, c_mean_loss, _ = evaluate_stratified_clients_mean_acc(
                            ev_m, client_valloaders, device
                        )
                        g_loss, g_acc = test_model(ev_m, global_testloader, device)
                        primary_acc = c_mean_acc if args.stratified_client_eval else float(g_acc)
                        hist.append(
                            {
                                "round": rnd,
                                "train_loss": round(float(m["train_loss"]), 4),
                                "client_val_loss": round(c_mean_loss, 4),
                                "client_mean_acc": round(c_mean_acc, 4),
                                "global_test_loss": round(float(g_loss), 4),
                                "global_test_acc": round(float(g_acc), 4),
                            }
                        )
                        if primary_acc > best_acc + 1e-6:
                            best_acc = primary_acc
                            best_global_acc = float(g_acc)
                            best_round = rnd
                            no_imp = 0
                        else:
                            no_imp += 1
                        if args.patience > 0 and no_imp >= args.patience:
                            break

                    elapsed = round(time.perf_counter() - t0, 1)
                    tag_pick = " [LLM PICK]" if canon_name == sel_name else ""
                    print(
                        f"    [{idx_c:2d}/{len(ordered_contenders):2d}] {canon_name:<12}{tag_pick:<11} | "
                        f"BestClientMean={best_acc*100:5.2f}% (r={best_round:02d}, stop={len(hist):02d}) | "
                        f"GlobalTest={best_global_acc*100:5.2f}% | {elapsed:5.1f}s",
                        flush=True,
                    )
                    contender_results[canon_name] = {
                        "algorithm": canon_name,
                        "group": grp,
                        "best_acc": round(best_acc, 6),
                        "best_global_test_acc": round(best_global_acc, 6),
                        "best_round": best_round,
                        "stopped_round": len(hist),
                        "final_client_mean_acc": round(float(hist[-1]["client_mean_acc"]), 6),
                        "final_global_test_acc": round(float(hist[-1]["global_test_acc"]), 6),
                        "elapsed_sec": elapsed,
                        "history": hist,
                    }

            t16_ranked = sorted(
                [(e.algo_id, e.name, contender_results[e.name]["best_acc"]) for e in ALL12_CATALOG],
                key=lambda x: (-x[2], x[0]),
            )
            ora_id, ora_name, ora_acc = t16_ranked[0]
            cld_acc = contender_results[sel_name]["best_acc"]
            cld_rank = next(i + 1 for i, x in enumerate(t16_ranked) if x[0] == sel_id)
            regret = max(0.0, ora_acc - cld_acc)
            top3_ids = [x[0] for x in t16_ranked[:3]]

            rec = {
                "combo_key": combo_key,
                "partition_name": p_name,
                "transform_name": t_name,
                "seed": combo_seed,
                "dataset_name": ds_name,
                "eval_metric": "stratified_client_mean_acc" if args.stratified_client_eval else "global_test_acc",
                "claude_algo_id": sel_id,
                "claude_algo_name": sel_name,
                "claude_best_acc": round(cld_acc, 6),
                "oracle_algo_id": ora_id,
                "oracle_algo_name": ora_name,
                "oracle_best_acc": round(ora_acc, 6),
                "regret": round(regret, 6),
                "claude_rank_in_12": cld_rank,
                "top1_hit": bool(sel_id == ora_id or regret <= 1e-6),
                "top3_hit": bool(sel_id in top3_ids),
                "top3_algo_names": [x[1] for x in t16_ranked[:3]],
                "fedavg_best_acc": contender_results["FedAvg"]["best_acc"] if "FedAvg" in contender_results else None,
                "moon_best_acc": contender_results["MOON"]["best_acc"] if "MOON" in contender_results else None,
                "retrieval_meta": rmeta,
                "llm_latency_sec": llm_choice["latency_sec"],
                "llm_cached": llm_choice["cached"],
                "contender_results": contender_results,
            }
            combo_records.append(rec)
            print(
                f"  => RESULT {combo_key}: Claude={sel_name} ({cld_acc*100:.2f}%, rank={cld_rank}/12) vs "
                f"Oracle={ora_name} ({ora_acc*100:.2f}%) | Regret={regret*100:.2f}% | Top3={rec['top3_hit']}",
                flush=True,
            )

            payload = _summarize_scenario1(combo_records, args)
            res_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            _write_scenario1_csv(summary_csv, combo_records)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    payload = _summarize_scenario1(combo_records, args)
    res_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_scenario1_csv(summary_csv, combo_records)
    p_s1 = plot_scenario1_summary(payload, out_dir / "plots" / f"{tag}_comparison.png")
    print(f"\n[TRACK {args.track} | SCENARIO 1 DONE] Saved -> {res_json}, {summary_csv} & {p_s1}")
    return payload


def _summarize_scenario1(records: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    if not records:
        return {"config": vars(args), "summary": {}, "combos": []}
    cld_mean = float(np.mean([r["claude_best_acc"] for r in records]) * 100.0)
    ora_mean = float(np.mean([r["oracle_best_acc"] for r in records]) * 100.0)
    reg_mean = float(np.mean([r["regret"] for r in records]) * 100.0)
    top1_rate = float(np.mean([1.0 if r["top1_hit"] else 0.0 for r in records]) * 100.0)
    top3_rate = float(np.mean([1.0 if r["top3_hit"] else 0.0 for r in records]) * 100.0)
    avg_rank = float(np.mean([r["claude_rank_in_12"] for r in records]))
    return {
        "config": {
            "track": args.track,
            "dataset_name": args.dataset_name,
            "model": args.model,
            "seed": args.seed,
            "retrieval_mode": args.retrieval_mode,
            "top_k_examples": args.top_k_examples,
            "holdout_level": args.holdout_level,
            "stratified_client_eval": bool(args.stratified_client_eval),
            "max_rounds": args.max_rounds,
            "patience": args.patience,
            "zero_leakage_prompt": True,
        },
        "summary": {
            "num_combos": len(records),
            "claude_mean_best_acc_pct": round(cld_mean, 2),
            "oracle_mean_best_acc_pct": round(ora_mean, 2),
            "mean_regret_pct": round(reg_mean, 2),
            "top1_rate_pct": round(top1_rate, 1),
            "top3_rate_pct": round(top3_rate, 1),
            "avg_rank_in_12": round(avg_rank, 2),
        },
        "combos": records,
    }


def _write_scenario1_csv(path: pathlib.Path, records: list[dict[str, Any]]) -> None:
    fields = [
        "combo_key",
        "claude_algo_name",
        "claude_best_acc_pct",
        "oracle_algo_name",
        "oracle_best_acc_pct",
        "regret_pct",
        "claude_rank_in_12",
        "top3_hit",
        "fedavg_best_acc_pct",
        "moon_best_acc_pct",
        "ood_status",
        "nearest_dist",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in records:
            w.writerow(
                {
                    "combo_key": r["combo_key"],
                    "claude_algo_name": r["claude_algo_name"],
                    "claude_best_acc_pct": round(r["claude_best_acc"] * 100.0, 2),
                    "oracle_algo_name": r["oracle_algo_name"],
                    "oracle_best_acc_pct": round(r["oracle_best_acc"] * 100.0, 2),
                    "regret_pct": round(r["regret"] * 100.0, 2),
                    "claude_rank_in_12": r["claude_rank_in_12"],
                    "top3_hit": r["top3_hit"],
                    "fedavg_best_acc_pct": round(r["fedavg_best_acc"] * 100.0, 2) if r["fedavg_best_acc"] is not None else "",
                    "moon_best_acc_pct": round(r["moon_best_acc"] * 100.0, 2) if r["moon_best_acc"] is not None else "",
                    "ood_status": r.get("retrieval_meta", {}).get("ood_status", ""),
                    "nearest_dist": r.get("retrieval_meta", {}).get("nearest_dist", ""),
                }
            )


# ---------------------------------------------------------------------------
# Mode 3: Scenario 2 (Phased Dynamic Adaptation across 5..10 Trials x 3..4 Phases)
# ---------------------------------------------------------------------------


def run_scenario2(args: argparse.Namespace) -> dict[str, Any]:
    ds_name = normalize_dataset_name(args.dataset_name)
    num_classes = get_dataset_num_classes(ds_name)
    device = get_device()
    ds_path = resolve_default_dataset_path(args.dataset)
    all_samples = load_jsonl_samples([ds_path])
    sig_names = list(all_samples[0]["signal_names"])
    global_testloader = load_cifar10_test_fast(batch_size=256, cifar_stats=False, dataset_name=ds_name)

    total_rounds = int(args.phases_per_trial) * int(args.rounds_per_phase)
    metric = "l2" if args.retrieval_mode.endswith("_l2") else "l1"
    target_mode = "accuracy" if "_acc_" in args.retrieval_mode else "combo"
    use_wiid_gate = int(args.track) == 1

    if args.compare_all_12:
        fixed_contenders = ["FedAvg", "MOON"] + list(ALL12_NAMES)
    else:
        fixed_contenders = ["FedAvg", "MOON", "FedA2W", "FedAWA", "FedAAW", "RegSimAgg", "ShapFed-WA", "FedImp"]

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"track{args.track}_scenario2_{ds_name}_{args.model}"
    res_json = out_dir / f"{tag}_results.json"
    summary_csv = out_dir / f"{tag}_summary.csv"
    drift_csv = out_dir / f"{tag}_drift_log.csv"
    cache_path = pathlib.Path(args.cache_path) if args.cache_path else DEFAULT_CLAUDE_CACHE_PATH

    selector = ClaudeAlgoSelector(
        model=args.claude_model,
        base_url=args.claude_base_url,
        entries=ALL12_CATALOG,
        temperature=args.temperature,
        thinking_budget=args.thinking_budget,
        use_cache=not args.no_cache,
        cache_path=cache_path,
        min_interval_sec=args.min_interval_sec,
    )

    # Track 1: Pretrain (or load cached) clean w_iid reference model once on disjoint seed 7777
    wiid_sd: dict[str, torch.Tensor] | None = None
    if use_wiid_gate:
        wiid_ckpt = out_dir / f"wiid_pretrained_{ds_name}_{args.model}_r{args.wiid_rounds}.pt"
        model_cls_ref = get_model_class(args.model, num_classes=num_classes)
        if wiid_ckpt.is_file():
            wiid_sd = torch.load(wiid_ckpt, map_location="cpu", weights_only=True)
            print(f"[Track 1 | w_iid] Loaded cached clean w_iid model from {wiid_ckpt}", flush=True)
        else:
            print(
                f"[Track 1 | w_iid] Pretraining clean balanced w_iid reference model "
                f"({args.wiid_rounds} rounds on balanced_iid + identity, seed=7777)...",
                flush=True,
            )
            set_global_seed(7777)
            base_sd = {k: v.detach().cpu().clone() for k, v in model_cls_ref().state_dict().items()}
            wiid_sd = pretrain_clean_wiid_model(
                model_cls=model_cls_ref,
                init_sd=base_sd,
                dataset_name=ds_name,
                num_classes=num_classes,
                num_partitions=args.num_partitions,
                local_epochs=args.local_epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                wiid_rounds=args.wiid_rounds,
                wiid_seed=7777,
            )
            torch.save(wiid_sd, wiid_ckpt)
            ev_wiid = model_cls_ref()
            ev_wiid.load_state_dict(wiid_sd)
            w_loss, w_acc = test_model(ev_wiid, global_testloader, device)
            print(
                f"[Track 1 | w_iid] Pretrained & saved {wiid_ckpt} | "
                f"GlobalTest={w_acc*100:.2f}% (loss={w_loss:.3f})",
                flush=True,
            )

    completed_trials: dict[int, dict[str, Any]] = {}
    if not args.no_resume and res_json.is_file():
        try:
            prev = json.loads(res_json.read_text(encoding="utf-8"))
            for tr in prev.get("trials", []):
                if tr.get("trial_id") and len(tr.get("contenders", {})) >= len(fixed_contenders) + 1:
                    completed_trials[int(tr["trial_id"])] = tr
        except Exception:
            completed_trials = {}

    n_workers, n_gpus = _resolve_parallel_workers(args.workers)
    use_loss_gate = use_wiid_gate and bool(args.loss_gate)
    run_start_wall = time.perf_counter()

    grid55 = [(p, t) for _, _, p, t in build_55_combos()]
    track_label = (
        f"TRACK 1 (Dual-Threshold + Loss Gate[{args.loss_gate_scope}, margin={args.loss_gate_margin:.2f}] -> w_iid / w_global)"
        if use_wiid_gate
        else "TRACK 2 (Practical Single-Threshold: tau_llm only, always continue w_global)"
    )
    print(
        f"=== {track_label} | SCENARIO 2 ({ds_name.upper()}, {args.model}) ===\n"
        f"Trials={args.num_trials} | {args.phases_per_trial} phases x {args.rounds_per_phase} rounds = {total_rounds} rounds/trial | "
        f"Eval=Pre-Switch Stratified Client Mean Acc | Retrieval={args.retrieval_mode} (Top-{args.top_k_examples}) | "
        f"GPUs={n_gpus}, Workers={n_workers}"
    )

    pool: concurrent.futures.ProcessPoolExecutor | None = None
    if n_workers > 1 and n_gpus >= 1:
        ctx = mp.get_context("spawn")
        gpu_q = ctx.Queue()
        for w_i in range(n_workers):
            gpu_q.put(w_i % max(1, n_gpus))
        pool = concurrent.futures.ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=ctx,
            initializer=_init_gpu_worker,
            initargs=(gpu_q,),
        )

    claude_key_name = "ClaudeTrack1_DualGate" if use_wiid_gate else "ClaudeTrack2_LLMGate"
    trial_records: list[dict[str, Any]] = []
    try:
        for t_idx in range(1, int(args.num_trials) + 1):
            if args.max_runtime_minutes and args.max_runtime_minutes > 0:
                el_min = (time.perf_counter() - run_start_wall) / 60.0
                if el_min >= float(args.max_runtime_minutes):
                    print(f"\n[TIME GUARD] Reached {el_min:.1f}m >= {args.max_runtime_minutes}m. Stopping cleanly (checkpoint saved).")
                    break
            if t_idx in completed_trials:
                tr_rec = completed_trials[t_idx]
                trial_records.append(tr_rec)
                print(
                    f"\n[RESUME Trial {t_idx}/{args.num_trials}] "
                    f"{claude_key_name} PreSwitchMean={tr_rec['claude_mean_pre_switch_acc']*100:.2f}% | "
                    f"LLM calls={tr_rec['llm_calls']}/{total_rounds} | w_iid_resets={tr_rec['wiid_reset_count']}"
                )
                continue

            trial_seed = int(args.seed) + (t_idx - 1) * 101
            rng = random.Random(trial_seed)
            phase_combos = rng.sample(grid55, k=int(args.phases_per_trial))
            phase_specs = [
                {
                    "phase": ph_i + 1,
                    "start_round": ph_i * args.rounds_per_phase + 1,
                    "end_round": (ph_i + 1) * args.rounds_per_phase,
                    "partition_name": p_n,
                    "transform_name": t_n,
                    "phase_seed": trial_seed + (ph_i + 1) * 31,
                }
                for ph_i, (p_n, t_n) in enumerate(phase_combos)
            ]

            print(f"\n=== [Track {args.track} | Trial {t_idx}/{args.num_trials} | seed={trial_seed}] ===", flush=True)
            for ps in phase_specs:
                print(
                    f"  Phase {ps['phase']} (R{ps['start_round']:02d}..R{ps['end_round']:02d}): "
                    f"{ps['partition_name']} + {ps['transform_name']} (seed={ps['phase_seed']})",
                    flush=True,
                )

            excl_set = set(phase_combos) if (args.holdout_level == "combo" and ds_name == "cifar10") else set()
            trial_ref_pool = _filter_reference_pool(all_samples, excluded_combos=excl_set)
            lnca_index = get_or_fit_lnca_retriever(
                trial_ref_pool, sig_names, rank=16, target_mode=target_mode, seed=42
            )
            tau_llm = float(args.drift_threshold) if args.drift_threshold is not None else lnca_index.drift_threshold(metric)

            # Precompute 15 signals + stratified client TRAIN & VAL loaders for every phase
            phase_signals: dict[int, dict[str, Any]] = {}
            phase_trainloaders: dict[int, list[Any]] = {}
            phase_valloaders: dict[int, list[Any]] = {}
            for ps in phase_specs:
                sig_out = invoke_client_signal_extractor(
                    partition_name=ps["partition_name"],
                    transform_name=ps["transform_name"],
                    seed=ps["phase_seed"],
                    num_partitions=args.num_partitions,
                    alpha=args.alpha,
                    device=device,
                    dataset_name=ds_name,
                )
                sig_out["embedding"] = lnca_index.embed_summary(sig_out["data_signals_summary"], clip_query=True)
                phase_signals[ps["phase"]] = sig_out
                tr_ls, va_ls = build_stratified_client_loaders(
                    partition_name=ps["partition_name"],
                    transform_name=ps["transform_name"],
                    seed=ps["phase_seed"],
                    num_partitions=args.num_partitions,
                    alpha=args.alpha,
                    batch_size=256,
                    dataset_name=ds_name,
                    stratified_split=args.stratified_client_eval,
                )
                phase_trainloaders[ps["phase"]] = tr_ls
                phase_valloaders[ps["phase"]] = va_ls

            set_global_seed(trial_seed)
            model_cls = get_model_class(args.model, num_classes=num_classes)
            init_sd = {k: v.detach().cpu().clone() for k, v in model_cls().state_dict().items()}

            def _make_phase_cfg(ps: dict[str, Any]) -> dict[str, Any]:
                return {
                    "dataset-name": ds_name,
                    "num-classes": num_classes,
                    "num-server-rounds": total_rounds,
                    "num-partitions": args.num_partitions,
                    "fraction-train": 1.0,
                    "fraction-evaluate": 1.0,
                    "local-epochs": args.local_epochs,
                    "learning-rate": args.lr,
                    "batch-size": args.batch_size,
                    "dataset-alpha": args.alpha,
                    "seed": ps["phase_seed"],
                    "model-name": args.model,
                    "weight-decay": 5e-4,
                    "data-augment": False,
                    "cifar-stats": False,
                    "dynamic-partition": False,
                    "static-partition-name": ps["partition_name"],
                    "static-transform-name": ps["transform_name"],
                    "use-raw-combo-seed": True,
                    "stratified-client-split": bool(args.stratified_client_eval),
                    "moon-mu": args.moon_mu,
                    "moon-temperature": args.moon_temp,
                }

            def _phase_for_round(r: int) -> dict[str, Any]:
                idx = min((r - 1) // args.rounds_per_phase, len(phase_specs) - 1)
                return phase_specs[idx]

            # 1) Run LLM-guided coordinator (Track 1 Dual-Threshold + Loss Gate OR Track 2 LLM-Gate Only)
            set_global_seed(trial_seed)
            grid = LocalFlowerGrid(args.num_partitions)
            arrays = ArrayRecord({k: v.clone() for k, v in init_sd.items()})
            node_states = {cid: RecordDict() for cid in range(args.num_partitions)}
            TaskIdentity.run_id = 1
            TaskIdentity.task_id = 1

            anchor_emb: np.ndarray | None = None
            anchor_signals: list[list[float]] | None = None
            active_algo_id: int | None = None
            active_algo_name: str = ""
            active_strat: Any = None
            active_train_fn: Any = None
            active_run_cfg: dict[str, Any] = {}
            rounds_since_switch = 999
            llm_calls = 0
            wiid_resets = 0
            phase_reset_fresh_lr = False
            drift_events: list[dict[str, Any]] = []
            cld_hist: list[dict[str, Any]] = []
            t0 = time.perf_counter()

            for rnd in range(1, total_rounds + 1):
                ps = _phase_for_round(rnd)
                sig_info = phase_signals[ps["phase"]]
                cur_emb = sig_info["embedding"]
                cur_mat = sig_info["data_signals"]

                d_drift = (
                    0.0
                    if anchor_emb is None
                    else LNCARetriever.embedding_distance(cur_emb, anchor_emb, metric=metric)
                )
                flip_info = (
                    {
                        "flip_client_ratio": 0.0,
                        "mean_client_l1_shift": 0.0,
                        "flip_threshold_exceeded": False,
                        "geometric_flip_clients": 0,
                    }
                    if anchor_signals is None
                    else detect_per_client_signal_flip(
                        anchor_signals,
                        cur_mat,
                        sig_info["signal_names"],
                        per_client_l1_thresh=args.flip_l1_thresh,
                        flip_client_ratio_thresh=args.flip_client_ratio,
                    )
                )

                # Threshold 1: Track 2 strictly checks d_drift > tau_llm; Track 1 checks d_drift > tau_llm OR tau_flip
                t1_trigger = (anchor_emb is None) or (
                    (d_drift > tau_llm or (use_wiid_gate and flip_info["flip_threshold_exceeded"]))
                    and rounds_since_switch >= int(args.cooldown)
                )
                llm_called_here = False
                broadcast_model_kind = "w_global"
                loss_gate_checked = False
                loss_gate_opened = False
                loss_global_pre = None
                loss_wiid_pre = None

                if t1_trigger:
                    top_refs, top_dists, rmeta = lnca_index.retrieve_top_k(
                        sig_info["data_signals_summary"],
                        top_k=args.top_k_examples,
                        metric=metric,
                        clip_query=True,
                    )
                    bundle = build_zero_leakage_prompt_bundle(
                        nearest_examples=top_refs,
                        nearest_dists=top_dists,
                        retrieval_meta=rmeta,
                        query_X=cur_mat,
                        signal_names=sig_info["signal_names"],
                        query_X_summary=sig_info["data_signals_summary"],
                        entries=ALL12_CATALOG,
                        signal_repr="summary",
                        verify_zero_leakage=True,
                    )
                    choice = selector.select_from_prompt_bundle(
                        bundle,
                        metadata={"track": args.track, "scenario": "scenario2", "trial_id": t_idx, "round": rnd},
                    )
                    active_algo_id = int(choice["selected_algo_id"])
                    active_algo_name = str(choice["selected_algo_name"])
                    llm_calls += 1
                    llm_called_here = True
                    phase_reset_fresh_lr = False

                    # Threshold 2 + Loss Gate (Track 1 ONLY): Strictly on client TRAIN data (zero val leakage!)
                    should_check_t2 = (
                        use_wiid_gate
                        and anchor_emb is not None
                        and wiid_sd is not None
                        and (
                            flip_info["flip_threshold_exceeded"]
                            or (args.loss_gate_scope == "flip_or_drift" and d_drift > tau_llm)
                        )
                    )
                    if should_check_t2:
                        if use_loss_gate:
                            lg_res = evaluate_loss_gate_on_train(
                                model_cls=model_cls,
                                global_sd=arrays.to_torch_state_dict(),
                                wiid_sd=wiid_sd,
                                client_trainloaders=phase_trainloaders[ps["phase"]],
                                device=device,
                                margin=args.loss_gate_margin,
                            )
                            loss_gate_checked = True
                            loss_global_pre = lg_res["loss_global_pre"]
                            loss_wiid_pre = lg_res["loss_wiid_pre"]
                            loss_gate_opened = bool(lg_res["loss_gate_opened"])
                            if loss_gate_opened:
                                arrays = ArrayRecord({k: v.clone() for k, v in wiid_sd.items()})
                                broadcast_model_kind = "w_iid_reset"
                                wiid_resets += 1
                                phase_reset_fresh_lr = True
                            elif flip_info.get("geometric_flip_clients", 0) > 0:
                                arrays = ArrayRecord(reset_batchnorm_running_stats(arrays.to_torch_state_dict()))
                                broadcast_model_kind = "w_global_bn_reset"
                        elif flip_info["flip_threshold_exceeded"]:
                            arrays = ArrayRecord({k: v.clone() for k, v in wiid_sd.items()})
                            broadcast_model_kind = "w_iid_reset"
                            wiid_resets += 1
                            phase_reset_fresh_lr = True

                    anchor_emb = cur_emb.copy()
                    anchor_signals = [list(row) for row in cur_mat]
                    rounds_since_switch = 0
                    _, _, active_strat, active_run_cfg, active_train_fn = _instantiate_contender(
                        active_algo_name,
                        _make_phase_cfg(ps),
                        model_cls=model_cls,
                        seed=ps["phase_seed"],
                        total_rounds=args.rounds_per_phase,
                        moon_mu=args.moon_mu,
                        moon_temp=args.moon_temp,
                    )
                else:
                    active_run_cfg = {**active_run_cfg, **_make_phase_cfg(ps)}
                    rounds_since_switch += 1

                # Warm-restarted per-phase cosine LR schedule (full LR after w_iid reset or Phase 1)
                phase_local_rnd = ((rnd - 1) % args.rounds_per_phase) + 1
                lr_start = args.lr if (ps["phase"] == 1 or phase_reset_fresh_lr) else (args.lr * 0.6)
                lr_t = _compute_cosine_lr(phase_local_rnd, args.rounds_per_phase, lr_start, args.min_lr)

                arrays, m = _run_one_fl_round_with_strategy(
                    server_round=rnd,
                    strategy=active_strat,
                    train_fn=active_train_fn,
                    run_cfg=active_run_cfg,
                    arrays=arrays,
                    lr=lr_t,
                    grid=grid,
                    node_states=node_states,
                )
                ev_m = model_cls()
                ev_m.load_state_dict(arrays.to_torch_state_dict())
                c_mean_acc, c_mean_loss, _ = evaluate_stratified_clients_mean_acc(
                    ev_m, phase_valloaders[ps["phase"]], device
                )
                g_loss, g_acc = test_model(ev_m, global_testloader, device)
                is_pre_switch = rnd == ps["end_round"]

                row_log = {
                    "trial_id": t_idx,
                    "track": args.track,
                    "round": rnd,
                    "phase": ps["phase"],
                    "is_pre_switch_round": bool(is_pre_switch),
                    "partition": ps["partition_name"],
                    "transform": ps["transform_name"],
                    "d_drift_lnca": round(float(d_drift), 4),
                    "tau_llm": round(float(tau_llm), 4),
                    "flip_client_ratio": flip_info["flip_client_ratio"],
                    "flip_threshold_exceeded": bool(flip_info["flip_threshold_exceeded"]),
                    "llm_called": bool(llm_called_here),
                    "loss_gate_checked": bool(loss_gate_checked),
                    "loss_gate_opened": bool(loss_gate_opened),
                    "broadcast_model": broadcast_model_kind,
                    "loss_global_pre": round(float(loss_global_pre), 4) if loss_global_pre is not None else "",
                    "loss_wiid_pre": round(float(loss_wiid_pre), 4) if loss_wiid_pre is not None else "",
                    "selected_algo_id": active_algo_id,
                    "selected_algo_name": active_algo_name,
                    "client_mean_acc": round(c_mean_acc, 4),
                    "global_test_acc": round(float(g_acc), 4),
                    "client_val_loss": round(c_mean_loss, 4),
                }
                cld_hist.append(row_log)
                drift_events.append(row_log)
                lg_txt = (
                    f" | LossGate(w_g={loss_global_pre:.3f} vs w_iid={loss_wiid_pre:.3f} -> {'OPEN:w_iid' if loss_gate_opened else 'CLOSE:w_g'})"
                    if loss_gate_checked
                    else ""
                )
                trig_tag = f" << LLM SWITCH [{broadcast_model_kind}]{lg_txt}" if llm_called_here else ""
                ps_tag = " [PRE-SWITCH]" if is_pre_switch else ""
                print(
                    f"  [{claude_key_name}] R{rnd:02d}/{total_rounds:02d} (P{ps['phase']}) | "
                    f"d={d_drift:5.2f}/{tau_llm:5.2f} flip={flip_info['flip_client_ratio']:.2f} | "
                    f"Algo=#{active_algo_id:02d} {active_algo_name:<10} | "
                    f"ClientMeanAcc={c_mean_acc*100:5.2f}% (Global={g_acc*100:5.2f}%){ps_tag}{trig_tag}",
                    flush=True,
                )

            cld_elapsed = round(time.perf_counter() - t0, 1)
            cld_pre_switch = [
                round(float(cld_hist[ps["end_round"] - 1]["client_mean_acc"]), 6) for ps in phase_specs
            ]
            cld_mean_ps = round(float(np.mean(cld_pre_switch)), 6)
            contenders_out: dict[str, dict[str, Any]] = {
                claude_key_name: {
                    "algorithm": claude_key_name,
                    "group": f"Claude_Track{args.track}({selector.model})",
                    "pre_switch_accs": cld_pre_switch,
                    "mean_pre_switch_acc": cld_mean_ps,
                    "final_client_mean_acc": round(float(cld_hist[-1]["client_mean_acc"]), 6),
                    "final_global_test_acc": round(float(cld_hist[-1]["global_test_acc"]), 6),
                    "llm_calls": llm_calls,
                    "wiid_resets": wiid_resets,
                    "elapsed_sec": cld_elapsed,
                    "history": cld_hist,
                }
            }

            # 2) Run all fixed contenders across the exact same 3..4 phase sequence (parallel across T4 x2 when available!)
            phase_cfgs_list = [_make_phase_cfg(ps) for ps in phase_specs]
            if pool is not None:
                s2_tasks = [
                    {
                        "c_name": c_name,
                        "trial_seed": trial_seed,
                        "ds_name": ds_name,
                        "num_classes": num_classes,
                        "model_name": args.model,
                        "phase_specs": phase_specs,
                        "phase_cfgs": phase_cfgs_list,
                        "init_sd": init_sd,
                        "num_partitions": args.num_partitions,
                        "alpha": args.alpha,
                        "rounds_per_phase": args.rounds_per_phase,
                        "total_rounds": total_rounds,
                        "lr": args.lr,
                        "min_lr": args.min_lr,
                        "moon_mu": args.moon_mu,
                        "moon_temp": args.moon_temp,
                        "stratified_client_eval": bool(args.stratified_client_eval),
                    }
                    for c_name in fixed_contenders
                ]
                fut_map = {pool.submit(_run_s2_contender_task, tp): tp["c_name"] for tp in s2_tasks}
                done_c = 0
                for fut in concurrent.futures.as_completed(fut_map):
                    done_c += 1
                    res_c = fut.result()
                    canon_name = res_c["algorithm"]
                    print(
                        f"    [{done_c:2d}/{len(fixed_contenders):2d} @{res_c['gpu_device']}] {canon_name:<12} | "
                        f"MeanPreSwitch={res_c['mean_pre_switch_acc']*100:5.2f}% | "
                        f"PreSwitch={[round(x*100,1) for x in res_c['pre_switch_accs']]} | {res_c['elapsed_sec']:5.1f}s",
                        flush=True,
                    )
                    contenders_out[canon_name] = res_c
            else:
                for idx_c, c_name in enumerate(fixed_contenders, start=1):
                    set_global_seed(trial_seed)
                    canon_name, grp, strat, run_cfg, train_fn = _instantiate_contender(
                        c_name,
                        phase_cfgs_list[0],
                        model_cls=model_cls,
                        seed=trial_seed,
                        total_rounds=total_rounds,
                        moon_mu=args.moon_mu,
                        moon_temp=args.moon_temp,
                    )
                    grid = LocalFlowerGrid(args.num_partitions)
                    arrays = ArrayRecord({k: v.clone() for k, v in init_sd.items()})
                    node_states = {cid: RecordDict() for cid in range(args.num_partitions)}
                    TaskIdentity.run_id = 1
                    TaskIdentity.task_id = 1
                    hist_c: list[dict[str, Any]] = []
                    t0_c = time.perf_counter()

                    for rnd in range(1, total_rounds + 1):
                        ps = _phase_for_round(rnd)
                        cur_cfg = {**run_cfg, **_make_phase_cfg(ps)}
                        phase_local_rnd = ((rnd - 1) % args.rounds_per_phase) + 1
                        lr_start = args.lr if ps["phase"] == 1 else (args.lr * 0.6)
                        lr_t = _compute_cosine_lr(phase_local_rnd, args.rounds_per_phase, lr_start, args.min_lr)
                        arrays, m = _run_one_fl_round_with_strategy(
                            server_round=rnd,
                            strategy=strat,
                            train_fn=train_fn,
                            run_cfg=cur_cfg,
                            arrays=arrays,
                            lr=lr_t,
                            grid=grid,
                            node_states=node_states,
                        )
                        ev_m = model_cls()
                        ev_m.load_state_dict(arrays.to_torch_state_dict())
                        c_mean_acc, c_mean_loss, _ = evaluate_stratified_clients_mean_acc(
                            ev_m, phase_valloaders[ps["phase"]], device
                        )
                        g_loss, g_acc = test_model(ev_m, global_testloader, device)
                        hist_c.append(
                            {
                                "round": rnd,
                                "phase": ps["phase"],
                                "is_pre_switch_round": bool(rnd == ps["end_round"]),
                                "partition": ps["partition_name"],
                                "transform": ps["transform_name"],
                                "client_mean_acc": round(c_mean_acc, 4),
                                "global_test_acc": round(float(g_acc), 4),
                                "client_val_loss": round(c_mean_loss, 4),
                            }
                        )

                    el_c = round(time.perf_counter() - t0_c, 1)
                    ps_accs = [round(float(hist_c[ps["end_round"] - 1]["client_mean_acc"]), 6) for ps in phase_specs]
                    mps = round(float(np.mean(ps_accs)), 6)
                    print(
                        f"    [{idx_c:2d}/{len(fixed_contenders):2d}] {canon_name:<12} | "
                        f"MeanPreSwitch={mps*100:5.2f}% | PreSwitch={[round(x*100,1) for x in ps_accs]} | {el_c:5.1f}s",
                        flush=True,
                    )
                    contenders_out[canon_name] = {
                        "algorithm": canon_name,
                        "group": grp,
                        "pre_switch_accs": ps_accs,
                        "mean_pre_switch_acc": mps,
                        "final_client_mean_acc": round(float(hist_c[-1]["client_mean_acc"]), 6),
                        "final_global_test_acc": round(float(hist_c[-1]["global_test_acc"]), 6),
                        "elapsed_sec": el_c,
                        "history": hist_c,
                    }

            ranked = sorted(
                contenders_out.values(),
                key=lambda x: (-x["mean_pre_switch_acc"], -x["final_client_mean_acc"]),
            )
            cld_rank = next(i + 1 for i, x in enumerate(ranked) if x["algorithm"] == claude_key_name)
            best_fixed = next(x for x in ranked if x["algorithm"] != claude_key_name)

            tr_rec = {
                "trial_id": t_idx,
                "track": args.track,
                "trial_seed": trial_seed,
                "dataset_name": ds_name,
                "phases": phase_specs,
                "tau_llm": round(float(tau_llm), 4),
                "llm_calls": llm_calls,
                "wiid_reset_count": wiid_resets,
                "claude_pre_switch_accs": cld_pre_switch,
                "claude_mean_pre_switch_acc": cld_mean_ps,
                "best_fixed_name": best_fixed["algorithm"],
                "best_fixed_mean_pre_switch_acc": best_fixed["mean_pre_switch_acc"],
                "claude_rank": cld_rank,
                "num_contenders": len(ranked),
                "drift_events": drift_events,
                "contenders": contenders_out,
            }
            trial_records.append(tr_rec)
            print(
                f"  => TRIAL {t_idx} RESULT: {claude_key_name} MeanPreSwitch={cld_mean_ps*100:.2f}% "
                f"(Rank {cld_rank}/{len(ranked)}, LLM calls={llm_calls}/{total_rounds}, w_iid_resets={wiid_resets}) vs "
                f"BestFixed={best_fixed['algorithm']} ({best_fixed['mean_pre_switch_acc']*100:.2f}%)",
                flush=True,
            )

            payload = _summarize_scenario2(trial_records, args)
            res_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            _write_scenario2_csvs(summary_csv, drift_csv, trial_records)
            generate_all_scenario2_plots(payload, out_dir, tag)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    payload = _summarize_scenario2(trial_records, args)
    res_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_scenario2_csvs(summary_csv, drift_csv, trial_records)
    plot_paths = generate_all_scenario2_plots(payload, out_dir, tag)
    print(f"\n[TRACK {args.track} | SCENARIO 2 DONE] Saved -> {res_json}, {summary_csv}, {drift_csv} & {len(plot_paths)} plots in {out_dir / 'plots'}")
    return payload


def _summarize_scenario2(trials: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    if not trials:
        return {"config": vars(args), "summary": {}, "trials": []}
    algo_names = list(trials[0]["contenders"].keys())
    leaderboard = []
    for name in algo_names:
        mps_list = [t["contenders"][name]["mean_pre_switch_acc"] * 100.0 for t in trials if name in t["contenders"]]
        fin_list = [t["contenders"][name]["final_client_mean_acc"] * 100.0 for t in trials if name in t["contenders"]]
        leaderboard.append(
            {
                "algorithm": name,
                "group": trials[0]["contenders"][name]["group"],
                "avg_mean_pre_switch_acc_pct": round(float(np.mean(mps_list)), 2),
                "avg_final_client_acc_pct": round(float(np.mean(fin_list)), 2),
            }
        )
    leaderboard.sort(key=lambda r: (-r["avg_mean_pre_switch_acc_pct"], -r["avg_final_client_acc_pct"]))
    for i, row in enumerate(leaderboard, 1):
        row["rank"] = i
    return {
        "config": {
            "track": args.track,
            "dataset_name": args.dataset_name,
            "model": args.model,
            "seed": args.seed,
            "num_trials": args.num_trials,
            "phases_per_trial": args.phases_per_trial,
            "rounds_per_phase": args.rounds_per_phase,
            "retrieval_mode": args.retrieval_mode,
            "top_k_examples": args.top_k_examples,
            "stratified_client_eval": bool(args.stratified_client_eval),
            "cooldown": args.cooldown,
            "flip_client_ratio": args.flip_client_ratio,
            "loss_gate": bool(args.loss_gate) if int(args.track) == 1 else False,
            "loss_gate_scope": args.loss_gate_scope if int(args.track) == 1 else "disabled",
            "loss_gate_margin": float(args.loss_gate_margin) if int(args.track) == 1 else 0.0,
            "zero_leakage_prompt": True,
        },
        "summary": {
            "num_trials": len(trials),
            "avg_llm_calls_per_trial": round(float(np.mean([t["llm_calls"] for t in trials])), 2),
            "avg_wiid_resets_per_trial": round(float(np.mean([t["wiid_reset_count"] for t in trials])), 2),
            "leaderboard": leaderboard,
        },
        "trials": trials,
    }


def _write_scenario2_csvs(
    summary_csv: pathlib.Path,
    drift_csv: pathlib.Path,
    trials: list[dict[str, Any]],
) -> None:
    s_fields = [
        "trial_id",
        "track",
        "trial_seed",
        "phases",
        "llm_calls",
        "wiid_reset_count",
        "claude_mean_pre_switch_acc_pct",
        "best_fixed_name",
        "best_fixed_mean_pre_switch_acc_pct",
        "claude_rank",
    ]
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=s_fields)
        w.writeheader()
        for t in trials:
            ph_str = " -> ".join(f"{p['partition_name']}+{p['transform_name']}" for p in t["phases"])
            w.writerow(
                {
                    "trial_id": t["trial_id"],
                    "track": t["track"],
                    "trial_seed": t["trial_seed"],
                    "phases": ph_str,
                    "llm_calls": t["llm_calls"],
                    "wiid_reset_count": t["wiid_reset_count"],
                    "claude_mean_pre_switch_acc_pct": round(t["claude_mean_pre_switch_acc"] * 100.0, 2),
                    "best_fixed_name": t["best_fixed_name"],
                    "best_fixed_mean_pre_switch_acc_pct": round(t["best_fixed_mean_pre_switch_acc"] * 100.0, 2),
                    "claude_rank": t["claude_rank"],
                }
            )

    d_fields = [
        "trial_id",
        "track",
        "round",
        "phase",
        "is_pre_switch_round",
        "partition",
        "transform",
        "d_drift_lnca",
        "tau_llm",
        "flip_client_ratio",
        "flip_threshold_exceeded",
        "llm_called",
        "loss_gate_checked",
        "loss_gate_opened",
        "broadcast_model",
        "loss_global_pre",
        "loss_wiid_pre",
        "selected_algo_id",
        "selected_algo_name",
        "client_mean_acc",
        "global_test_acc",
    ]
    with drift_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=d_fields)
        w.writeheader()
        for t in trials:
            for ev in t.get("drift_events", []):
                w.writerow({k: ev.get(k, "") for k in d_fields})


def build_arg_parser(default_track: int = 2) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Zero-Leakage LLM FL Selector Two-Track Runner (L-NCA + L1)")
    p.add_argument("--track", type=int, choices=[1, 2], default=default_track, help="1=Dual-Threshold w_iid, 2=LLM-Gate Only")
    p.add_argument("--mode", choices=["self-check", "scenario1", "scenario2", "both"], default="self-check")
    p.add_argument("--claude-model", type=str, default=DEFAULT_CLAUDE_MODEL)
    p.add_argument("--claude-base-url", type=str, default=None)
    p.add_argument("--dataset", type=str, default=None)
    p.add_argument("--dataset-name", choices=list(SUPPORTED_DATASETS), default="cifar10")
    p.add_argument("--model", choices=sorted(MODEL_REGISTRY.keys()), default="resnet20")
    p.add_argument(
        "--retrieval-mode",
        choices=["lnca_l1", "lnca_l2", "lnca_acc_l1", "lnca_acc_l2", "knn"],
        default="lnca_l1",
    )
    p.add_argument("--top-k-examples", type=int, default=60)
    p.add_argument("--holdout-level", choices=["combo", "partition", "none"], default="combo")
    p.add_argument("--stratified-client-eval", action="store_true", default=True)
    p.add_argument("--no-stratified-client-eval", dest="stratified_client_eval", action="store_false")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--num-partitions", type=int, default=10)
    p.add_argument("--local-epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--min-lr", type=float, default=0.001)
    p.add_argument("--alpha", type=float, default=0.3)
    p.add_argument("--moon-mu", type=float, default=1.0)
    p.add_argument("--moon-temp", type=float, default=0.5)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--thinking-budget", type=int, default=None)
    p.add_argument("--min-interval-sec", type=float, default=1.0)
    p.add_argument("--cache-path", type=str, default=None)
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "results" / "llm_two_scenarios"))
    p.add_argument("--workers", type=str, default="auto", help="'auto' (=num GPUs on T4 x2) or int parallel workers")
    p.add_argument("--max-runtime-minutes", type=float, default=0.0, help="Graceful time budget stop (e.g. 660 on Kaggle)")
    p.add_argument("--offline", action="store_true")

    # Scenario 1 options (10..20 samples)
    p.add_argument("--combos", nargs="*", default=None, help="Explicit 'partition:transform' list (default 12 combos)")
    p.add_argument("--num-random-combos", type=int, default=0, help="If >0, randomly sample N combos (e.g. 10..20)")
    p.add_argument("--max-rounds", type=int, default=20)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--include-baselines", action="store_true", default=True)
    p.add_argument("--no-baselines", dest="include_baselines", action="store_false")

    # Scenario 2 options (5..10 trials x 3..4 phases)
    p.add_argument("--num-trials", type=int, default=5, help="Number of independent multi-phase trials (5..10)")
    p.add_argument("--phases-per-trial", type=int, default=3, help="Number of phases per trial (3..4)")
    p.add_argument("--rounds-per-phase", type=int, default=8)
    p.add_argument("--cooldown", type=int, default=3)
    p.add_argument("--drift-threshold", type=float, default=None, help="Override Threshold 1 (tau_llm)")
    p.add_argument("--flip-l1-thresh", type=float, default=1.25, help="Per-client L1 threshold for Threshold 2 (Track 1)")
    p.add_argument("--flip-client-ratio", type=float, default=0.40, help="Fraction of flipped clients for Threshold 2")
    p.add_argument("--loss-gate", action="store_true", default=True, help="Enable 1-pass train Loss Gate in Track 1")
    p.add_argument("--no-loss-gate", dest="loss_gate", action="store_false", help="Disable Loss Gate (raw tau_flip -> w_iid)")
    p.add_argument("--loss-gate-margin", type=float, default=0.0, help="Min (Loss_global - Loss_wiid) margin to open Loss Gate")
    p.add_argument(
        "--loss-gate-scope",
        choices=["flip_or_drift", "flip_only"],
        default="flip_or_drift",
        help="Run Loss Gate on any post-R1 drift/flip switch ('flip_or_drift') or only when tau_flip exceeds ('flip_only')",
    )
    p.add_argument("--wiid-rounds", type=int, default=5, help="Balanced IID pretraining rounds for w_iid (Track 1)")
    p.add_argument("--compare-all-12", action="store_true", default=True)
    p.add_argument("--fast-contenders", dest="compare_all_12", action="store_false")
    return p


def run_cli(default_track: int = 2) -> None:
    args = build_arg_parser(default_track=default_track).parse_args()
    if args.mode == "self-check":
        run_self_check(args)
    elif args.mode == "scenario1":
        run_scenario1(args)
    elif args.mode == "scenario2":
        run_scenario2(args)
    elif args.mode == "both":
        run_scenario1(args)
        run_scenario2(args)


if __name__ == "__main__":
    run_cli(default_track=2)
