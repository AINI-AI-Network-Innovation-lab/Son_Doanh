"""Runner for T4, T5, T6 server-geometry FL algorithms aligned to T1-T2-T3 seeds for 12-algo comparison."""

from __future__ import annotations

import collections
import json
import logging
import multiprocessing as mp
import os
import pathlib
import queue
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import torch
from flwr.app import ArrayRecord, ConfigRecord, Message
from flwr.supercore.task_identity import TaskIdentity

from common.dynamic_data import load_base_cifar10_train
from common.models import get_model_class
from common.training import get_device
from llm_selector.algo_catalog import (
    ALGO_CATALOG,
    ALL12_CATALOG,
    DEFAULT_10_SEEDS,
    T456_CATALOG,
    AlgoEntry,
    build_55_combos,
    get_algo_index_map,
    instantiate_strategy,
)
from llm_selector.fast_ops import fast_eval_packed_clients, fast_train_ce
from llm_selector.merger import load_jsonl_samples
from llm_selector.prep_runner import (
    _append_jsonl_fsync,
    _atomic_write_json,
    _bind_live_tensors,
    _copy_state_lists,
    _GracefulDeadlineStop,
    _make_reply,
    _migrate_and_index_partials,
    _pack_validation_set,
    _PrepSimulationGrid,
    _round_lr,
    _run_single_algorithm,
    _set_seed,
    resolve_num_workers,
)
from llm_selector.signal_extractor import (
    ClientComboData,
    build_combo_client_data,
    run_round1_and_extract_signals,
)

logging.getLogger("flwr").setLevel(logging.WARNING)


def discover_jsonl_files(path_or_dir: str | pathlib.Path | None) -> list[pathlib.Path]:
    """Resolve a `.jsonl` file or directory of `.jsonl` files into an ordered file list."""
    if path_or_dir is None:
        return []
    p = pathlib.Path(path_or_dir)
    if p.is_file():
        return [p]
    if p.is_dir():
        return sorted(f for f in p.glob("*.jsonl") if f.is_file())
    return []


def load_t123_lookup(paths: list[pathlib.Path]) -> dict[str, dict[str, Any]]:
    """Index existing 6-algorithm T1-T2-T3 records by `sample_key`."""
    lookup: dict[str, dict[str, Any]] = {}
    for s in load_jsonl_samples(paths):
        a_mean = s.get("A_mean", [])
        if "sample_key" in s and len(a_mean) == len(ALGO_CATALOG):
            lookup[str(s["sample_key"])] = s
    return lookup


def _run_round1_plain_sgd(
    model_cls: type[torch.nn.Module],
    initial_sd: dict[str, torch.Tensor],
    clients: list[ClientComboData],
    local_epochs: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run Round 1 client SGD with exact same RNG seeds as `run_round1_and_extract_signals`."""
    work_model = model_cls().to(device)
    round1_records: list[dict[str, Any]] = []
    for c in clients:
        work_model.load_state_dict(initial_sd)
        torch.manual_seed(int(seed) * 1000 + c.cid)
        loss_k = fast_train_ce(
            model=work_model,
            trainloader=c.trainloader,
            epochs=local_epochs,
            lr=lr,
            device=device,
            weight_decay=weight_decay,
        )
        sd_cpu = {k: v.detach().cpu().clone() for k, v in work_model.state_dict().items()}
        round1_records.append(
            {
                "cid": c.cid,
                "state_dict": sd_cpu,
                "metrics": {
                    "train_loss": float(loss_k),
                    "num-examples": int(c.num_train),
                },
            }
        )
    client_meta = {
        "client_num_examples": [int(c.num_train) for c in clients],
        "client_label_counts": [list(c.label_counts) for c in clients],
    }
    return round1_records, client_meta


def _run_single_t456_algorithm(
    entry: AlgoEntry,
    local_model: torch.nn.Module,
    eval_model: torch.nn.Module,
    initial_sd: dict[str, torch.Tensor],
    clients: list[ClientComboData],
    round1_by_cid: dict[int, dict[str, Any]],
    packed_val: tuple[torch.Tensor, torch.Tensor, list[tuple[int, int]]],
    seed: int,
    max_rounds: int,
    patience: int,
    local_epochs: int,
    base_lr: float,
    min_lr: float,
    lr_schedule: str,
    weight_decay: float,
    fraction_train: float,
    device: torch.device,
) -> dict[str, Any]:
    """Run one T4/T5/T6 server-geometry strategy verbatim across up to `max_rounds` with `patience`."""
    num_clients = len(clients)
    grid = _PrepSimulationGrid(num_clients)
    strategy, _ = instantiate_strategy(
        entry, seed=seed, fraction_train=fraction_train, fraction_evaluate=1.0
    )

    TaskIdentity.run_id = 1
    TaskIdentity.task_id = 1
    float_keys, local_floats, int_keys, local_ints = _bind_live_tensors(local_model)
    _, eval_floats, _, eval_ints = _bind_live_tensors(eval_model)
    cur_arrays = ArrayRecord({k: v.clone() for k, v in initial_sd.items()})
    packed_val_imgs, packed_val_lbls, val_slices = packed_val

    best_mean_acc = -1.0
    best_client_accs: list[float] = [0.0] * num_clients
    best_round = 1
    no_improve = 0
    final_client_accs: list[float] = [0.0] * num_clients
    final_mean_acc = 0.0
    stopped_round = max_rounds

    for srv_round in range(1, max_rounds + 1):
        cur_lr = _round_lr(srv_round, max_rounds, base_lr=base_lr, min_lr=min_lr, schedule=lr_schedule)
        TaskIdentity.node_id = 0
        cfg = ConfigRecord({"lr": cur_lr, "server-round": srv_round})
        req_msgs = list(strategy.configure_train(srv_round, cur_arrays, cfg, grid))

        replies: list[Message] = []
        if srv_round == 1:
            for req in req_msgs:
                cid = int(req.metadata.dst_node_id)
                r1 = round1_by_cid[cid]
                replies.append(
                    _make_reply(
                        req,
                        cid,
                        r1["state_dict"],
                        {
                            "train_loss": float(r1["metrics"]["train_loss"]),
                            "num-examples": int(r1["metrics"]["num-examples"]),
                        },
                    )
                )
        else:
            global_sd_cpu = cur_arrays.to_torch_state_dict()
            global_gpu_floats = [global_sd_cpu[k].to(device=device) for k in float_keys]
            global_gpu_ints = [global_sd_cpu[k].to(device=device) for k in int_keys]

            for req in req_msgs:
                cid = int(req.metadata.dst_node_id)
                c = clients[cid]
                _copy_state_lists(local_floats, global_gpu_floats, local_ints, global_gpu_ints)
                torch.manual_seed(int(seed) * 10000 + srv_round * 100 + cid)
                loss_k = fast_train_ce(
                    model=local_model,
                    trainloader=c.trainloader,
                    epochs=local_epochs,
                    lr=cur_lr,
                    device=device,
                    weight_decay=weight_decay,
                )
                sd_cpu: dict[str, torch.Tensor] = {}
                for k, t in zip(float_keys, local_floats):
                    sd_cpu[k] = t.detach().cpu()
                for k, t in zip(int_keys, local_ints):
                    sd_cpu[k] = t.detach().cpu()
                replies.append(
                    _make_reply(
                        req,
                        cid,
                        sd_cpu,
                        {"train_loss": float(loss_k), "num-examples": int(c.num_train)},
                    )
                )

        TaskIdentity.node_id = 0
        agg_arrays, _ = strategy.aggregate_train(srv_round, replies)
        if agg_arrays is None:
            raise RuntimeError(f"{entry.name} returned None ArrayRecord at round {srv_round}")
        cur_arrays = agg_arrays

        agg_sd_cpu = cur_arrays.to_torch_state_dict()
        agg_gpu_floats = [agg_sd_cpu[k].to(device=device) for k in float_keys]
        agg_gpu_ints = [agg_sd_cpu[k].to(device=device) for k in int_keys]
        _copy_state_lists(eval_floats, agg_gpu_floats, eval_ints, agg_gpu_ints)

        client_accs, mean_acc = fast_eval_packed_clients(
            eval_model, packed_val_imgs, packed_val_lbls, val_slices, device
        )
        final_client_accs = client_accs
        final_mean_acc = mean_acc
        stopped_round = srv_round

        if mean_acc > best_mean_acc + 1e-6:
            best_mean_acc = mean_acc
            best_client_accs = list(client_accs)
            best_round = srv_round
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    return {
        "algo_id": entry.algo_id,
        "algo_name": entry.name,
        "mean_acc": round(best_mean_acc, 6),
        "client_accs": best_client_accs,
        "best_round": int(best_round),
        "stopped_round": int(stopped_round),
        "final_mean_acc": round(final_mean_acc, 6),
        "final_client_accs": final_client_accs,
    }


def _combine_t123_and_t456_record(
    base_meta: dict[str, Any],
    a_t123: list[float] | None,
    a_t123_per_client: list[list[float]] | None,
    stopped_t123: list[int] | None,
    best_rounds_t123: list[int] | None,
    y_t123: list[list[float]] | None,
    t456_results: list[dict[str, Any]],
    elapsed_sec: float,
) -> dict[str, Any]:
    """Assemble unified sample output with full 12-algorithm accuracy vector when T1-T3 is present."""
    a_t456 = [round(float(r["mean_acc"]), 6) for r in t456_results]
    a_t456_per_client = [r["client_accs"] for r in t456_results]
    stopped_t456 = [int(r["stopped_round"]) for r in t456_results]
    best_rounds_t456 = [int(r["best_round"]) for r in t456_results]

    best_456_pos = int(np.argmax(a_t456))
    best_456_entry = T456_CATALOG[best_456_pos]

    if a_t123 is not None and len(a_t123) == len(ALGO_CATALOG):
        a_all12 = [round(float(x), 6) for x in a_t123] + a_t456
        best_12_pos = int(np.argmax(a_all12))
        best_12_entry = ALL12_CATALOG[best_12_pos]
        best_123_pos = int(np.argmax(a_t123))
        best_123_entry = ALGO_CATALOG[best_123_pos]

        per_client_all12: list[list[float]] | None = None
        best_per_client_ids: list[int] = []
        if a_t123_per_client is not None and len(a_t123_per_client) == len(ALGO_CATALOG):
            per_client_all12 = list(a_t123_per_client) + a_t456_per_client
            num_clients = int(base_meta["num_clients"])
            for cid in range(num_clients):
                col = [per_client_all12[m][cid] for m in range(len(ALL12_CATALOG))]
                best_per_client_ids.append(int(ALL12_CATALOG[int(np.argmax(col))].algo_id))

        record: dict[str, Any] = {
            **base_meta,
            "algo_index_map": get_algo_index_map(ALL12_CATALOG),
            "A_mean": a_all12,
            "A_t123": [round(float(x), 6) for x in a_t123],
            "A_t456": a_t456,
            "best_algo_id": int(best_12_entry.algo_id),
            "best_algo_name": best_12_entry.name,
            "best_t123_algo_id": int(best_123_entry.algo_id),
            "best_t123_algo_name": best_123_entry.name,
            "best_t456_algo_id": int(best_456_entry.algo_id),
            "best_t456_algo_name": best_456_entry.name,
            "stopped_rounds_t456": stopped_t456,
            "best_rounds_t456": best_rounds_t456,
            "elapsed_sec": elapsed_sec,
        }
        if y_t123 is not None:
            record["Y_t123"] = y_t123
        if per_client_all12 is not None:
            record["A_per_client"] = per_client_all12
            record["best_algo_per_client"] = best_per_client_ids
        if stopped_t123 is not None:
            record["stopped_rounds"] = [int(x) for x in stopped_t123] + stopped_t456
        if best_rounds_t123 is not None:
            record["best_rounds"] = [int(x) for x in best_rounds_t123] + best_rounds_t456
        return record

    return {
        **base_meta,
        "algo_index_map": get_algo_index_map(T456_CATALOG),
        "A_mean": a_t456,
        "A_t456": a_t456,
        "A_t456_per_client": a_t456_per_client,
        "best_algo_id": int(best_456_entry.algo_id),
        "best_algo_name": best_456_entry.name,
        "best_t456_algo_id": int(best_456_entry.algo_id),
        "best_t456_algo_name": best_456_entry.name,
        "stopped_rounds_t456": stopped_t456,
        "best_rounds_t456": best_rounds_t456,
        "elapsed_sec": elapsed_sec,
    }


def generate_t456_or_all12_sample(
    combo_id: int,
    partition_name: str,
    transform_name: str,
    seed: int,
    model_name: str = "resnet20",
    num_partitions: int = 10,
    max_rounds: int = 30,
    patience: int = 5,
    local_epochs: int = 3,
    batch_size: int = 256,
    base_lr: float = 0.05,
    min_lr: float = 0.001,
    lr_schedule: str = "cosine",
    weight_decay: float = 5e-4,
    alpha: float = 0.3,
    augment: bool = False,
    fraction_train: float = 1.0,
    subsample_ratio: float = 1.0,
    t123_record: dict[str, Any] | None = None,
    run_missing_t123: bool = True,
    partial_ckpt_path: pathlib.Path | None = None,
    sample_label: str = "",
    verbose_algos: bool = True,
    deadline_epoch: float | None = None,
) -> dict[str, Any]:
    """Run T4-T5-T6 (and T1-T2-T3 only if missing and `run_missing_t123=True`) with exact original seed."""
    t0 = time.perf_counter()
    sample_key = f"{partition_name}__{transform_name}__seed{seed}"
    device = get_device()
    _set_seed(seed)

    need_t123 = (t123_record is None) and bool(run_missing_t123)
    target_entries: list[AlgoEntry] = list(ALL12_CATALOG) if need_t123 else list(T456_CATALOG)

    clients = build_combo_client_data(
        partition_name=partition_name,
        transform_name=transform_name,
        seed=seed,
        num_partitions=num_partitions,
        batch_size=batch_size,
        alpha=alpha,
        augment=augment,
        subsample_ratio=subsample_ratio,
        device=device,
    )
    model_cls = get_model_class(model_name)
    partial_meta_path = (
        partial_ckpt_path.with_suffix(".algos.json") if partial_ckpt_path is not None else None
    )

    restored = None
    if partial_ckpt_path is not None and partial_ckpt_path.is_file():
        try:
            cand = torch.load(partial_ckpt_path, map_location="cpu", weights_only=False)
            if isinstance(cand, dict) and cand.get("sample_key") == sample_key and cand.get("model_name") == model_name:
                restored = cand
        except Exception:
            restored = None

    if restored is not None and (not need_t123 or restored.get("Y_full") is not None):
        initial_sd = restored["initial_sd"]
        Y_full = restored.get("Y_full")
        round1_records = restored["round1_records"]
        client_meta = restored["client_meta"]
        done_algos: dict[int, dict[str, Any]] = dict(restored.get("algo_results_by_id", {}))
        elapsed_prev = float(restored.get("elapsed_sec", 0.0))
        if partial_meta_path is not None and partial_meta_path.is_file():
            try:
                meta_obj = json.loads(partial_meta_path.read_text(encoding="utf-8"))
                if meta_obj.get("sample_key") == sample_key:
                    for k_str, val in meta_obj.get("algo_results_by_id", {}).items():
                        done_algos[int(k_str)] = val
                    elapsed_prev = float(meta_obj.get("elapsed_sec", elapsed_prev))
            except Exception:
                pass
        print(
            f"  [RESUME T456] {sample_key}: restored Round 1 + {len(done_algos)}/{len(target_entries)} algorithms",
            flush=True,
        )
    else:
        t_r1 = time.perf_counter()
        _set_seed(seed)
        initial_sd = {k: v.detach().cpu().clone() for k, v in model_cls().state_dict().items()}
        if need_t123:
            Y_full, round1_records, client_meta = run_round1_and_extract_signals(
                model_cls=model_cls,
                initial_sd=initial_sd,
                clients=clients,
                local_epochs=local_epochs,
                lr=base_lr,
                weight_decay=weight_decay,
                device=device,
                seed=seed,
            )
        else:
            Y_full = t123_record.get("Y") if t123_record is not None else None
            round1_records, client_meta = _run_round1_plain_sgd(
                model_cls=model_cls,
                initial_sd=initial_sd,
                clients=clients,
                local_epochs=local_epochs,
                lr=base_lr,
                weight_decay=weight_decay,
                device=device,
                seed=seed,
            )
        done_algos = {}
        elapsed_prev = 0.0
        if verbose_algos:
            prefix = f"[{sample_label}] " if sample_label else ""
            tag = "Round 1 + Y(T123)" if need_t123 else "Round 1 plain SGD (exact seed match)"
            print(f"  {prefix}{tag} completed in {time.perf_counter() - t_r1:.1f}s", flush=True)

        if partial_ckpt_path is not None:
            partial_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "sample_key": sample_key,
                    "model_name": model_name,
                    "initial_sd": initial_sd,
                    "Y_full": Y_full,
                    "round1_records": round1_records,
                    "client_meta": client_meta,
                    "algo_results_by_id": {},
                    "elapsed_sec": 0.0,
                },
                partial_ckpt_path,
            )
            if partial_meta_path is not None and partial_meta_path.exists():
                partial_meta_path.unlink()

    local_model = model_cls().to(device)
    eval_model = model_cls().to(device)
    packed_val = _pack_validation_set(clients, device)
    round1_by_cid = {int(r["cid"]): r for r in round1_records}

    # Pre-build GPU tensors only if we also need to run T1-T3 entries
    float_keys, local_floats, int_keys, _ = _bind_live_tensors(local_model)
    initial_floats = [initial_sd[k].to(device=device) for k in float_keys] if need_t123 else []
    initial_ints = [initial_sd[k].to(device=device) for k in int_keys] if need_t123 else []
    r1_floats_by_cid = (
        {int(r["cid"]): [r["state_dict"][k].to(device=device) for k in float_keys] for r in round1_records}
        if need_t123
        else {}
    )
    r1_ints_by_cid = (
        {int(r["cid"]): [r["state_dict"][k].to(device=device) for k in int_keys] for r in round1_records}
        if need_t123
        else {}
    )
    r1_metrics_by_cid = {int(r["cid"]): r["metrics"] for r in round1_records} if need_t123 else {}
    slot_floats_pool = (
        [[torch.empty_like(t) for t in local_floats] for _ in range(num_partitions)]
        if need_t123
        else []
    )
    acc_floats_buf = [torch.zeros_like(t, dtype=torch.float32) for t in local_floats] if need_t123 else []

    t123_run_results: list[dict[str, Any]] = []
    t456_run_results: list[dict[str, Any]] = []

    for pos, entry in enumerate(target_entries, start=1):
        if entry.algo_id in done_algos:
            res = done_algos[entry.algo_id]
        else:
            if deadline_epoch is not None and time.time() >= deadline_epoch:
                raise _GracefulDeadlineStop(
                    f"Reached max-runtime deadline at {sample_key} ({len(done_algos)}/{len(target_entries)} algos saved)"
                )
            t_alg = time.perf_counter()
            if entry.algo_id <= 6:
                res = _run_single_algorithm(
                    entry=entry,
                    local_model=local_model,
                    eval_model=eval_model,
                    initial_floats=initial_floats,
                    initial_ints=initial_ints,
                    clients=clients,
                    r1_floats_by_cid=r1_floats_by_cid,
                    r1_ints_by_cid=r1_ints_by_cid,
                    r1_metrics_by_cid=r1_metrics_by_cid,
                    packed_val=packed_val,
                    slot_floats_pool=slot_floats_pool,
                    acc_floats_buf=acc_floats_buf,
                    seed=seed,
                    max_rounds=max_rounds,
                    patience=patience,
                    local_epochs=local_epochs,
                    base_lr=base_lr,
                    min_lr=min_lr,
                    lr_schedule=lr_schedule,
                    weight_decay=weight_decay,
                    fraction_train=fraction_train,
                    device=device,
                )
            else:
                res = _run_single_t456_algorithm(
                    entry=entry,
                    local_model=local_model,
                    eval_model=eval_model,
                    initial_sd=initial_sd,
                    clients=clients,
                    round1_by_cid=round1_by_cid,
                    packed_val=packed_val,
                    seed=seed,
                    max_rounds=max_rounds,
                    patience=patience,
                    local_epochs=local_epochs,
                    base_lr=base_lr,
                    min_lr=min_lr,
                    lr_schedule=lr_schedule,
                    weight_decay=weight_decay,
                    fraction_train=fraction_train,
                    device=device,
                )
            alg_sec = time.perf_counter() - t_alg
            done_algos[entry.algo_id] = res

            if verbose_algos:
                prefix = f"[{sample_label} | " if sample_label else "["
                print(
                    f"  -> {prefix}Algo {pos:02d}/{len(target_entries):02d}] {entry.name:<10s} | "
                    f"mean_acc={res['mean_acc'] * 100:5.2f}% "
                    f"(best_r={res['best_round']:02d}, stop_r={res['stopped_round']:02d}) | {alg_sec:.1f}s",
                    flush=True,
                )

            if partial_meta_path is not None:
                _atomic_write_json(
                    partial_meta_path,
                    {
                        "sample_key": sample_key,
                        "algo_results_by_id": {str(k): v for k, v in done_algos.items()},
                        "elapsed_sec": round(elapsed_prev + (time.perf_counter() - t0), 2),
                    },
                )

        if entry.algo_id <= 6:
            t123_run_results.append(res)
        else:
            t456_run_results.append(res)

    if t123_record is not None:
        a_t123 = list(t123_record["A_mean"])
        a_t123_pc = t123_record.get("A_per_client")
        stop_t123 = t123_record.get("stopped_rounds")
        best_r_t123 = t123_record.get("best_rounds")
        y_t123 = t123_record.get("Y")
    elif need_t123 and len(t123_run_results) == len(ALGO_CATALOG):
        a_t123 = [r["mean_acc"] for r in t123_run_results]
        a_t123_pc = [r["client_accs"] for r in t123_run_results]
        stop_t123 = [r["stopped_round"] for r in t123_run_results]
        best_r_t123 = [r["best_round"] for r in t123_run_results]
        y_t123 = Y_full
    else:
        a_t123 = None
        a_t123_pc = None
        stop_t123 = None
        best_r_t123 = None
        y_t123 = None

    base_meta = {
        "sample_key": sample_key,
        "combo_id": int(combo_id),
        "partition_name": partition_name,
        "transform_name": transform_name,
        "seed": int(seed),
        "num_clients": int(num_partitions),
        "model_name": model_name,
        "patience": int(patience),
        "max_rounds": int(max_rounds),
        **client_meta,
    }
    elapsed = round(elapsed_prev + (time.perf_counter() - t0), 2)
    return _combine_t123_and_t456_record(
        base_meta=base_meta,
        a_t123=a_t123,
        a_t123_per_client=a_t123_pc,
        stopped_t123=stop_t123,
        best_rounds_t123=best_r_t123,
        y_t123=y_t123,
        t456_results=t456_run_results,
        elapsed_sec=elapsed,
    )


def _t456_worker_loop(
    worker_id: int,
    first_task: dict[str, Any] | None,
    task_q: mp.Queue,
    result_q: mp.Queue,
    ckpt_root_str: str,
    stem: str,
    cfg: dict[str, Any],
) -> None:
    """Spawned GPU worker for T4-T5-T6 / All-12 comparison."""
    logging.getLogger("flwr").setLevel(logging.WARNING)
    if torch.cuda.is_available() and int(cfg["num_workers"]) > 1:
        torch.set_num_threads(1)
    else:
        torch.set_num_threads(max(1, (os.cpu_count() or 4) // max(1, int(cfg["num_workers"]))))

    ckpt_root = pathlib.Path(ckpt_root_str)
    deadline_epoch = cfg.get("deadline_epoch")
    t123_lookup = load_t123_lookup([pathlib.Path(p) for p in cfg.get("t123_files", [])])

    try:
        next_task = first_task
        while True:
            if deadline_epoch is not None and time.time() >= float(deadline_epoch):
                break
            if next_task is not None:
                task = next_task
                next_task = None
            else:
                try:
                    task = task_q.get_nowait()
                except queue.Empty:
                    break
            if task is None:
                break

            s_key = task["sample_key"]
            p_ckpt = ckpt_root / f"{stem}_partial__{s_key}.pt"
            p_meta = p_ckpt.with_suffix(".algos.json")
            gpu_tag = f"@GPU{cfg.get('assigned_gpu', 0)}" if int(cfg.get("num_gpus", 1)) >= 2 else ""

            try:
                sample = generate_t456_or_all12_sample(
                    combo_id=task["combo_id"],
                    partition_name=task["partition_name"],
                    transform_name=task["transform_name"],
                    seed=task["seed"],
                    model_name=cfg["model_name"],
                    num_partitions=cfg["num_partitions"],
                    max_rounds=cfg["max_rounds"],
                    patience=cfg["patience"],
                    local_epochs=cfg["local_epochs"],
                    batch_size=cfg["batch_size"],
                    base_lr=cfg["base_lr"],
                    min_lr=cfg["min_lr"],
                    lr_schedule=cfg["lr_schedule"],
                    weight_decay=cfg["weight_decay"],
                    alpha=cfg["alpha"],
                    augment=cfg["augment"],
                    fraction_train=cfg["fraction_train"],
                    subsample_ratio=cfg["subsample_ratio"],
                    t123_record=t123_lookup.get(s_key),
                    run_missing_t123=bool(cfg["run_missing_t123"]),
                    partial_ckpt_path=p_ckpt,
                    sample_label=f"W{worker_id}{gpu_tag} #{task['task_num']}/{cfg['total_target']}",
                    verbose_algos=True,
                    deadline_epoch=deadline_epoch,
                )
                p_ckpt.unlink(missing_ok=True)
                p_meta.unlink(missing_ok=True)
                result_q.put({"ok": True, "worker_id": worker_id, "sample": sample})
            except _GracefulDeadlineStop as stop_exc:
                print(f"  [W{worker_id}{gpu_tag} PAUSE] {stop_exc}", flush=True)
                break
            except Exception as exc:
                result_q.put(
                    {
                        "ok": False,
                        "worker_id": worker_id,
                        "sample_key": s_key,
                        "error": repr(exc),
                    }
                )
                break
    finally:
        result_q.put({"worker_done": True, "worker_id": worker_id})


def _load_completed_t456_keys(jsonl_path: pathlib.Path, require_all12: bool) -> set[str]:
    if not jsonl_path.is_file():
        return set()
    min_len = len(ALL12_CATALOG) if require_all12 else len(T456_CATALOG)
    done: set[str] = set()
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if "sample_key" in obj and len(obj.get("A_mean", [])) >= min_len and "A_t456" in obj:
                    done.add(str(obj["sample_key"]))
            except json.JSONDecodeError:
                continue
    return done


def run_t456_grid(
    output_jsonl: pathlib.Path,
    t123_files: list[pathlib.Path] | None = None,
    run_missing_t123: bool = True,
    checkpoint_dir: pathlib.Path | None = None,
    session_id: int | None = None,
    combo_start: int | None = None,
    combo_end: int | None = None,
    seeds: list[int] | None = None,
    model_name: str = "resnet20",
    num_partitions: int = 10,
    max_rounds: int = 30,
    patience: int = 5,
    local_epochs: int = 3,
    batch_size: int = 256,
    base_lr: float = 0.05,
    min_lr: float = 0.001,
    lr_schedule: str = "cosine",
    weight_decay: float = 5e-4,
    alpha: float = 0.3,
    augment: bool = False,
    fraction_train: float = 1.0,
    subsample_ratio: float = 1.0,
    resume: bool = True,
    num_workers: str | int | None = "auto",
    max_runtime_minutes: float | None = None,
) -> list[dict[str, Any]]:
    """Run T4-T5-T6 across target combos/seeds and output 12-algorithm accuracy vectors `[A_1..A_12]`."""
    all_combos = build_55_combos()
    if session_id is not None:
        if not (1 <= session_id <= 5):
            raise ValueError(f"session_id must be in 1..5, got {session_id}")
        combos = [c for c in all_combos if c["session_id"] == session_id]
    elif combo_start is not None or combo_end is not None:
        lo = 0 if combo_start is None else max(0, int(combo_start))
        hi = len(all_combos) if combo_end is None else min(len(all_combos), int(combo_end))
        combos = all_combos[lo:hi]
    else:
        combos = all_combos

    seed_list = seeds if seeds is not None else list(DEFAULT_10_SEEDS)
    t123_paths = list(t123_files) if t123_files else []
    t123_lookup = load_t123_lookup(t123_paths)

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    ckpt_root = checkpoint_dir if checkpoint_dir is not None else (output_jsonl.parent / "checkpoints_t456")
    ckpt_root.mkdir(parents=True, exist_ok=True)
    stem = output_jsonl.stem
    progress_json_path = ckpt_root / f"{stem}_progress.json"

    if not resume:
        for old_p in ckpt_root.glob(f"{stem}*_partial*"):
            old_p.unlink()

    completed = _load_completed_t456_keys(output_jsonl, require_all12=bool(run_missing_t123)) if resume else set()
    partial_counts = _migrate_and_index_partials(ckpt_root, stem, completed) if resume else {}
    total_target = len(combos) * len(seed_list)

    pending_tasks: list[dict[str, Any]] = []
    already_in_grid = 0
    matched_t123 = 0
    t_idx = 0
    for c in combos:
        for sd in seed_list:
            t_idx += 1
            s_key = f"{c['partition_name']}__{c['transform_name']}__seed{sd}"
            if s_key in t123_lookup:
                matched_t123 += 1
            if s_key in completed:
                already_in_grid += 1
            else:
                pending_tasks.append(
                    {
                        "task_num": t_idx,
                        "sample_key": s_key,
                        "combo_id": c["combo_id"],
                        "partition_name": c["partition_name"],
                        "transform_name": c["transform_name"],
                        "seed": sd,
                    }
                )

    if partial_counts:
        pending_tasks.sort(
            key=lambda t: (
                0 if t["sample_key"] in partial_counts else 1,
                -partial_counts.get(t["sample_key"], 0),
                t["task_num"],
            )
        )

    workers = min(resolve_num_workers(num_workers), max(1, len(pending_tasks)))
    print(
        f"[T456 CHECKPOINT] Completed: {already_in_grid}/{total_target} | "
        f"reused_T123={matched_t123}/{total_target} | in_flight_partials={len(partial_counts)} | "
        f"pending={len(pending_tasks)} | parallel_gpu_workers={workers}",
        flush=True,
    )

    if not pending_tasks:
        return []

    load_base_cifar10_train()
    written: list[dict[str, Any]] = []
    done_so_far = already_in_grid
    t_grid_start = time.perf_counter()
    deadline_epoch = (
        time.time() + float(max_runtime_minutes) * 60.0
        if (max_runtime_minutes is not None and float(max_runtime_minutes) > 0)
        else None
    )

    if workers <= 1:
        for task in pending_tasks:
            if deadline_epoch is not None and time.time() >= deadline_epoch:
                break
            s_key = task["sample_key"]
            task_ckpt = ckpt_root / f"{stem}_partial__{s_key}.pt"
            task_meta = task_ckpt.with_suffix(".algos.json")
            try:
                sample = generate_t456_or_all12_sample(
                    combo_id=task["combo_id"],
                    partition_name=task["partition_name"],
                    transform_name=task["transform_name"],
                    seed=task["seed"],
                    model_name=model_name,
                    num_partitions=num_partitions,
                    max_rounds=max_rounds,
                    patience=patience,
                    local_epochs=local_epochs,
                    batch_size=batch_size,
                    base_lr=base_lr,
                    min_lr=min_lr,
                    lr_schedule=lr_schedule,
                    weight_decay=weight_decay,
                    alpha=alpha,
                    augment=augment,
                    fraction_train=fraction_train,
                    subsample_ratio=subsample_ratio,
                    t123_record=t123_lookup.get(s_key),
                    run_missing_t123=run_missing_t123,
                    partial_ckpt_path=task_ckpt,
                    sample_label=f"Sample {done_so_far + 1}/{total_target}",
                    deadline_epoch=deadline_epoch,
                )
            except _GracefulDeadlineStop as stop_exc:
                print(f"  [PAUSE] {stop_exc}", flush=True)
                break

            _append_jsonl_fsync(output_jsonl, sample)
            task_ckpt.unlink(missing_ok=True)
            task_meta.unlink(missing_ok=True)
            written.append(sample)
            done_so_far += 1
            eff = (time.perf_counter() - t_grid_start) / max(1, len(written))
            eta_min = ((total_target - done_so_far) * eff) / 60.0
            _atomic_write_json(
                progress_json_path,
                {
                    "session_id": session_id,
                    "completed_samples": done_so_far,
                    "total_samples": total_target,
                    "eta_minutes": round(eta_min, 2),
                    "last_winner": f"#{sample['best_algo_id']} {sample['best_algo_name']}",
                    "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                },
            )
            vec_str = ", ".join(f"{a * 100:.1f}%" for a in sample["A_mean"])
            print(
                f"[{done_so_far:3d}/{total_target} | ETA {eta_min:5.1f}m] {s_key} | "
                f"winner=#{sample['best_algo_id']} {sample['best_algo_name']} | "
                f"A({len(sample['A_mean'])})=[{vec_str}]",
                flush=True,
            )
    else:
        ctx = mp.get_context("spawn")
        task_q = ctx.Queue()
        result_q = ctx.Queue()
        first_tasks = [pending_tasks[w] if w < len(pending_tasks) else None for w in range(workers)]
        for task in pending_tasks[workers:]:
            task_q.put(task)
        for _ in range(workers):
            task_q.put(None)

        worker_cfg = {
            "num_workers": workers,
            "total_target": total_target,
            "model_name": model_name,
            "num_partitions": num_partitions,
            "max_rounds": max_rounds,
            "patience": patience,
            "local_epochs": local_epochs,
            "batch_size": batch_size,
            "base_lr": base_lr,
            "min_lr": min_lr,
            "lr_schedule": lr_schedule,
            "weight_decay": weight_decay,
            "alpha": alpha,
            "augment": augment,
            "fraction_train": fraction_train,
            "subsample_ratio": subsample_ratio,
            "t123_files": [str(p) for p in t123_paths],
            "run_missing_t123": bool(run_missing_t123),
            "deadline_epoch": deadline_epoch,
        }

        n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        multi_mps_pipes = [
            p.strip() for p in os.environ.get("FL_MULTI_GPU_MPS_PIPES", "").split(",") if p.strip()
        ]
        orig_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
        gpu_tokens = (
            [t.strip() for t in orig_vis.split(",") if t.strip()]
            if orig_vis
            else [str(i) for i in range(max(1, n_gpus))]
        )
        orig_mps_pipe = os.environ.get("CUDA_MPS_PIPE_DIRECTORY")

        procs: list[mp.Process] = []
        try:
            for wid in range(workers):
                assigned_gpu = (wid % n_gpus) if n_gpus >= 2 else 0
                if n_gpus >= 2:
                    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_tokens[assigned_gpu]
                    if len(multi_mps_pipes) == n_gpus:
                        os.environ["CUDA_MPS_PIPE_DIRECTORY"] = multi_mps_pipes[assigned_gpu]
                    else:
                        os.environ.pop("CUDA_MPS_PIPE_DIRECTORY", None)
                w_cfg = dict(worker_cfg)
                w_cfg["assigned_gpu"] = assigned_gpu
                w_cfg["num_gpus"] = max(1, n_gpus)
                p = ctx.Process(
                    target=_t456_worker_loop,
                    args=(wid, first_tasks[wid], task_q, result_q, str(ckpt_root), stem, w_cfg),
                )
                p.start()
                procs.append(p)
        finally:
            if orig_vis is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = orig_vis
            if orig_mps_pipe is None:
                os.environ.pop("CUDA_MPS_PIPE_DIRECTORY", None)
            else:
                os.environ["CUDA_MPS_PIPE_DIRECTORY"] = orig_mps_pipe

        finished_workers = 0
        received = 0
        error_msg: str | None = None
        while finished_workers < workers:
            msg = result_q.get()
            if msg.get("worker_done", False):
                finished_workers += 1
                continue
            if not msg.get("ok", False):
                error_msg = f"Worker {msg.get('worker_id')} failed on {msg.get('sample_key')}: {msg.get('error')}"
                break

            sample = msg["sample"]
            wid = msg["worker_id"]
            _append_jsonl_fsync(output_jsonl, sample)
            written.append(sample)
            received += 1
            done_so_far += 1

            eff = (time.perf_counter() - t_grid_start) / max(1, received)
            eta_min = ((total_target - done_so_far) * eff) / 60.0
            _atomic_write_json(
                progress_json_path,
                {
                    "session_id": session_id,
                    "completed_samples": done_so_far,
                    "total_samples": total_target,
                    "eta_minutes": round(eta_min, 2),
                    "last_winner": f"#{sample['best_algo_id']} {sample['best_algo_name']}",
                    "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                },
            )
            vec_str = ", ".join(f"{a * 100:.1f}%" for a in sample["A_mean"])
            print(
                f"[{done_so_far:3d}/{total_target} | ETA {eta_min:5.1f}m | W{wid}] "
                f"{sample['sample_key']} | winner=#{sample['best_algo_id']} {sample['best_algo_name']} | "
                f"A({len(sample['A_mean'])})=[{vec_str}]",
                flush=True,
            )

        for p in procs:
            if error_msg is not None and p.is_alive():
                p.terminate()
            p.join(timeout=10)
        if error_msg is not None:
            raise RuntimeError(error_msg)

    return written


def merge_t123_and_t456_files(
    t123_paths: list[pathlib.Path],
    t456_paths: list[pathlib.Path],
    merged_out: pathlib.Path,
    summary_out: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Offline join of T1-T2-T3 JSONL files and T4-T5-T6 JSONL files into unified 12-algo `[A_1..A_12]` records."""
    t123_map = load_t123_lookup(t123_paths)
    t456_samples = load_jsonl_samples(t456_paths)

    merged_records: list[dict[str, Any]] = []
    wins_all12: collections.Counter[str] = collections.Counter()
    wins_t123: collections.Counter[str] = collections.Counter()
    wins_t456: collections.Counter[str] = collections.Counter()
    t456_beat_t123 = 0

    for s456 in t456_samples:
        key = str(s456["sample_key"])
        a_456 = s456.get("A_t456") or (
            s456["A_mean"][6:12] if len(s456.get("A_mean", [])) == 12 else s456.get("A_mean", [])
        )
        if len(a_456) != len(T456_CATALOG):
            continue

        s123 = t123_map.get(key)
        a_123 = (
            list(s123["A_mean"])
            if s123 is not None
            else (s456["A_mean"][:6] if len(s456.get("A_mean", [])) == 12 else None)
        )
        if a_123 is None or len(a_123) != len(ALGO_CATALOG):
            continue

        a_all12 = [round(float(x), 6) for x in a_123] + [round(float(x), 6) for x in a_456]
        best_12 = ALL12_CATALOG[int(np.argmax(a_all12))]
        best_123 = ALGO_CATALOG[int(np.argmax(a_123))]
        best_456 = T456_CATALOG[int(np.argmax(a_456))]

        wins_all12[best_12.name] += 1
        wins_t123[best_123.name] += 1
        wins_t456[best_456.name] += 1
        if max(a_456) > max(a_123) + 1e-6:
            t456_beat_t123 += 1

        rec: dict[str, Any] = {
            "sample_key": key,
            "combo_id": int(s456["combo_id"]),
            "partition_name": s456["partition_name"],
            "transform_name": s456["transform_name"],
            "seed": int(s456["seed"]),
            "num_clients": int(s456.get("num_clients", 10)),
            "model_name": s456.get("model_name", "resnet20"),
            "algo_index_map": get_algo_index_map(ALL12_CATALOG),
            "A_mean": a_all12,
            "A_t123": [round(float(x), 6) for x in a_123],
            "A_t456": [round(float(x), 6) for x in a_456],
            "best_algo_id": int(best_12.algo_id),
            "best_algo_name": best_12.name,
            "best_t123_algo_id": int(best_123.algo_id),
            "best_t123_algo_name": best_123.name,
            "best_t456_algo_id": int(best_456.algo_id),
            "best_t456_algo_name": best_456.name,
        }
        if s123 is not None and "Y" in s123:
            rec["Y_t123"] = s123["Y"]
        elif "Y_t123" in s456:
            rec["Y_t123"] = s456["Y_t123"]
        merged_records.append(rec)

    merged_records.sort(key=lambda r: (int(r["combo_id"]), int(r["seed"])))
    merged_out.parent.mkdir(parents=True, exist_ok=True)
    with merged_out.open("w", encoding="utf-8") as f:
        for r in merged_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "merged_12algo_samples": len(merged_records),
        "t456_exceeded_t123_count": t456_beat_t123,
        "t456_exceeded_t123_ratio": round(t456_beat_t123 / max(1, len(merged_records)), 4),
        "winner_distribution_all12": dict(wins_all12.most_common()),
        "winner_distribution_t123_only": dict(wins_t123.most_common()),
        "winner_distribution_t456_only": dict(wins_t456.most_common()),
    }
    if summary_out is not None:
        summary_out.parent.mkdir(parents=True, exist_ok=True)
        summary_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
