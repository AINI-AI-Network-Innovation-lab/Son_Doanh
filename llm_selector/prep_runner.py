"""Preparation-phase runner: runs X1..X12 with 5-round early stopping to produce [Y | A]."""

from __future__ import annotations

import json
import logging
import math
import pathlib
import random
import time
from typing import Any

logging.getLogger("flwr").setLevel(logging.WARNING)

import numpy as np
import torch
from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict
from flwr.supercore.task_identity import TaskIdentity

from common.models import get_model_class
from common.training import compute_full_batch_grad_norm_sq, get_device, test_model, train_ce
from llm_selector.algo_catalog import (
    ALGO_CATALOG,
    DEFAULT_10_SEEDS,
    AlgoEntry,
    build_55_combos,
    get_algo_index_map,
    instantiate_strategy,
)
from llm_selector.signal_extractor import (
    ClientComboData,
    build_combo_client_data,
    compute_jsd_bound_disagreement,
    run_round1_and_extract_signals,
)


class _PrepSimulationGrid:
    """In-process Flower Grid stub for synchronous strategy execution."""

    def __init__(self, num_partitions: int) -> None:
        self._node_ids = list(range(int(num_partitions)))

    def get_node_ids(self) -> list[int]:
        return list(self._node_ids)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _round_lr(
    srv_round: int, max_rounds: int, base_lr: float, min_lr: float = 0.001, schedule: str = "cosine"
) -> float:
    if schedule == "constant" or max_rounds <= 1:
        return base_lr
    progress = (srv_round - 1) / float(max(1, max_rounds - 1))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _evaluate_on_all_clients(
    model: torch.nn.Module,
    clients: list[ClientComboData],
    device: torch.device,
) -> tuple[list[float], float]:
    """Evaluate `model` on each client's local validation split -> `(client_accs, mean_acc)`."""
    accs: list[float] = []
    for c in clients:
        if c.num_val <= 0:
            accs.append(0.0)
            continue
        _, acc_k = test_model(model, c.valloader, device)
        accs.append(round(float(acc_k), 6))
    mean_acc = float(np.mean(accs)) if accs else 0.0
    return accs, round(mean_acc, 6)


def _make_reply(
    req_msg: Message,
    cid: int,
    state_dict: dict[str, torch.Tensor],
    metrics_dict: dict[str, Any],
) -> Message:
    TaskIdentity.node_id = int(cid)
    content = RecordDict(
        {
            "arrays": ArrayRecord(state_dict),
            "metrics": MetricRecord(metrics_dict),
        }
    )
    return Message(content=content, reply_to=req_msg)


def _run_single_algorithm(
    entry: AlgoEntry,
    model_cls: type[torch.nn.Module],
    initial_sd: dict[str, torch.Tensor],
    clients: list[ClientComboData],
    round1_by_cid: dict[int, dict[str, Any]],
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
    """Run algorithm `entry` reusing Round 1, then continuing until `patience` non-improving rounds."""
    grid = _PrepSimulationGrid(len(clients))
    strategy, _ = instantiate_strategy(
        entry, seed=seed, fraction_train=fraction_train, fraction_evaluate=1.0
    )

    TaskIdentity.run_id = 1
    TaskIdentity.task_id = 1
    cur_arrays = ArrayRecord({k: v.clone() for k, v in initial_sd.items()})
    eval_model = model_cls()

    best_mean_acc = -1.0
    best_client_accs: list[float] = [0.0] * len(clients)
    best_round = 1
    no_improve = 0
    final_client_accs: list[float] = [0.0] * len(clients)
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
                replies.append(_make_reply(req, cid, r1["state_dict"], r1["metrics"]))
        else:
            global_sd = cur_arrays.to_torch_state_dict()
            for req in req_msgs:
                cid = int(req.metadata.dst_node_id)
                c = clients[cid]
                local_model = model_cls()
                local_model.load_state_dict({k: v.clone() for k, v in global_sd.items()})

                extra: dict[str, Any] = {}
                if entry.name == "FedDisco":
                    extra["discrepancy"] = c.discrepancy_l1
                elif entry.name == "FedImp":
                    extra["label_entropy"] = c.label_entropy
                elif entry.name == "FedLA":
                    extra["label_counts"] = list(c.label_counts)
                elif entry.name == "FedGBE":
                    extra["bound_disagreement"] = compute_jsd_bound_disagreement(
                        local_model, c.eval_trainloader, device
                    )
                elif entry.name == "FedAAW":
                    extra["grad_norm_sq"] = compute_full_batch_grad_norm_sq(
                        local_model, c.eval_trainloader, device
                    )

                torch.manual_seed(int(seed) * 10000 + srv_round * 100 + cid)
                loss_k = train_ce(
                    model=local_model,
                    trainloader=c.trainloader,
                    epochs=local_epochs,
                    lr=cur_lr,
                    device=device,
                    weight_decay=weight_decay,
                )
                sd_cpu = {k: v.detach().cpu().clone() for k, v in local_model.state_dict().items()}
                metrics = {
                    "train_loss": float(loss_k),
                    "num-examples": int(c.num_train),
                    **extra,
                }
                replies.append(_make_reply(req, cid, sd_cpu, metrics))

        TaskIdentity.node_id = 0
        agg_arrays, _ = strategy.aggregate_train(srv_round, replies)
        if agg_arrays is None:
            raise RuntimeError(f"{entry.name} returned None ArrayRecord at round {srv_round}")
        cur_arrays = agg_arrays

        eval_model.load_state_dict(cur_arrays.to_torch_state_dict())
        client_accs, mean_acc = _evaluate_on_all_clients(eval_model, clients, device)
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


def generate_prep_sample(
    combo_id: int,
    partition_name: str,
    transform_name: str,
    seed: int,
    model_name: str = "resnet20",
    num_partitions: int = 10,
    max_rounds: int = 30,
    patience: int = 5,
    local_epochs: int = 2,
    batch_size: int = 64,
    base_lr: float = 0.03,
    min_lr: float = 0.001,
    lr_schedule: str = "cosine",
    weight_decay: float = 5e-4,
    alpha: float = 0.3,
    augment: bool = False,
    fraction_train: float = 1.0,
    subsample_ratio: float = 1.0,
    algo_entries: list[AlgoEntry] | None = None,
) -> dict[str, Any]:
    """Generate one complete `[Y | A]` preparation sample for `(partition, transform, seed)`."""
    t0 = time.perf_counter()
    entries = algo_entries if algo_entries is not None else ALGO_CATALOG
    device = get_device()
    _set_seed(seed)

    model_cls = get_model_class(model_name)
    initial_sd = {k: v.detach().cpu().clone() for k, v in model_cls().state_dict().items()}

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

    Y_full, round1_records = run_round1_and_extract_signals(
        model_cls=model_cls,
        initial_sd=initial_sd,
        clients=clients,
        local_epochs=local_epochs,
        lr=base_lr,
        weight_decay=weight_decay,
        device=device,
        seed=seed,
    )
    Y_selected = [Y_full[e.algo_id - 1] for e in entries]
    round1_by_cid = {r["cid"]: r for r in round1_records}

    algo_results: list[dict[str, Any]] = []
    for entry in entries:
        res = _run_single_algorithm(
            entry=entry,
            model_cls=model_cls,
            initial_sd=initial_sd,
            clients=clients,
            round1_by_cid=round1_by_cid,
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
        algo_results.append(res)

    a_mean = [r["mean_acc"] for r in algo_results]
    a_per_client = [r["client_accs"] for r in algo_results]
    best_pos = int(np.argmax(a_mean))
    best_entry = entries[best_pos]

    # Per-client winner algorithm IDs (illustrating client 1 best != client 2 best)
    best_per_client_ids: list[int] = []
    for cid in range(num_partitions):
        col = [a_per_client[m][cid] for m in range(len(entries))]
        best_per_client_ids.append(int(entries[int(np.argmax(col))].algo_id))

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "sample_key": f"{partition_name}__{transform_name}__seed{seed}",
        "combo_id": int(combo_id),
        "partition_name": partition_name,
        "transform_name": transform_name,
        "seed": int(seed),
        "num_clients": int(num_partitions),
        "model_name": model_name,
        "patience": int(patience),
        "max_rounds": int(max_rounds),
        "algo_index_map": get_algo_index_map(entries),
        "Y": Y_selected,
        "A_mean": a_mean,
        "A_per_client": a_per_client,
        "best_algo_id": int(best_entry.algo_id),
        "best_algo_name": best_entry.name,
        "best_algo_per_client": best_per_client_ids,
        "stopped_rounds": [r["stopped_round"] for r in algo_results],
        "best_rounds": [r["best_round"] for r in algo_results],
        "elapsed_sec": elapsed,
    }


def load_completed_keys(jsonl_path: pathlib.Path) -> set[str]:
    """Load `sample_key`s already written to `jsonl_path` for automatic resume."""
    if not jsonl_path.is_file():
        return set()
    done: set[str] = set()
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if "sample_key" in obj:
                    done.add(str(obj["sample_key"]))
            except json.JSONDecodeError:
                continue
    return done


def run_prep_grid(
    output_jsonl: pathlib.Path,
    session_id: int | None = None,
    combo_start: int | None = None,
    combo_end: int | None = None,
    seeds: list[int] | None = None,
    model_name: str = "resnet20",
    num_partitions: int = 10,
    max_rounds: int = 30,
    patience: int = 5,
    local_epochs: int = 2,
    batch_size: int = 64,
    base_lr: float = 0.03,
    min_lr: float = 0.001,
    lr_schedule: str = "cosine",
    weight_decay: float = 5e-4,
    alpha: float = 0.3,
    augment: bool = False,
    fraction_train: float = 1.0,
    subsample_ratio: float = 1.0,
    resume: bool = True,
) -> list[dict[str, Any]]:
    """Run Preparation Phase over selected combos x seeds with incremental JSONL checkpointing."""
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
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    completed = load_completed_keys(output_jsonl) if resume else set()

    total_target = len(combos) * len(seed_list)
    written: list[dict[str, Any]] = []
    idx_counter = 0

    for combo in combos:
        c_id = combo["combo_id"]
        p_name = combo["partition_name"]
        t_name = combo["transform_name"]
        for sd in seed_list:
            idx_counter += 1
            s_key = f"{p_name}__{t_name}__seed{sd}"
            if s_key in completed:
                print(f"[SKIP {idx_counter}/{total_target}] {s_key} (already in {output_jsonl.name})")
                continue

            sample = generate_prep_sample(
                combo_id=c_id,
                partition_name=p_name,
                transform_name=t_name,
                seed=sd,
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
            )
            with output_jsonl.open("a", encoding="utf-8") as f:
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")

            written.append(sample)
            best_acc = max(sample["A_mean"]) * 100.0
            print(
                f"[{idx_counter}/{total_target}] combo={c_id:02d} ({p_name} + {t_name}, seed={sd}) | "
                f"winner=#{sample['best_algo_id']} {sample['best_algo_name']} "
                f"(mean_client_acc={best_acc:.2f}%) | {sample['elapsed_sec']:.1f}s"
            )

    return written
