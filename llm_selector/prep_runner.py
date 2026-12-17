"""Preparation-phase runner with multi-worker GPU saturation, bf16 AMP, and 2-tier Drive checkpoints."""

from __future__ import annotations

import json
import logging
import math
import multiprocessing as mp
import os
import pathlib
import queue
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import torch
from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict
from flwr.supercore.task_identity import TaskIdentity

from common.dynamic_data import load_base_cifar10_train
from common.models import get_model_class
from common.training import get_device
from llm_selector.algo_catalog import (
    ALGO_CATALOG,
    DEFAULT_10_SEEDS,
    AlgoEntry,
    build_55_combos,
    get_algo_index_map,
    instantiate_strategy,
)
from llm_selector.fast_ops import (
    fast_eval_accuracy,
    fast_eval_packed_clients,
    fast_full_batch_grad_norm_sq,
    fast_jsd_bound_disagreement,
    fast_train_ce,
)
from llm_selector.signal_extractor import (
    ClientComboData,
    build_combo_client_data,
     run_round1_and_extract_signals,
)

logging.getLogger("flwr").setLevel(logging.WARNING)


class _GracefulDeadlineStop(Exception):
    """Raised between algorithms when `deadline_epoch` is reached so checkpoints remain intact."""


class _PrepSimulationGrid:
    """In-process Flower Grid stub for synchronous strategy execution."""

    def __init__(self, num_partitions: int) -> None:
        self._node_ids = list(range(int(num_partitions)))

    def get_node_ids(self) -> list[int]:
        return list(self._node_ids)


def _detect_physical_gpu_count() -> int:
    """Detect visible GPU count without initializing a CUDA primary context in the parent process."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis is not None:
        tokens = [t.strip() for t in vis.split(",") if t.strip() and t.strip() != "-1"]
        return len(tokens)
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.run(
                [smi, "--query-gpu=index", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if out.returncode == 0:
                lines = [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]
                if lines:
                    return len(lines)
        except Exception:
            pass
    return torch.cuda.device_count() if torch.cuda.is_available() else 0


def _start_single_mps_daemon(
    mps_bin: str,
    pipe_dir: str,
    log_dir: str,
    cuda_visible_devices: str | None = None,
) -> bool:
    os.makedirs(pipe_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    mps_env = os.environ.copy()
    if cuda_visible_devices is not None:
        mps_env["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
    mps_env["CUDA_MPS_PIPE_DIRECTORY"] = pipe_dir
    mps_env["CUDA_MPS_LOG_DIRECTORY"] = log_dir

    ctrl_sock = pathlib.Path(pipe_dir) / "control"
    if not ctrl_sock.exists():
        start_proc = subprocess.run(
            [mps_bin, "-d"],
            env=mps_env,
            capture_output=True,
            timeout=5,
            check=False,
        )
        if start_proc.returncode != 0 and not ctrl_sock.exists():
            return False

    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import torch; "
                "assert torch.cuda.is_available(); "
                "x = torch.ones(8, device='cuda'); "
                "torch.cuda.synchronize(); "
                "assert int(x.sum().item()) == 8"
            ),
        ],
        env=mps_env,
        capture_output=True,
        timeout=10,
        check=False,
    )
    if probe.returncode == 0:
        return True
    subprocess.run([mps_bin], input=b"quit\n", env=mps_env, capture_output=True, timeout=3, check=False)
    return False


def maybe_enable_cuda_mps(pipe_dir: str = "/tmp/nvidia-mps", log_dir: str = "/tmp/nvidia-log") -> bool:
    """Start NVIDIA CUDA MPS on Linux (single daemon for 1 GPU, or per-GPU daemons for T4x2 multi-GPU)."""
    if not sys.platform.startswith("linux"):
        return False
    mps_bin = shutil.which("nvidia-cuda-mps-control")
    if not mps_bin:
        return False

    n_gpus = _detect_physical_gpu_count()
    if n_gpus <= 0:
        return False

    try:
        if n_gpus == 1:
            if _start_single_mps_daemon(mps_bin, pipe_dir, log_dir):
                os.environ["CUDA_MPS_PIPE_DIRECTORY"] = pipe_dir
                os.environ["CUDA_MPS_LOG_DIRECTORY"] = log_dir
                print(f"[CUDA MPS] Enabled hardware multi-process SM sharing ({pipe_dir})", flush=True)
                return True
        else:
            pipes: list[str] = []
            all_ok = True
            for gid in range(n_gpus):
                p_dir = f"{pipe_dir}-gpu{gid}"
                l_dir = f"{log_dir}-gpu{gid}"
                if _start_single_mps_daemon(mps_bin, p_dir, l_dir, cuda_visible_devices=str(gid)):
                    pipes.append(p_dir)
                else:
                    all_ok = False
                    break
            if all_ok and len(pipes) == n_gpus:
                os.environ["FL_MULTI_GPU_MPS_PIPES"] = ",".join(pipes)
                print(
                    f"[CUDA MPS] Enabled {n_gpus} per-GPU MPS daemons ({', '.join(pipes)})",
                    flush=True,
                )
                return True
            for gid, p_dir in enumerate(pipes):
                cleanup_env = os.environ.copy()
                cleanup_env["CUDA_MPS_PIPE_DIRECTORY"] = p_dir
                cleanup_env["CUDA_VISIBLE_DEVICES"] = str(gid)
                subprocess.run([mps_bin], input=b"quit\n", env=cleanup_env, capture_output=True, timeout=3, check=False)
    except Exception:
        pass

    os.environ.pop("CUDA_MPS_PIPE_DIRECTORY", None)
    os.environ.pop("CUDA_MPS_LOG_DIRECTORY", None)
    os.environ.pop("FL_MULTI_GPU_MPS_PIPES", None)
    print("[CUDA MPS] Unavailable in this container; continuing with standard CUDA.", flush=True)
    return False


def resolve_num_workers(requested: str | int | None = "auto") -> int:
    """Choose optimal parallel GPU worker count across 1 or multiple GPUs (e.g., Kaggle T4x2)."""
    if requested is not None and str(requested).strip().lower() not in ("auto", "0", ""):
        return max(1, int(requested))
    if not torch.cuda.is_available():
        return 1
    n_gpus = max(1, torch.cuda.device_count())
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
    cpu_cores = os.cpu_count() or 2
    per_gpu_vram = max(1, int(vram_gb * 0.55 // 1.6))

    if n_gpus >= 2:
        # Multi-GPU (e.g., Kaggle T4 x 2 with 4 vCPUs & 2x16GB VRAM -> 4 workers: 2 per T4 GPU)
        by_cpu = max(n_gpus, cpu_cores)
        return max(n_gpus, min(4 * n_gpus, n_gpus * per_gpu_vram, by_cpu))

    # Single-GPU: align with physical cores (cpu_cores // 2); scale ceiling up to 14 on 80-96GB G4/A100
    phys_cores = max(2 if (cpu_cores >= 2 and vram_gb >= 14.0) else 1, cpu_cores // 2)
    max_cap = 14 if vram_gb >= 75.0 else (8 if vram_gb >= 38.0 else 6)
    return max(1, min(max_cap, per_gpu_vram, phys_cores))


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")


def _atomic_write_json(path: pathlib.Path, payload: dict[str, Any]) -> None:
    """Write JSON status atomically and fsync so Google Drive flushes immediately."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    data = json.dumps(payload, ensure_ascii=False, indent=2)
    with tmp_path.open("w", encoding="utf-8") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def _append_jsonl_fsync(path: pathlib.Path, record: dict[str, Any]) -> None:
    """Append one JSONL record and force OS/Drive flush immediately."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _round_lr(
    srv_round: int, max_rounds: int, base_lr: float, min_lr: float = 0.001, schedule: str = "cosine"
) -> float:
    if schedule == "constant" or max_rounds <= 1:
        return base_lr
    progress = (srv_round - 1) / float(max(1, max_rounds - 1))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _pack_validation_set(
    clients: list[ClientComboData],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int]]]:
    """Concatenate all clients' validation splits once into a contiguous tensor for fused evaluation."""
    img_parts: list[torch.Tensor] = []
    lbl_parts: list[torch.Tensor] = []
    slices: list[tuple[int, int]] = []
    cursor = 0
    for c in clients:
        cnt = int(c.num_val)
        if cnt <= 0:
            slices.append((cursor, cursor))
            continue
        img_parts.append(c.valloader.images)
        lbl_parts.append(c.valloader.labels)
        slices.append((cursor, cursor + cnt))
        cursor += cnt
    if not img_parts:
        empty_x = torch.empty((0, 3, 32, 32), dtype=torch.float32, device=device)
        empty_y = torch.empty((0,), dtype=torch.long, device=device)
        return empty_x, empty_y, slices
    return torch.cat(img_parts, dim=0), torch.cat(lbl_parts, dim=0), slices


def _bind_live_tensors(
    model: torch.nn.Module,
) -> tuple[list[str], list[torch.Tensor], list[str], list[torch.Tensor]]:
    """Return ordered live parameter/buffer references split into floating and non-floating lists."""
    live: dict[str, torch.Tensor] = {}
    for k, p in model.named_parameters():
        live[k] = p.data
    for k, b in model.named_buffers():
        live[k] = b
    float_keys = [k for k, t in live.items() if t.is_floating_point()]
    float_tensors = [live[k] for k in float_keys]
    int_keys = [k for k, t in live.items() if not t.is_floating_point()]
    int_tensors = [live[k] for k in int_keys]
    return float_keys, float_tensors, int_keys, int_tensors


def _copy_state_lists(
    dst_floats: list[torch.Tensor],
    src_floats: list[torch.Tensor],
    dst_ints: list[torch.Tensor],
    src_ints: list[torch.Tensor],
) -> None:
    if dst_floats:
        torch._foreach_copy_(dst_floats, src_floats)
    for d_t, s_t in zip(dst_ints, src_ints):
        d_t.copy_(s_t)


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
    local_model: torch.nn.Module,
    eval_model: torch.nn.Module,
    initial_floats: list[torch.Tensor],
    initial_ints: list[torch.Tensor],
    clients: list[ClientComboData],
    r1_floats_by_cid: dict[int, list[torch.Tensor]],
    r1_ints_by_cid: dict[int, list[torch.Tensor]],
    r1_metrics_by_cid: dict[int, dict[str, Any]],
    packed_val: tuple[torch.Tensor, torch.Tensor, list[tuple[int, int]]],
    slot_floats_pool: list[list[torch.Tensor]],
    acc_floats_buf: list[torch.Tensor],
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
    """Run algorithm `entry` 100% on GPU using exact strategy basis weights and `_foreach` ops."""
    num_clients = len(clients)
    grid = _PrepSimulationGrid(num_clients)
    strategy, _ = instantiate_strategy(
        entry, seed=seed, fraction_train=fraction_train, fraction_evaluate=1.0
    )

    TaskIdentity.run_id = 1
    TaskIdentity.task_id = 1
    _, local_floats, _, local_ints = _bind_live_tensors(local_model)
    _, eval_floats, _, eval_ints = _bind_live_tensors(eval_model)

    cur_floats = [t.clone() for t in initial_floats]
    cur_ints = [t.clone() for t in initial_ints]
    probe_arrays = ArrayRecord({"_basis": torch.zeros(1, dtype=torch.float32)})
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
        req_msgs = list(strategy.configure_train(srv_round, probe_arrays, cfg, grid))
        m_replies = len(req_msgs)
        basis_eye = torch.eye(m_replies, dtype=torch.float32)

        replies: list[Message] = []
        round_client_floats: list[list[torch.Tensor]] = []
        first_client_ints: list[torch.Tensor] = cur_ints

        if srv_round == 1:
            for idx, req in enumerate(req_msgs):
                cid = int(req.metadata.dst_node_id)
                round_client_floats.append(r1_floats_by_cid[cid])
                if idx == 0:
                    first_client_ints = r1_ints_by_cid[cid]
                replies.append(_make_reply(req, cid, {"_basis": basis_eye[idx]}, r1_metrics_by_cid[cid]))
        else:
            for idx, req in enumerate(req_msgs):
                cid = int(req.metadata.dst_node_id)
                c = clients[cid]
                _copy_state_lists(local_floats, cur_floats, local_ints, cur_ints)

                extra: dict[str, Any] = {}
                if entry.name == "FedDisco":
                    extra["discrepancy"] = c.discrepancy_l1
                elif entry.name == "FedImp":
                    extra["label_entropy"] = c.label_entropy
                elif entry.name == "FedLA":
                    extra["label_counts"] = list(c.label_counts)
                elif entry.name == "FedGBE":
                    extra["bound_disagreement"] = fast_jsd_bound_disagreement(
                        local_model, c.eval_trainloader, device
                    )
                elif entry.name == "FedAAW":
                    extra["grad_norm_sq"] = fast_full_batch_grad_norm_sq(
                        local_model, c.eval_trainloader, device
                    )

                torch.manual_seed(int(seed) * 10000 + srv_round * 100 + cid)
                loss_k = fast_train_ce(
                    model=local_model,
                    trainloader=c.trainloader,
                    epochs=local_epochs,
                    lr=cur_lr,
                    device=device,
                    weight_decay=weight_decay,
                )
                slot_f = slot_floats_pool[idx]
                if slot_f:
                    torch._foreach_copy_(slot_f, local_floats)
                round_client_floats.append(slot_f)
                if idx == 0:
                    first_client_ints = [t.detach().clone() for t in local_ints]

                metrics = {
                    "train_loss": float(loss_k),
                    "num-examples": int(c.num_train),
                    **extra,
                }
                replies.append(_make_reply(req, cid, {"_basis": basis_eye[idx]}, metrics))

        TaskIdentity.node_id = 0
        agg_arrays, _ = strategy.aggregate_train(srv_round, replies)
        if agg_arrays is None:
            raise RuntimeError(f"{entry.name} returned None ArrayRecord at round {srv_round}")
        agg_weights = agg_arrays.to_torch_state_dict()["_basis"].tolist()

        if acc_floats_buf:
            torch._foreach_zero_(acc_floats_buf)
            for w_i, c_floats in zip(agg_weights, round_client_floats):
                w_f = float(w_i)
                if w_f != 0.0:
                    src_f32 = [t if t.dtype == torch.float32 else t.float() for t in c_floats]
                    torch._foreach_add_(acc_floats_buf, src_f32, alpha=w_f)
            cur_floats = [
                acc_t.clone() if ref_t.dtype == torch.float32 else acc_t.to(ref_t.dtype)
                for acc_t, ref_t in zip(acc_floats_buf, cur_floats)
            ]
        cur_ints = [t.clone() for t in first_client_ints]

        _copy_state_lists(eval_floats, cur_floats, eval_ints, cur_ints)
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


def generate_prep_sample(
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
    algo_entries: list[AlgoEntry] | None = None,
    partial_ckpt_path: pathlib.Path | None = None,
    progress_callback: Any | None = None,
    sample_label: str = "",
    verbose_algos: bool = True,
    deadline_epoch: float | None = None,
) -> dict[str, Any]:
    """Generate one complete `[Y | A]` sample with fast 2-file partial checkpoint and per-algo logging."""
    t0 = time.perf_counter()
    entries = algo_entries if algo_entries is not None else ALGO_CATALOG
    sample_key = f"{partition_name}__{transform_name}__seed{seed}"
    device = get_device()
    _set_seed(seed)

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

    if restored is not None and len(restored.get("Y_full", [])) == len(ALGO_CATALOG):
        initial_sd = restored["initial_sd"]
        Y_full = restored["Y_full"]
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
            f"  [RESUME PARTIAL] {sample_key}: restored Round 1 + {len(done_algos)}/{len(entries)} algorithms",
            flush=True,
        )
    else:
        t_r1 = time.perf_counter()
        _set_seed(seed)
        initial_sd = {k: v.detach().cpu().clone() for k, v in model_cls().state_dict().items()}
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
        done_algos = {}
        elapsed_prev = 0.0
        if verbose_algos:
            prefix = f"[{sample_label}] " if sample_label else ""
            print(
                f"  {prefix}Round 1 & matrix Y ({len(entries)}x{num_partitions}) extracted in "
                f"{time.perf_counter() - t_r1:.1f}s",
                flush=True,
            )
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

    Y_selected = [Y_full[e.algo_id - 1] for e in entries]

    local_model = model_cls().to(device)
    eval_model = model_cls().to(device)
    float_keys, local_floats, int_keys, _ = _bind_live_tensors(local_model)

    initial_floats = [initial_sd[k].to(device=device) for k in float_keys]
    initial_ints = [initial_sd[k].to(device=device) for k in int_keys]
    r1_floats_by_cid = {
        int(r["cid"]): [r["state_dict"][k].to(device=device) for k in float_keys]
        for r in round1_records
    }
    r1_ints_by_cid = {
        int(r["cid"]): [r["state_dict"][k].to(device=device) for k in int_keys]
        for r in round1_records
    }
    r1_metrics_by_cid = {int(r["cid"]): r["metrics"] for r in round1_records}
    packed_val = _pack_validation_set(clients, device)
    slot_floats_pool = [
        [torch.empty_like(t) for t in local_floats] for _ in range(num_partitions)
    ]
    acc_floats_buf = [torch.zeros_like(t, dtype=torch.float32) for t in local_floats]

    algo_results: list[dict[str, Any]] = []
    for pos, entry in enumerate(entries, start=1):
        if entry.algo_id in done_algos:
            algo_results.append(done_algos[entry.algo_id])
            continue

        if deadline_epoch is not None and time.time() >= deadline_epoch:
            raise _GracefulDeadlineStop(
                f"Reached max-runtime deadline at {sample_key} ({len(done_algos)}/{len(entries)} algos saved)"
            )

        if progress_callback is not None:
            progress_callback(sample_key=sample_key, algo_pos=pos, algo_total=len(entries), algo_name=entry.name)

        t_alg = time.perf_counter()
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
        alg_sec = time.perf_counter() - t_alg
        done_algos[entry.algo_id] = res
        algo_results.append(res)

        if verbose_algos:
            prefix = f"[{sample_label} | " if sample_label else "["
            print(
                f"  -> {prefix}Algo {pos:02d}/{len(entries):02d}] {entry.name:<10s} | "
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

    a_mean = [r["mean_acc"] for r in algo_results]
    a_per_client = [r["client_accs"] for r in algo_results]
    best_pos = int(np.argmax(a_mean))
    best_entry = entries[best_pos]

    best_per_client_ids: list[int] = []
    for cid in range(num_partitions):
        col = [a_per_client[m][cid] for m in range(len(entries))]
        best_per_client_ids.append(int(entries[int(np.argmax(col))].algo_id))

    elapsed = round(elapsed_prev + (time.perf_counter() - t0), 2)
    return {
        "sample_key": sample_key,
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
        **client_meta,
        "elapsed_sec": elapsed,
    }


def _migrate_and_index_partials(
    ckpt_root: pathlib.Path,
    stem: str,
    completed_keys: set[str],
) -> dict[str, int]:
    """Migrate legacy `{stem}_w*_partial.pt` files to `{stem}_partial__{sample_key}.pt` and count done algos."""
    key_prefix = f"{stem}_partial__"
    partial_algo_counts: dict[str, int] = {}

    for pt_file in list(ckpt_root.glob(f"{stem}*_partial*.pt")):
        meta_file = pt_file.with_suffix(".algos.json")
        s_key: str | None = None
        n_done = 0

        if pt_file.stem.startswith(key_prefix):
            s_key = pt_file.stem[len(key_prefix) :]

        if meta_file.is_file():
            try:
                m_obj = json.loads(meta_file.read_text(encoding="utf-8"))
                if not s_key:
                    s_key = m_obj.get("sample_key")
                n_done = len(m_obj.get("algo_results_by_id", {}))
            except Exception:
                pass

        if not s_key:
            try:
                cand = torch.load(pt_file, map_location="cpu", weights_only=False)
                if isinstance(cand, dict):
                    s_key = cand.get("sample_key")
                    n_done = max(n_done, len(cand.get("algo_results_by_id", {})))
            except Exception:
                s_key = None

        if not s_key:
            continue

        if s_key in completed_keys:
            pt_file.unlink(missing_ok=True)
            meta_file.unlink(missing_ok=True)
            continue

        canonical_pt = ckpt_root / f"{key_prefix}{s_key}.pt"
        canonical_meta = canonical_pt.with_suffix(".algos.json")
        if pt_file.resolve() != canonical_pt.resolve():
            os.replace(pt_file, canonical_pt)
            if meta_file.is_file():
                os.replace(meta_file, canonical_meta)

        partial_algo_counts[s_key] = n_done

    return partial_algo_counts


def _gpu_worker_loop(
    worker_id: int,
    first_task: dict[str, Any] | None,
    task_q: mp.Queue,
    result_q: mp.Queue,
    ckpt_root_str: str,
    stem: str,
    cfg: dict[str, Any],
) -> None:
    """Persistent spawned GPU worker crunching `(combo, seed)` tasks concurrently."""
    logging.getLogger("flwr").setLevel(logging.WARNING)
    if torch.cuda.is_available() and int(cfg["num_workers"]) > 1:
        torch.set_num_threads(1)
    else:
        torch.set_num_threads(max(1, (os.cpu_count() or 4) // max(1, int(cfg["num_workers"]))))
    ckpt_root = pathlib.Path(ckpt_root_str)
    deadline_epoch = cfg.get("deadline_epoch")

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

            s_key = f"{task['partition_name']}__{task['transform_name']}__seed{task['seed']}"
            p_ckpt = ckpt_root / f"{stem}_partial__{s_key}.pt"
            p_meta = p_ckpt.with_suffix(".algos.json")
            gpu_tag = f"@GPU{cfg.get('assigned_gpu', 0)}" if int(cfg.get("num_gpus", 1)) >= 2 else ""

            try:
                sample = generate_prep_sample(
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


def load_completed_keys(jsonl_path: pathlib.Path, expected_num_algos: int | None = None) -> set[str]:
    """Load `sample_key`s already written to `jsonl_path` matching `expected_num_algos`."""
    if not jsonl_path.is_file():
        return set()
    exp_len = expected_num_algos if expected_num_algos is not None else len(ALGO_CATALOG)
    done: set[str] = set()
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if "sample_key" in obj and len(obj.get("A_mean", [])) == exp_len:
                    done.add(str(obj["sample_key"]))
            except json.JSONDecodeError:
                continue
    return done


def run_prep_grid(
    output_jsonl: pathlib.Path,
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
    """Run Preparation Phase with single- or multi-worker GPU parallelism and Drive fsync."""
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
    ckpt_root = checkpoint_dir if checkpoint_dir is not None else (output_jsonl.parent / "checkpoints")
    ckpt_root.mkdir(parents=True, exist_ok=True)
    stem = output_jsonl.stem
    partial_ckpt_path = ckpt_root / f"{stem}_partial.pt"
    partial_meta_path = partial_ckpt_path.with_suffix(".algos.json")
    progress_json_path = ckpt_root / f"{stem}_progress.json"

    if not resume:
        for old_p in ckpt_root.glob(f"{stem}*_partial*"):
            old_p.unlink()

    completed = load_completed_keys(output_jsonl) if resume else set()
    partial_counts = _migrate_and_index_partials(ckpt_root, stem, completed) if resume else {}
    total_target = len(combos) * len(seed_list)

    pending_tasks: list[dict[str, Any]] = []
    already_in_grid = 0
    t_idx = 0
    for c in combos:
        for sd in seed_list:
            t_idx += 1
            s_key = f"{c['partition_name']}__{c['transform_name']}__seed{sd}"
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
        # Finish partially completed samples first (most algorithms done -> earliest) so zero work is lost
        pending_tasks.sort(
            key=lambda t: (
                0 if t["sample_key"] in partial_counts else 1,
                -partial_counts.get(t["sample_key"], 0),
                t["task_num"],
            )
        )

    workers = min(resolve_num_workers(num_workers), max(1, len(pending_tasks)))
    print(
        f"[CHECKPOINT] Completed: {already_in_grid}/{total_target} samples | "
        f"in_flight_partials={len(partial_counts)} | pending={len(pending_tasks)} | "
        f"parallel_gpu_workers={workers} -> {ckpt_root}",
        flush=True,
    )

    def _update_progress(
        done_count: int,
        current_key: str,
        status: str,
        algo_progress: str = "",
        last_winner: str = "",
        avg_wall_sec: float = 0.0,
    ) -> None:
        rem = max(0, total_target - done_count)
        eta_min = round((rem * avg_wall_sec) / 60.0, 2) if avg_wall_sec > 0 else None
        payload = {
            "session_id": session_id,
            "parallel_workers": int(workers),
            "status": status,
            "completed_samples": int(done_count),
            "total_samples": int(total_target),
            "percent": round(100.0 * done_count / max(1, total_target), 2),
            "current_sample_key": current_key,
            "current_algo": algo_progress,
            "last_winner": last_winner,
            "effective_sec_per_sample": round(avg_wall_sec, 2) if avg_wall_sec > 0 else None,
            "eta_minutes": eta_min,
            "output_jsonl": str(output_jsonl),
            "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        _atomic_write_json(progress_json_path, payload)

    if not pending_tasks:
        _update_progress(total_target, "ALL_DONE", "completed", f"{len(ALGO_CATALOG)}/{len(ALGO_CATALOG)}")
        return []

    # Warm CIFAR-10 binary cache once in parent before spawning workers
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
        recent_durations: list[float] = []
        for task in pending_tasks:
            if deadline_epoch is not None and time.time() >= deadline_epoch:
                break
            c_id = task["combo_id"]
            p_name = task["partition_name"]
            t_name = task["transform_name"]
            sd = task["seed"]
            s_key = f"{p_name}__{t_name}__seed{sd}"
            task_ckpt_path = ckpt_root / f"{stem}_partial__{s_key}.pt"
            task_meta_path = task_ckpt_path.with_suffix(".algos.json")

            def _on_algo(sample_key: str, algo_pos: int, algo_total: int, algo_name: str) -> None:
                avg_s = float(np.mean(recent_durations[-10:])) if recent_durations else 0.0
                _update_progress(
                    done_count=done_so_far,
                    current_key=sample_key,
                    status="running",
                    algo_progress=f"{algo_pos}/{algo_total} ({algo_name})",
                    avg_wall_sec=avg_s,
                )

            t_wall = time.perf_counter()
            try:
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
                    partial_ckpt_path=task_ckpt_path,
                    progress_callback=_on_algo,
                    sample_label=f"Sample {done_so_far + 1}/{total_target}",
                    deadline_epoch=deadline_epoch,
                )
            except _GracefulDeadlineStop as stop_exc:
                print(f"  [PAUSE] {stop_exc}", flush=True)
                break

            _append_jsonl_fsync(output_jsonl, sample)
            task_ckpt_path.unlink(missing_ok=True)
            task_meta_path.unlink(missing_ok=True)

            done_so_far += 1
            recent_durations.append(time.perf_counter() - t_wall)
            written.append(sample)

            avg_sec = float(np.mean(recent_durations[-10:]))
            eta_min = ((total_target - done_so_far) * avg_sec) / 60.0
            pct = 100.0 * done_so_far / max(1, total_target)
            winner_str = f"#{sample['best_algo_id']} {sample['best_algo_name']}"
            _update_progress(
                done_count=done_so_far,
                current_key=s_key,
                status="running" if done_so_far < total_target else "completed",
                algo_progress=f"{len(ALGO_CATALOG)}/{len(ALGO_CATALOG)} (saved)",
                last_winner=winner_str,
                avg_wall_sec=avg_sec,
            )
            best_acc = max(sample["A_mean"]) * 100.0
            print(
                f"[{done_so_far:3d}/{total_target} | {pct:5.1f}% | ETA {eta_min:5.1f}m] "
                f"combo={c_id:02d} ({p_name} + {t_name}, seed={sd}) | "
                f"winner={winner_str} (acc={best_acc:.2f}%) | {sample['elapsed_sec']:.1f}s",
                flush=True,
            )
    else:
        ctx = mp.get_context("spawn")
        task_q = ctx.Queue()
        result_q = ctx.Queue()
        first_tasks: list[dict[str, Any] | None] = [
            pending_tasks[w] if w < len(pending_tasks) else None for w in range(workers)
        ]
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
            "deadline_epoch": deadline_epoch,
        }

        n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        multi_mps_pipes = [
            p.strip()
            for p in os.environ.get("FL_MULTI_GPU_MPS_PIPES", "").split(",")
            if p.strip()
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
                    target=_gpu_worker_loop,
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

        _update_progress(done_so_far, f"{workers} workers active", "running", f"parallel x{workers}")

        received = 0
        finished_workers = 0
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

            wall_elapsed = time.perf_counter() - t_grid_start
            eff_sec_per_sample = wall_elapsed / max(1, received)
            eta_min = ((total_target - done_so_far) * eff_sec_per_sample) / 60.0
            pct = 100.0 * done_so_far / max(1, total_target)
            winner_str = f"#{sample['best_algo_id']} {sample['best_algo_name']}"
            _update_progress(
                done_count=done_so_far,
                current_key=sample["sample_key"],
                status="running" if done_so_far < total_target else "completed",
                algo_progress=f"parallel x{workers}",
                last_winner=winner_str,
                avg_wall_sec=eff_sec_per_sample,
            )
            best_acc = max(sample["A_mean"]) * 100.0
            print(
                f"[{done_so_far:3d}/{total_target} | {pct:5.1f}% | ETA {eta_min:5.1f}m | W{wid}] "
                f"combo={sample['combo_id']:02d} ({sample['partition_name']} + {sample['transform_name']}, "
                f"seed={sample['seed']}) | winner={winner_str} (acc={best_acc:.2f}%) | "
                f"worker_time={sample['elapsed_sec']:.1f}s (eff={eff_sec_per_sample:.1f}s/sample)",
                flush=True,
            )

        for p in procs:
            if error_msg is not None and p.is_alive():
                p.terminate()
            p.join(timeout=10)

        if error_msg is not None:
            raise RuntimeError(error_msg)

    final_status = "completed" if done_so_far >= total_target else "paused_checkpoint"
    _update_progress(
        done_count=done_so_far,
        current_key="ALL_DONE" if done_so_far >= total_target else "PAUSED_SAFE",
        status=final_status,
        algo_progress=f"{done_so_far}/{total_target}",
    )
    if done_so_far < total_target:
        print(
            f"[SAFE CHECKPOINT PAUSE] Saved {done_so_far}/{total_target} samples + partial checkpoints in {ckpt_root}",
            flush=True,
        )
    return written
