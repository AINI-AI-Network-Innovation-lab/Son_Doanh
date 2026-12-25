"""Fast signal-only CLI (`t = 0`, zero neural-network convergence training) across all 55 combos x 10 seeds = 550 samples.

Features:
  - Preserves 100% original seeds `[42, 101, 202, 303, 404, 505, 606, 707, 808, 909]` and exact 80/20 client splits.
  - Groups pending tasks by `(partition_name, seed)` so each client partition is computed once across all 5 transforms,
    executing on CUDA GPU when available (Colab G4 RTX PRO 6000 Blackwell) or isolated multi-process CPU workers.
  - Automatic checkpoint/resume from existing `--output` JSONL + canonical sorting by `(combo_id, seed)` on completion.
  - Optional `--merge-accuracies` flag (`--t123-dir` and `--all12-file`) to produce the final privacy-safe 12-algorithm
    dataset `data_signal_and_accuracy_labels.jsonl` and `data_signal_and_accuracy_labels_summary.json` in a single command.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import math
import multiprocessing as mp
import os
import pathlib
import sys
import time
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
VENV_SITE = REPO_ROOT / ".venv" / "Lib" / "site-packages"
_extra_paths: list[str] = []
for _p in (str(REPO_ROOT), str(VENV_SITE)):
    if pathlib.Path(_p).exists():
        _extra_paths.append(_p)
        if _p not in sys.path:
            sys.path.insert(0, _p)
_cur_py_path = os.environ.get("PYTHONPATH", "")
os.environ["PYTHONPATH"] = os.pathsep.join(_extra_paths + ([_cur_py_path] if _cur_py_path else []))

if "--offline" in sys.argv:
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch

from common.dynamic_data import (
    PARTITION_REGISTRY,
    TRANSFORM_REGISTRY,
    load_base_cifar10_train,
    validate_partition_output,
    validate_transform_output,
)
from experiments.merge_final_llm_dataset import compute_x_summary, merge_final_dataset
from llm_selector.algo_catalog import DEFAULT_10_SEEDS, build_55_combos
from llm_selector.client_signals import (
    DEFAULT_CLIENT_SKETCH_SEED,
    PUBLIC_RFF_SEED,
    SIGNAL_NAMES,
    _get_public_rff_omega,
    extract_client_signals_from_splits,
    extract_sample_client_signals,
)


def _resolve_device(requested: str) -> torch.device:
    req = requested.strip().lower()
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if req == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested --device cuda, but torch.cuda.is_available() is False")
    return torch.device(req)


def _resolve_workers(requested: str, device: torch.device, num_bundles: int) -> int:
    if num_bundles <= 1:
        return 1
    req = str(requested).strip().lower()
    if req not in ("auto", "0", ""):
        return max(1, min(int(req), num_bundles))
    if device.type == "cuda":
        # Single GPU process keeps CIFAR-10 in memory and runs all 550 samples on CUDA in ~15-25s
        return 1
    cores = os.cpu_count() or 4
    if os.name == "nt":
        # Shared-memory threads avoid Windows pagefile commit exhaustion from spawning multiple torch DLLs
        return max(1, min(4, num_bundles))
    return max(1, min(min(8, max(2, cores // 2)), num_bundles))


def _compute_train_indices(
    partition_name: str,
    seed: int,
    num_partitions: int,
    alpha: float,
    test_size: float,
    subsample_ratio: float,
) -> list[np.ndarray]:
    """Compute exact 80% per-client train index arrays matching `build_combo_client_data`."""
    _, y_all, feats_all = load_base_cifar10_train()
    raw_parts = PARTITION_REGISTRY[partition_name](
        y_all, feats_all, int(num_partitions), int(seed), {"alpha": float(alpha)}
    )
    parts = validate_partition_output(
        raw_parts, num_partitions=int(num_partitions), n_total=len(y_all), name=partition_name
    )

    tr_indices: list[np.ndarray] = []
    for cid in range(int(num_partitions)):
        c_idx = parts[cid]
        rng_split = np.random.default_rng(int(seed) + cid * 17)
        perm_idx = rng_split.permutation(c_idx)
        if 0.0 < subsample_ratio < 1.0:
            keep = max(8, int(round(len(perm_idx) * subsample_ratio)))
            perm_idx = perm_idx[:keep]

        n_val = max(1, int(round(len(perm_idx) * test_size)))
        if len(perm_idx) - n_val < 2:
            n_val = max(0, len(perm_idx) - 2)
        tr_indices.append(perm_idx[n_val:])
    return tr_indices


def invoke_client_signal_extractor(
    partition_name: str,
    transform_name: str,
    seed: int,
    num_partitions: int = 10,
    alpha: float = 0.3,
    test_size: float = 0.2,
    subsample_ratio: float = 1.0,
    device: torch.device | str = "cpu",
    precomputed_tr_indices: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Extract validated 15 privacy-safe client signals (`[15 x K]`) matching `extract_sample_client_signals` bit-for-bit."""
    dev_obj = torch.device(device) if isinstance(device, str) else device
    if precomputed_tr_indices is None:
        res = extract_sample_client_signals(
            partition_name=partition_name,
            transform_name=transform_name,
            seed=int(seed),
            num_partitions=int(num_partitions),
            alpha=float(alpha),
            test_size=float(test_size),
            subsample_ratio=float(subsample_ratio),
            device=dev_obj,
        )
    else:
        imgs_all, y_all, _ = load_base_cifar10_train()
        tf_fn = TRANSFORM_REGISTRY[transform_name]
        splits: list[tuple[torch.Tensor, np.ndarray]] = []
        for cid, tr_idx in enumerate(precomputed_tr_indices):
            raw_tr_imgs = imgs_all[tr_idx].clone()
            raw_tr_lbls = y_all[tr_idx].copy()
            tr_imgs, tr_lbls = validate_transform_output(
                *tf_fn(raw_tr_imgs, raw_tr_lbls, cid, int(num_partitions), int(seed)),
                expected_shape=tuple(raw_tr_imgs.shape),
                name=transform_name,
            )
            splits.append((tr_imgs, tr_lbls))

        res = extract_client_signals_from_splits(
            client_splits=splits,
            num_classes=10,
            device=dev_obj,
            public_rff_seed=PUBLIC_RFF_SEED,
            client_sketch_seed=DEFAULT_CLIENT_SKETCH_SEED + int(seed),
            round_digits=6,
            summary_digits=4,
        )

    sig_names_str = [str(s) for s in res.get("signal_names", SIGNAL_NAMES)]
    raw_sig_mat = res["data_signals"] if "data_signals" in res else res["X_signals"]
    clean_x = [[round(float(v), 6) for v in row] for row in raw_sig_mat]
    for r_idx, row in enumerate(clean_x):
        if len(row) != int(num_partitions):
            raise ValueError(
                f"Signal row {r_idx} length {len(row)} != num_partitions={num_partitions}"
            )
        if any(not math.isfinite(v) for v in row):
            raise ValueError(f"Non-finite signal in row {r_idx} ('{sig_names_str[r_idx]}')")

    sig_summary = compute_x_summary(clean_x, sig_names_str, digits=4)
    return {
        "signal_names": sig_names_str,
        "data_signals": clean_x,
        "data_signals_summary": sig_summary,
    }


def _extract_partition_seed_bundle(bundle: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute `(partition_name, seed)` indices once and extract all transforms in `bundle`."""
    first = bundle[0]
    tr_indices = _compute_train_indices(
        partition_name=first["partition_name"],
        seed=int(first["seed"]),
        num_partitions=int(first["num_partitions"]),
        alpha=float(first["alpha"]),
        test_size=float(first["test_size"]),
        subsample_ratio=float(first["subsample_ratio"]),
    )
    results: list[dict[str, Any]] = []
    for task in bundle:
        t0 = time.perf_counter()
        extracted = invoke_client_signal_extractor(
            partition_name=task["partition_name"],
            transform_name=task["transform_name"],
            seed=int(task["seed"]),
            num_partitions=int(task["num_partitions"]),
            alpha=float(task["alpha"]),
            test_size=float(task["test_size"]),
            subsample_ratio=float(task["subsample_ratio"]),
            device=task["device_str"],
            precomputed_tr_indices=tr_indices,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        results.append(
            {
                "sample_key": task["sample_key"],
                "combo_id": int(task["combo_id"]),
                "session_id": int(task["session_id"]),
                "partition_name": task["partition_name"],
                "transform_name": task["transform_name"],
                "seed": int(task["seed"]),
                "num_clients": int(task["num_partitions"]),
                "signal_names": extracted["signal_names"],
                "data_signals": extracted["data_signals"],
                "data_signals_summary": extracted["data_signals_summary"],
                "elapsed_ms": elapsed_ms,
            }
        )
    return results


def _worker_init(threads_per_worker: int) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", str(threads_per_worker))
    os.environ.setdefault("MKL_NUM_THREADS", str(threads_per_worker))
    torch.set_num_threads(max(1, int(threads_per_worker)))
    load_base_cifar10_train()
    _get_public_rff_omega()


def _load_existing_valid_signals(path: pathlib.Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    valid: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                s_key = str(obj["sample_key"])
                x_sig = obj.get("data_signals") or obj.get("X_signals", [])
                s_names = obj.get("signal_names", [])
                if s_key and s_names and len(x_sig) == len(s_names):
                    if "data_signals" not in obj:
                        obj["data_signals"] = x_sig
                    if "data_signals_summary" not in obj and "X_summary" in obj:
                        obj["data_signals_summary"] = obj.pop("X_summary")
                    obj.pop("X_signals", None)
                    valid[s_key] = obj
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
    return valid


def run_signal_extraction_grid(
    output_jsonl: pathlib.Path,
    session_id: int | None = None,
    combo_start: int | None = None,
    combo_end: int | None = None,
    seeds: list[int] | None = None,
    num_partitions: int = 10,
    alpha: float = 0.3,
    test_size: float = 0.2,
    subsample_ratio: float = 1.0,
    device_str: str = "auto",
    workers: str = "auto",
    resume: bool = True,
) -> list[dict[str, Any]]:
    """Extract privacy-safe `X_signals` across target combos x seeds with checkpointing & canonical ordering."""
    all_combos = build_55_combos()
    if session_id is not None:
        combos = [c for c in all_combos if int(c["session_id"]) == int(session_id)]
    elif combo_start is not None or combo_end is not None:
        lo = 0 if combo_start is None else max(0, int(combo_start))
        hi = len(all_combos) if combo_end is None else min(len(all_combos), int(combo_end))
        combos = all_combos[lo:hi]
    else:
        combos = all_combos

    seed_list = sorted(int(s) for s in (seeds if seeds is not None else DEFAULT_10_SEEDS))
    device = _resolve_device(device_str)

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if not resume and output_jsonl.exists():
        output_jsonl.unlink()

    existing_by_key = _load_existing_valid_signals(output_jsonl) if resume else {}

    bundles_by_ps: dict[tuple[str, int], list[dict[str, Any]]] = collections.defaultdict(list)
    target_keys: list[str] = []
    pending_count = 0
    for c in combos:
        for sd in seed_list:
            s_key = f"{c['partition_name']}__{c['transform_name']}__seed{sd}"
            target_keys.append(s_key)
            if s_key in existing_by_key:
                continue
            pending_count += 1
            bundles_by_ps[(str(c["partition_name"]), int(sd))].append(
                {
                    "sample_key": s_key,
                    "combo_id": int(c["combo_id"]),
                    "session_id": int(c["session_id"]),
                    "partition_name": str(c["partition_name"]),
                    "transform_name": str(c["transform_name"]),
                    "seed": int(sd),
                    "num_partitions": int(num_partitions),
                    "alpha": float(alpha),
                    "test_size": float(test_size),
                    "subsample_ratio": float(subsample_ratio),
                    "device_str": str(device),
                }
            )

    bundle_list = list(bundles_by_ps.values())
    total_target = len(target_keys)
    already_done = total_target - pending_count
    n_workers = _resolve_workers(workers, device=device, num_bundles=len(bundle_list))
    dev_label = (
        f"CUDA ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "CPU"
    )
    print(
        f"[CLIENT SIGNALS t=0] Device: {dev_label} | Target: {total_target} samples | "
        f"Resumed: {already_done} | Pending: {pending_count} ({len(bundle_list)} partition-seed bundles) | "
        f"Workers: {n_workers}",
        flush=True,
    )

    t_start = time.perf_counter()
    if bundle_list:
        completed_new = 0
        with output_jsonl.open("a", encoding="utf-8") as f_out:
            if n_workers <= 1:
                load_base_cifar10_train()
                _get_public_rff_omega()
                for b_idx, bundle in enumerate(bundle_list, start=1):
                    recs = _extract_partition_seed_bundle(bundle)
                    for rec in recs:
                        existing_by_key[rec["sample_key"]] = rec
                        f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    completed_new += len(recs)
                    f_out.flush()
                    os.fsync(f_out.fileno())
                    if b_idx % 5 == 0 or b_idx == len(bundle_list):
                        done_now = already_done + completed_new
                        elapsed = time.perf_counter() - t_start
                        rate = completed_new / max(1e-6, elapsed)
                        eta_s = (pending_count - completed_new) / max(1e-6, rate)
                        print(
                            f"  [{done_now:3d}/{total_target}] {recs[-1]['sample_key']} | "
                            f"{rate:5.1f} samples/s | elapsed={elapsed:4.1f}s | ETA={eta_s:4.1f}s",
                            flush=True,
                        )
            else:
                cores = os.cpu_count() or 4
                threads_per_worker = max(1, cores // n_workers)
                prev_threads = torch.get_num_threads()
                torch.set_num_threads(threads_per_worker)
                try:
                    load_base_cifar10_train()
                    _get_public_rff_omega()
                    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
                        futures = [
                            pool.submit(_extract_partition_seed_bundle, bundle)
                            for bundle in bundle_list
                        ]
                        for b_idx, fut in enumerate(concurrent.futures.as_completed(futures), start=1):
                            recs = fut.result()
                            for rec in recs:
                                existing_by_key[rec["sample_key"]] = rec
                                f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            completed_new += len(recs)
                            f_out.flush()
                            os.fsync(f_out.fileno())
                            if b_idx % 5 == 0 or b_idx == len(bundle_list):
                                done_now = already_done + completed_new
                                elapsed = time.perf_counter() - t_start
                                rate = completed_new / max(1e-6, elapsed)
                                eta_s = (pending_count - completed_new) / max(1e-6, rate)
                                print(
                                    f"  [{done_now:3d}/{total_target}] {recs[-1]['sample_key']} | "
                                    f"{rate:5.1f} samples/s | elapsed={elapsed:4.1f}s | ETA={eta_s:4.1f}s",
                                    flush=True,
                                )
                finally:
                    torch.set_num_threads(prev_threads)

    all_records = list(existing_by_key.values())
    all_records.sort(key=lambda r: (int(r["combo_id"]), int(r["seed"])))
    with output_jsonl.open("w", encoding="utf-8") as f_canon:
        for r in all_records:
            f_canon.write(json.dumps(r, ensure_ascii=False) + "\n")

    total_sec = time.perf_counter() - t_start
    print(
        f"[SIGNALS DONE] Saved {len(all_records)} canonically ordered records -> {output_jsonl} ({total_sec:.1f}s)",
        flush=True,
    )
    return [existing_by_key[k] for k in target_keys if k in existing_by_key]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract validated privacy-safe client signals (t=0) across all 55 combos x 10 seeds = 550 samples"
    )
    parser.add_argument("--session-id", type=int, choices=[1, 2, 3, 4, 5], default=None)
    parser.add_argument("--combo-start", type=int, default=0)
    parser.add_argument("--combo-end", type=int, default=55)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--num-seeds", type=int, default=10)
    parser.add_argument("--num-partitions", type=int, default=10)
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--subsample-ratio", type=float, default=1.0)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--workers", type=str, default="auto")
    parser.add_argument(
        "--output",
        type=str,
        default=str(REPO_ROOT / "results" / "client_signals_550.jsonl"),
        help="Path to write extracted 550-seed privacy-safe client signals JSONL",
    )
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoint and re-extract")
    parser.add_argument(
        "--merge-accuracies",
        action="store_true",
        help="Immediately merge extracted signals with T123 and All-12 accuracies into unified 550-seed dataset",
    )
    parser.add_argument(
        "--t123-dir",
        type=str,
        default=str(REPO_ROOT / "results" / "raw_runs" / "t123_sessions"),
        help="Authoritative T1-T2-T3 directory/file (550 rows) used when --merge-accuracies is passed",
    )
    parser.add_argument(
        "--all12-file",
        type=str,
        default=str(REPO_ROOT / "results" / "raw_runs" / "all12_550.jsonl"),
        help="All-12 accuracies JSONL (550 rows) used when --merge-accuracies is passed",
    )
    parser.add_argument(
        "--merged-output",
        type=str,
        default=str(REPO_ROOT / "results" / "data_signal_and_accuracy_labels.jsonl"),
        help="Output path for final merged privacy-safe 12-algorithm JSONL when --merge-accuracies is passed",
    )
    parser.add_argument(
        "--summary-output",
        type=str,
        default=str(REPO_ROOT / "results" / "data_signal_and_accuracy_labels_summary.json"),
        help="Output path for final summary JSON when --merge-accuracies is passed",
    )
    parser.add_argument("--offline", action="store_true", help="Offline HuggingFace cache mode")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.seeds is not None:
        seeds = [int(s) for s in args.seeds]
    elif args.num_seeds <= len(DEFAULT_10_SEEDS):
        seeds = list(DEFAULT_10_SEEDS[: args.num_seeds])
    else:
        extra = [1000 + i * 101 for i in range(args.num_seeds - len(DEFAULT_10_SEEDS))]
        seeds = list(DEFAULT_10_SEEDS) + extra

    signals_out = pathlib.Path(args.output)
    records = run_signal_extraction_grid(
        output_jsonl=signals_out,
        session_id=args.session_id,
        combo_start=args.combo_start,
        combo_end=args.combo_end,
        seeds=seeds,
        num_partitions=args.num_partitions,
        alpha=args.alpha,
        test_size=args.test_size,
        subsample_ratio=args.subsample_ratio,
        device_str=args.device,
        workers=args.workers,
        resume=not args.no_resume,
    )

    if args.merge_accuracies:
        is_full_grid = (
            args.session_id is None
            and int(args.combo_start) == 0
            and int(args.combo_end) >= 55
            and len(seeds) == len(DEFAULT_10_SEEDS)
        )
        merged_out = pathlib.Path(args.merged_output)
        sum_out = pathlib.Path(args.summary_output) if args.summary_output else None
        summary = merge_final_dataset(
            signals_source=records,
            t123_dir_or_files=pathlib.Path(args.t123_dir),
            all12_file_or_files=pathlib.Path(args.all12_file),
            output_jsonl=merged_out,
            summary_json=sum_out,
            expected_seeds=seeds,
            strict_full_grid=is_full_grid,
        )
        ic = summary["integrity_checks"]
        orc = summary["oracle_and_branch_comparison"]
        print(
            f"[MERGE COMPLETE] {ic['total_rows']}/{ic['expected_rows']} rows | "
            f"data_signals=[{ic['num_signals']} x {ic['num_clients']}] | "
            f"Oracle(12)={orc['oracle_all12_mean_acc_pct']:.2f}% | "
            f"BestFixed({orc['best_single_fixed_algo_name']})={orc['best_single_fixed_mean_acc_pct']:.2f}% -> {merged_out}",
            flush=True,
        )


if __name__ == "__main__":
    main()
