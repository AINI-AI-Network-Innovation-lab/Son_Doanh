"""Merge authoritative T123 accuracies (550 rows), T4-T6 accuracies from All-12 (550 rows), and privacy-safe client signals.

Produces:
  1. `results/data_signal_and_accuracy_labels.jsonl`: 550 canonical rows ordered by `(combo_id 0..54, seed)`,
     taking `A_1..A_6` (`T1-T3`) authoritatively from `results/raw_runs/t123_sessions/session_1..5.jsonl` (all 550 rows) and
     `A_7..A_12` (`T4-T6`) authoritatively from `results/raw_runs/all12_550.jsonl` (all 550 rows), paired with ONLY
     privacy-safe client data signals (`data_signals`, `data_signals_summary`, `signal_names`) and ZERO raw
     `client_label_counts` or legacy `Y_t123` leakage.
  2. `results/data_signal_and_accuracy_labels_summary.json`: comprehensive 12-algorithm leaderboard, win counts,
     per-transform & per-partition top algorithms, and dataset privacy/integrity audit checks.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import sys
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
VENV_SITE = REPO_ROOT / ".venv" / "Lib" / "site-packages"
for _p in (str(REPO_ROOT), str(VENV_SITE)):
    if pathlib.Path(_p).exists() and _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np

from common.dynamic_data import PARTITION_LIST, TRANSFORM_LIST
from llm_selector.algo_catalog import (
    ALGO_CATALOG,
    ALL12_BY_ID,
    ALL12_CATALOG,
    DEFAULT_10_SEEDS,
    T456_CATALOG,
    build_55_combos,
    get_algo_index_map,
)
from llm_selector.t456_runner import discover_jsonl_files

FORBIDDEN_PRIVACY_KEYS: frozenset[str] = frozenset(
    {
        "client_label_counts",
        "label_counts",
        "Y",
        "Y_t123",
        "Y_full",
    }
)


def compute_x_summary(
    x_signals: list[list[float]],
    signal_names: list[str],
    digits: int = 4,
) -> dict[str, dict[str, float]]:
    """Compute cross-client `{mean, std, min, max}` summary across `K` clients for each signal."""
    if len(x_signals) != len(signal_names):
        raise ValueError(
            f"X_signals row count ({len(x_signals)}) != signal_names length ({len(signal_names)})"
        )
    summary: dict[str, dict[str, float]] = {}
    for sig_name, row in zip(signal_names, x_signals):
        arr = np.asarray(row, dtype=np.float64)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError(f"Signal row '{sig_name}' must be non-empty 1-D vector")
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Non-finite value detected in signal '{sig_name}'")
        summary[str(sig_name)] = {
            "mean": round(float(np.mean(arr)), digits),
            "std": round(float(np.std(arr, ddof=0)), digits),
            "min": round(float(np.min(arr)), digits),
            "max": round(float(np.max(arr)), digits),
        }
    return summary


def _load_keyed_jsonl(paths: list[pathlib.Path]) -> dict[str, dict[str, Any]]:
    """Load JSONL records from `paths` indexed by canonical `sample_key`."""
    by_key: dict[str, dict[str, Any]] = {}
    for p in paths:
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line_no, raw in enumerate(f, start=1):
                line = raw.strip()
                if not line:
                    continue
                obj = json.loads(line)
                key = str(
                    obj.get(
                        "sample_key",
                        f"{obj['partition_name']}__{obj['transform_name']}__seed{obj['seed']}",
                    )
                )
                by_key[key] = obj
    return by_key


def _normalize_x_signals(
    raw_x: list[list[float]],
    signal_names: list[str],
    num_clients: int,
    digits: int = 6,
) -> list[list[float]]:
    """Ensure `X_signals` has shape `[D_sig, K]`, all finite floats rounded to `digits`."""
    d_sig = len(signal_names)
    if d_sig == 0:
        raise ValueError("signal_names cannot be empty")
    arr = np.asarray(raw_x, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"X_signals must be 2-D, got shape {arr.shape}")
    if arr.shape == (d_sig, num_clients):
        pass
    elif arr.shape == (num_clients, d_sig) and d_sig != num_clients:
        arr = arr.T
    else:
        raise ValueError(
            f"X_signals shape {arr.shape} does not match (D_sig={d_sig}, K={num_clients})"
        )
    if not bool(np.all(np.isfinite(arr))):
        bad_idx = np.argwhere(~np.isfinite(arr)).tolist()
        raise ValueError(f"Non-finite entries in X_signals at indices {bad_idx[:5]}")
    return [[round(float(v), digits) for v in row] for row in arr.tolist()]


def _check_all_finite_recursive(obj: Any) -> int:
    """Count any NaN or Inf float values anywhere inside a nested JSON-serializable structure."""
    bad = 0
    if isinstance(obj, float):
        if not math.isfinite(obj):
            bad += 1
    elif isinstance(obj, dict):
        for v in obj.values():
            bad += _check_all_finite_recursive(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            bad += _check_all_finite_recursive(v)
    return bad


def _build_subset_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize 12-algorithm accuracies and winners over a slice of samples (e.g., one transform or partition)."""
    mat = np.asarray([r["accuracy_mean"] for r in rows], dtype=np.float64)  # [N, 12]
    wins = collections.Counter(str(r["best_algo_name"]) for r in rows)
    mean_by_algo = {
        ALL12_CATALOG[i].name: round(float(np.mean(mat[:, i])), 6)
        for i in range(len(ALL12_CATALOG))
    }
    sorted_by_acc = sorted(mean_by_algo.items(), key=lambda kv: (-kv[1], kv[0]))
    oracle_mean = round(float(np.mean(np.max(mat, axis=1))), 6)
    return {
        "num_samples": len(rows),
        "oracle_mean_acc": oracle_mean,
        "best_avg_algo_name": sorted_by_acc[0][0],
        "best_avg_mean_acc": sorted_by_acc[0][1],
        "most_frequent_top1_winner": wins.most_common(1)[0][0] if wins else "",
        "top1_win_counts": dict(wins.most_common()),
        "top3_by_mean_acc": [
            {"algo_name": name, "avg_mean_acc": acc} for name, acc in sorted_by_acc[:3]
        ],
        "algo_mean_acc": mean_by_algo,
    }


def merge_final_dataset(
    signals_source: pathlib.Path | list[pathlib.Path] | list[dict[str, Any]],
    t123_dir_or_files: pathlib.Path | list[pathlib.Path],
    all12_file_or_files: pathlib.Path | list[pathlib.Path],
    output_jsonl: pathlib.Path,
    summary_json: pathlib.Path | None = None,
    expected_seeds: list[int] | None = None,
    cross_check_tol: float = 1e-6,
    strict_full_grid: bool = True,
) -> dict[str, Any]:
    """Merge T123, All-12, and privacy-safe `data_signals` into `data_signal_and_accuracy_labels.jsonl`."""
    if isinstance(signals_source, list) and signals_source and isinstance(signals_source[0], dict):
        signals_map = {str(r["sample_key"]): r for r in signals_source}  # type: ignore[index]
    elif isinstance(signals_source, list):
        signals_map = _load_keyed_jsonl([pathlib.Path(p) for p in signals_source])  # type: ignore[arg-type]
    else:
        signals_map = _load_keyed_jsonl(discover_jsonl_files(signals_source))

    t123_paths = (
        [pathlib.Path(p) for p in t123_dir_or_files]
        if isinstance(t123_dir_or_files, list)
        else discover_jsonl_files(t123_dir_or_files)
    )
    all12_paths = (
        [pathlib.Path(p) for p in all12_file_or_files]
        if isinstance(all12_file_or_files, list)
        else discover_jsonl_files(all12_file_or_files)
    )

    t123_map = _load_keyed_jsonl(t123_paths)
    all12_map = _load_keyed_jsonl(all12_paths)

    seeds = list(expected_seeds) if expected_seeds is not None else sorted(DEFAULT_10_SEEDS)
    combos = build_55_combos()
    algo_index_map_12 = get_algo_index_map(ALL12_CATALOG)

    merged_rows: list[dict[str, Any]] = []
    missing_t123: list[str] = []
    missing_all12: list[str] = []
    missing_signals: list[str] = []

    t123_authoritative_count = 0
    t123_exact_parity_count = 0
    t123_refreshed_over_all12_keys: list[str] = []
    t123_from_all12_fallback_count = 0
    max_t123_parity_diff = 0.0
    canonical_signal_names: list[str] | None = None

    for combo in combos:
        p_name = str(combo["partition_name"])
        t_name = str(combo["transform_name"])
        c_id = int(combo["combo_id"])
        sess_id = int(combo["session_id"])

        for sd in sorted(int(s) for s in seeds):
            s_key = f"{p_name}__{t_name}__seed{sd}"
            r12 = all12_map.get(s_key)
            rsig = signals_map.get(s_key)
            if r12 is None:
                missing_all12.append(s_key)
                continue
            if rsig is None:
                missing_signals.append(s_key)
                continue

            num_clients = int(r12.get("num_clients", rsig.get("num_clients", 10)))
            model_name = str(r12.get("model_name", "resnet20"))

            sig_names = [str(x) for x in rsig["signal_names"]]
            if canonical_signal_names is None:
                canonical_signal_names = sig_names
            elif sig_names != canonical_signal_names:
                raise ValueError(
                    f"Inconsistent signal_names on {s_key}: {sig_names} != {canonical_signal_names}"
                )

            raw_sig_in = rsig["data_signals"] if "data_signals" in rsig else rsig["X_signals"]
            clean_x = _normalize_x_signals(
                raw_x=raw_sig_in,
                signal_names=sig_names,
                num_clients=num_clients,
                digits=6,
            )
            x_summary = compute_x_summary(clean_x, sig_names, digits=4)

            # 1) Authoritative T1-T3 (A_1..A_6) from results/raw_runs/t123_sessions/session_1..5.jsonl for all 550 rows
            r123 = t123_map.get(s_key)
            r12_a_t123 = [float(x) for x in (r12.get("A_t123") or r12["A_mean"][:6])]
            r12_pc_t123 = [[float(v) for v in row] for row in r12["A_per_client"][:6]]

            if r123 is not None and len(r123.get("A_mean", [])) == len(ALGO_CATALOG):
                a_t123 = [float(x) for x in r123["A_mean"]]
                pc_t123 = [[round(float(v), 6) for v in row] for row in r123["A_per_client"]]
                stop_t123 = [int(x) for x in r123["stopped_rounds"]]
                best_r_t123 = [int(x) for x in r123["best_rounds"]]
                t123_authoritative_count += 1

                diff_mean = float(np.max(np.abs(np.asarray(a_t123) - np.asarray(r12_a_t123))))
                diff_pc = float(np.max(np.abs(np.asarray(pc_t123) - np.asarray(r12_pc_t123))))
                if diff_mean <= cross_check_tol and diff_pc <= cross_check_tol:
                    t123_exact_parity_count += 1
                    max_t123_parity_diff = max(max_t123_parity_diff, diff_mean, diff_pc)
                else:
                    # Authoritative t123_sessions overrides G4 fallback values (e.g. combo 54 seeds 404..909)
                    t123_refreshed_over_all12_keys.append(s_key)
            else:
                missing_t123.append(s_key)
                a_t123 = r12_a_t123
                pc_t123 = [[round(float(v), 6) for v in row] for row in r12_pc_t123]
                stop_t123 = [int(x) for x in r12["stopped_rounds"][:6]]
                best_r_t123 = [int(x) for x in r12["best_rounds"][:6]]
                t123_from_all12_fallback_count += 1

            # 2) Authoritative T4-T6 (A_7..A_12) from all12_550.jsonl for all 550 rows
            a_t456 = [float(x) for x in (r12.get("A_t456") or r12["A_mean"][6:12])]
            pc_t456 = [[round(float(v), 6) for v in row] for row in r12["A_per_client"][6:12]]
            stop_t456 = [
                int(x) for x in (r12.get("stopped_rounds_t456") or r12["stopped_rounds"][6:12])
            ]
            best_r_t456 = [
                int(x) for x in (r12.get("best_rounds_t456") or r12["best_rounds"][6:12])
            ]

            if len(a_t123) != len(ALGO_CATALOG) or len(a_t456) != len(T456_CATALOG):
                raise ValueError(
                    f"Incomplete accuracy vectors on {s_key}: len(T123)={len(a_t123)}, len(T456)={len(a_t456)}"
                )

            a_mean = [round(float(x), 6) for x in (a_t123 + a_t456)]
            a_per_client = pc_t123 + pc_t456
            stopped_rounds = stop_t123 + stop_t456
            best_rounds = best_r_t123 + best_r_t456

            if len(a_per_client) != 12 or any(len(row) != num_clients for row in a_per_client):
                raise ValueError(f"Invalid A_per_client shape on {s_key}")
            if len(stopped_rounds) != 12 or len(best_rounds) != 12:
                raise ValueError(f"Invalid rounds length on {s_key}")

            ranked_positions = sorted(range(len(ALL12_CATALOG)), key=lambda i: (-a_mean[i], i))
            algo_ranking_desc = [int(ALL12_CATALOG[i].algo_id) for i in ranked_positions]
            best_algo_id = int(algo_ranking_desc[0])
            best_algo_name = str(ALL12_BY_ID[best_algo_id].name)
            top3_algo_ids = [int(aid) for aid in algo_ranking_desc[:3]]
            top3_algo_names = [str(ALL12_BY_ID[aid].name) for aid in top3_algo_ids]

            best_algo_per_client: list[int] = []
            for cid in range(num_clients):
                col = [a_per_client[m][cid] for m in range(len(ALL12_CATALOG))]
                best_pos_c = sorted(range(len(ALL12_CATALOG)), key=lambda m: (-col[m], m))[0]
                best_algo_per_client.append(int(ALL12_CATALOG[best_pos_c].algo_id))

            row: dict[str, Any] = {
                "sample_key": s_key,
                "combo_id": c_id,
                "session_id": sess_id,
                "partition_name": p_name,
                "transform_name": t_name,
                "seed": sd,
                "num_clients": num_clients,
                "model_name": model_name,
                "signal_names": sig_names,
                "data_signals": clean_x,
                "data_signals_summary": x_summary,
                "algo_index_map": algo_index_map_12,
                "accuracy_mean": a_mean,
                "accuracy_per_client": a_per_client,
                "best_algo_id": best_algo_id,
                "best_algo_name": best_algo_name,
                "top3_algo_ids": top3_algo_ids,
                "top3_algo_names": top3_algo_names,
                "algo_ranking_desc": algo_ranking_desc,
                "best_algo_per_client": best_algo_per_client,
                "stopped_rounds": stopped_rounds,
                "best_rounds": best_rounds,
            }
            merged_rows.append(row)

    expected_total = len(combos) * len(seeds)
    if strict_full_grid and (missing_all12 or missing_signals or len(merged_rows) != expected_total):
        raise RuntimeError(
            f"Incomplete 550-grid merge: merged={len(merged_rows)}/{expected_total}, "
            f"missing_all12={len(missing_all12)} ({missing_all12[:5]}), "
            f"missing_signals={len(missing_signals)} ({missing_signals[:5]})"
        )

    # Strict privacy & numerical integrity audit across every merged row
    nan_or_inf_count = 0
    forbidden_key_hits = 0
    client_label_counts_count = 0
    legacy_y_count = 0
    for r in merged_rows:
        nan_or_inf_count += _check_all_finite_recursive(r)
        if "client_label_counts" in r or "label_counts" in r:
            client_label_counts_count += 1
        if "Y" in r or "Y_t123" in r or "Y_full" in r:
            legacy_y_count += 1
        if FORBIDDEN_PRIVACY_KEYS.intersection(r.keys()):
            forbidden_key_hits += 1

    if nan_or_inf_count > 0 or forbidden_key_hits > 0:
        raise AssertionError(
            f"Integrity check failed: nan_or_inf={nan_or_inf_count}, forbidden_privacy_keys={forbidden_key_hits}"
        )

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as f:
        for r in merged_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Compute comprehensive 550-seed summary statistics
    n_rows = len(merged_rows)
    sig_names_final = canonical_signal_names or []
    d_sig = len(sig_names_final)
    n_clients = int(merged_rows[0]["num_clients"]) if merged_rows else 10

    a_mat = np.asarray([r["accuracy_mean"] for r in merged_rows], dtype=np.float64)  # [N, 12]
    stop_mat = np.asarray([r["stopped_rounds"] for r in merged_rows], dtype=np.float64)
    best_r_mat = np.asarray([r["best_rounds"] for r in merged_rows], dtype=np.float64)
    oracle_vec = np.max(a_mat, axis=1)
    oracle_t123_vec = np.max(a_mat[:, :6], axis=1)
    oracle_t456_vec = np.max(a_mat[:, 6:], axis=1)

    # Per-sample ranks (1..12) for every algorithm
    ranks_mat = np.zeros_like(a_mat, dtype=np.float64)
    for row_idx, r in enumerate(merged_rows):
        for rank_pos, aid in enumerate(r["algo_ranking_desc"], start=1):
            ranks_mat[row_idx, aid - 1] = float(rank_pos)

    top1_counter = collections.Counter(int(r["best_algo_id"]) for r in merged_rows)
    top3_counter: collections.Counter[int] = collections.Counter()
    for r in merged_rows:
        for aid in r["top3_algo_ids"]:
            top3_counter[int(aid)] += 1

    algo_stats: list[dict[str, Any]] = []
    for idx, entry in enumerate(ALL12_CATALOG):
        col = a_mat[:, idx] if n_rows > 0 else np.zeros(1, dtype=np.float64)
        regret = (oracle_vec - col) if n_rows > 0 else np.zeros(1, dtype=np.float64)
        wins = int(top1_counter.get(entry.algo_id, 0))
        t3 = int(top3_counter.get(entry.algo_id, 0))
        algo_stats.append(
            {
                "algo_id": int(entry.algo_id),
                "algo_name": entry.name,
                "group": entry.group,
                "branch": "T1-T3_Client_Signal" if entry.algo_id <= 6 else "T4-T6_Server_Geometry",
                "paper_ref": entry.paper_ref,
                "mean_acc_avg": round(float(np.mean(col)), 6),
                "mean_acc_pct": round(float(np.mean(col)) * 100.0, 2),
                "mean_acc_std": round(float(np.std(col, ddof=0)), 6),
                "mean_acc_median": round(float(np.median(col)), 6),
                "mean_acc_min": round(float(np.min(col)), 6),
                "mean_acc_max": round(float(np.max(col)), 6),
                "top1_wins": wins,
                "top1_win_rate_pct": round((wins / max(1, n_rows)) * 100.0, 2),
                "top3_count": t3,
                "top3_rate_pct": round((t3 / max(1, n_rows)) * 100.0, 2),
                "avg_rank": round(float(np.mean(ranks_mat[:, idx])) if n_rows > 0 else 0.0, 3),
                "avg_regret_to_oracle": round(float(np.mean(regret)), 6),
                "avg_best_round": round(float(np.mean(best_r_mat[:, idx])) if n_rows > 0 else 0.0, 2),
                "avg_stopped_round": round(float(np.mean(stop_mat[:, idx])) if n_rows > 0 else 0.0, 2),
            }
        )

    leaderboard_by_wins = sorted(
        algo_stats, key=lambda x: (-int(x["top1_wins"]), -float(x["mean_acc_avg"]), int(x["algo_id"]))
    )
    leaderboard_by_mean_acc = sorted(
        algo_stats, key=lambda x: (-float(x["mean_acc_avg"]), -int(x["top1_wins"]), int(x["algo_id"]))
    )
    best_fixed = leaderboard_by_mean_acc[0]

    # Signal global distribution across all 550 x K client entries
    x_stack = np.asarray([r["data_signals"] for r in merged_rows], dtype=np.float64)  # [N, D_sig, K]
    signal_global_stats: dict[str, dict[str, float]] = {}
    for s_idx, s_name in enumerate(sig_names_final):
        vals = x_stack[:, s_idx, :].reshape(-1)
        signal_global_stats[s_name] = {
            "mean": round(float(np.mean(vals)), 6),
            "std": round(float(np.std(vals, ddof=0)), 6),
            "min": round(float(np.min(vals)), 6),
            "max": round(float(np.max(vals)), 6),
        }

    # Per-transform (5 x 110) and per-partition (11 x 50) breakdowns
    per_transform_summary: dict[str, Any] = {}
    for t_name, _ in TRANSFORM_LIST:
        sub = [r for r in merged_rows if r["transform_name"] == t_name]
        if sub:
            per_transform_summary[t_name] = _build_subset_summary(sub)

    per_partition_summary: dict[str, Any] = {}
    for p_name, _ in PARTITION_LIST:
        sub = [r for r in merged_rows if r["partition_name"] == p_name]
        if sub:
            per_partition_summary[p_name] = _build_subset_summary(sub)

    per_combo_top_algo: list[dict[str, Any]] = []
    for combo in combos:
        c_id = int(combo["combo_id"])
        sub = [r for r in merged_rows if r["combo_id"] == c_id]
        if not sub:
            continue
        sub_sum = _build_subset_summary(sub)
        per_combo_top_algo.append(
            {
                "combo_id": c_id,
                "session_id": int(combo["session_id"]),
                "partition_name": combo["partition_name"],
                "transform_name": combo["transform_name"],
                "num_seeds": len(sub),
                "oracle_mean_acc": sub_sum["oracle_mean_acc"],
                "best_avg_algo_name": sub_sum["best_avg_algo_name"],
                "best_avg_mean_acc": sub_sum["best_avg_mean_acc"],
                "most_frequent_top1_winner": sub_sum["most_frequent_top1_winner"],
                "top1_win_counts": sub_sum["top1_win_counts"],
            }
        )

    t456_beats_t123 = int(np.sum(oracle_t456_vec > oracle_t123_vec + 1e-6))
    t123_beats_t456 = int(np.sum(oracle_t123_vec > oracle_t456_vec + 1e-6))
    ties_t123_t456 = int(n_rows - t456_beats_t123 - t123_beats_t456)

    summary: dict[str, Any] = {
        "dataset_file": str(output_jsonl.name),
        "integrity_checks": {
            "total_rows": n_rows,
            "expected_rows": expected_total,
            "complete_550_grid": bool(n_rows == expected_total),
            "num_combos": len(combos),
            "num_seeds_per_combo": len(seeds),
            "seeds": seeds,
            "num_clients": n_clients,
            "num_signals": d_sig,
            "num_algorithms": len(ALL12_CATALOG),
            "t123_authoritative_rows": t123_authoritative_count,
            "t456_authoritative_rows": n_rows,
            "t123_exact_parity_with_all12_rows": t123_exact_parity_count,
            "t123_vs_all12_parity_max_abs_diff": round(max_t123_parity_diff, 10),
            "t123_refreshed_over_all12_fallback_rows": len(t123_refreshed_over_all12_keys),
            "t123_refreshed_sample_keys": t123_refreshed_over_all12_keys,
            "t123_missing_fallback_to_all12_rows": t123_from_all12_fallback_count,
            "nan_or_inf_count": nan_or_inf_count,
            "client_label_counts_present_count": client_label_counts_count,
            "legacy_Y_t123_present_count": legacy_y_count,
            "privacy_safe_verified": bool(
                client_label_counts_count == 0 and legacy_y_count == 0 and forbidden_key_hits == 0
            ),
        },
        "row_schema": {
            "sample_key": "str ('{partition_name}__{transform_name}__seed{seed}')",
            "combo_id": "int (0..54)",
            "session_id": "int (1..5)",
            "partition_name": "str (11 horizontal Non-IID partitioners)",
            "transform_name": "str (5 post-partition feature/label transforms)",
            "seed": "int in [42, 101, 202, 303, 404, 505, 606, 707, 808, 909]",
            "num_clients": f"int ({n_clients})",
            "model_name": "str ('resnet20')",
            "signal_names": f"list[str] (len={d_sig})",
            "data_signals": f"list[list[float]] ([{d_sig} x {n_clients}] privacy-safe client signals at t=0, rounded 6 digits)",
            "data_signals_summary": "dict[signal_name, {mean, std, min, max}] across K clients (rounded 4 digits)",
            "algo_index_map": "dict[str, str] ('1': 'FedDisco' .. '12': 'ShapFed-WA')",
            "accuracy_mean": "list[float] (len=12 converged mean client validation accuracies across T1..T6)",
            "accuracy_per_client": f"list[list[float]] ([12 x {n_clients}] per-client converged validation accuracies)",
            "best_algo_id": "int (1..12)",
            "best_algo_name": "str",
            "top3_algo_ids": "list[int] (len=3)",
            "top3_algo_names": "list[str] (len=3)",
            "algo_ranking_desc": "list[int] (len=12, best to worst algo_id)",
            "best_algo_per_client": f"list[int] (len={n_clients}, per-client best algo_id in 1..12)",
            "stopped_rounds": "list[int] (len=12, early-stopping round with patience=5)",
            "best_rounds": "list[int] (len=12, peak validation round)",
        },
        "signal_names": sig_names_final,
        "signal_global_stats": signal_global_stats,
        "oracle_and_branch_comparison": {
            "oracle_all12_mean_acc": round(float(np.mean(oracle_vec)), 6),
            "oracle_all12_mean_acc_pct": round(float(np.mean(oracle_vec)) * 100.0, 2),
            "oracle_t123_only_mean_acc": round(float(np.mean(oracle_t123_vec)), 6),
            "oracle_t123_only_mean_acc_pct": round(float(np.mean(oracle_t123_vec)) * 100.0, 2),
            "oracle_t456_only_mean_acc": round(float(np.mean(oracle_t456_vec)), 6),
            "oracle_t456_only_mean_acc_pct": round(float(np.mean(oracle_t456_vec)) * 100.0, 2),
            "best_single_fixed_algo_id": best_fixed["algo_id"],
            "best_single_fixed_algo_name": best_fixed["algo_name"],
            "best_single_fixed_mean_acc": best_fixed["mean_acc_avg"],
            "best_single_fixed_mean_acc_pct": best_fixed["mean_acc_pct"],
            "oracle_gain_over_best_fixed_pct_pts": round(
                (float(np.mean(oracle_vec)) - float(best_fixed["mean_acc_avg"])) * 100.0, 2
            ),
            "t456_beats_t123_count": t456_beats_t123,
            "t456_beats_t123_pct": round((t456_beats_t123 / max(1, n_rows)) * 100.0, 2),
            "t123_beats_t456_count": t123_beats_t456,
            "t123_beats_t456_pct": round((t123_beats_t456 / max(1, n_rows)) * 100.0, 2),
            "ties_t123_t456_count": ties_t123_t456,
        },
        "winner_distribution_top1": {
            entry["algo_name"]: int(entry["top1_wins"]) for entry in leaderboard_by_wins
        },
        "algorithms_by_id": algo_stats,
        "leaderboard_by_top1_wins": leaderboard_by_wins,
        "leaderboard_by_mean_acc": leaderboard_by_mean_acc,
        "per_transform_summary": per_transform_summary,
        "per_partition_summary": per_partition_summary,
        "per_combo_top_algo": per_combo_top_algo,
    }

    if summary_json is not None:
        summary_json.parent.mkdir(parents=True, exist_ok=True)
        summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge T123 accuracies, All-12 accuracies, and privacy-safe client signals into 550-seed LLM dataset"
    )
    parser.add_argument(
        "--signals-file",
        type=str,
        default=str(REPO_ROOT / "results" / "client_signals_550.jsonl"),
        help="Path to extracted privacy-safe client signals JSONL (550 rows)",
    )
    parser.add_argument(
        "--t123-dir",
        type=str,
        default=str(REPO_ROOT / "results" / "raw_runs" / "t123_sessions"),
        help="Directory or file containing authoritative T1-T2-T3 session JSONLs (550 rows)",
    )
    parser.add_argument(
        "--all12-file",
        type=str,
        default=str(REPO_ROOT / "results" / "raw_runs" / "all12_550.jsonl"),
        help="Path to all12_550.jsonl containing T4-T6 convergence accuracies for all 550 rows",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(REPO_ROOT / "results" / "data_signal_and_accuracy_labels.jsonl"),
        help="Output merged privacy-safe 12-algorithm JSONL dataset path",
    )
    parser.add_argument(
        "--summary-output",
        type=str,
        default=str(REPO_ROOT / "results" / "data_signal_and_accuracy_labels_summary.json"),
        help="Output summary JSON path",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow merging fewer than 550 samples (for smoke tests)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_jsonl = pathlib.Path(args.output)
    sum_json = pathlib.Path(args.summary_output) if args.summary_output else None

    summary = merge_final_dataset(
        signals_source=pathlib.Path(args.signals_file),
        t123_dir_or_files=pathlib.Path(args.t123_dir),
        all12_file_or_files=pathlib.Path(args.all12_file),
        output_jsonl=out_jsonl,
        summary_json=sum_json,
        strict_full_grid=not args.allow_partial,
    )
    ic = summary["integrity_checks"]
    orc = summary["oracle_and_branch_comparison"]
    print(
        f"[MERGE OK] {ic['total_rows']}/{ic['expected_rows']} rows | "
        f"D_sig={ic['num_signals']} | K={ic['num_clients']} | "
        f"T123_authoritative={ic['t123_authoritative_rows']} "
        f"(parity={ic['t123_exact_parity_with_all12_rows']}, refreshed={ic['t123_refreshed_over_all12_fallback_rows']}) | "
        f"T456_authoritative={ic['t456_authoritative_rows']} | "
        f"NaNs={ic['nan_or_inf_count']} | label_counts={ic['client_label_counts_present_count']}"
    )
    print(
        f"[ORACLE 12-ALGO] Oracle={orc['oracle_all12_mean_acc_pct']:.2f}% | "
        f"Best fixed ({orc['best_single_fixed_algo_name']})={orc['best_single_fixed_mean_acc_pct']:.2f}% | "
        f"T4-T6 beats T1-T3 on {orc['t456_beats_t123_count']}/{ic['total_rows']} ({orc['t456_beats_t123_pct']:.2f}%) samples"
    )
    print(f"Saved dataset -> {out_jsonl}")
    if sum_json is not None:
        print(f"Saved summary -> {sum_json}")


if __name__ == "__main__":
    main()
