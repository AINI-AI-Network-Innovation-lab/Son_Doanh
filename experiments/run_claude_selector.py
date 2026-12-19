"""Central Evaluation & Live CIFAR-10 / CIFAR-100 FL Runner for Anthropic Claude 12-Algorithm (`T1..T6`) Selector.

Modes (`--mode`):
  1. `check-env` : Verify Python/PyTorch/CUDA status, 550-sample dataset integrity, all 12 `T1..T6`
                   strategy instantiations, and safe boolean `ANTHROPIC_API_KEY` availability.
  2. `eval`      : Offline benchmark evaluation on `results/data_signal_and_accuracy_labels.jsonl` (`stratified-55`,
                   `session-1..5`, or `all-550`) with zero-leakage `combo` or `sample` holdout.
                   Reports Top-1, Top-3, Mean Accuracy, Mean/Median Regret, Average Rank, per-transform
                   breakdown, and head-to-head comparison against Oracle + all 12 fixed `T1..T6` baselines.
  3. `fl-static` : End-to-end CIFAR-10 / CIFAR-100 FL on any static `(partition, transform)` Non-IID scenario
                   where Claude selects `a* in 1..12` at `t = 0`, compared against `FedAvg`, `MOON`,
                   and `T1..T6` algorithms.
  4. `fl-dynamic`: End-to-end CIFAR-10 / CIFAR-100 FL where `(partition_t, transform_t)` shifts every round `t`
                   and Claude dynamically switches among all 12 `T1..T6` strategies round-by-round,
                   compared directly against `FedAvg`, `MOON`, and all 12 `T1..T6` strategies.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import math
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
from flwr.app import ArrayRecord, ConfigRecord, Context, RecordDict
from flwr.supercore.task_identity import TaskIdentity

from common.dynamic_data import (
    PARTITION_REGISTRY,
    SUPPORTED_DATASETS,
    TRANSFORM_REGISTRY,
    get_dataset_num_classes,
    load_cifar10_test_fast,
    load_dynamic_cifar10_partition,
    normalize_dataset_name,
    select_round_strategy,
)
from common.models import MODEL_REGISTRY, get_model_class
from common.training import get_device, test_model
from experiments.algo12_executor import (
    ALL12_NAMES,
    VALID_DRIFT_RESET_MODES,
    DynamicClaudeStrategyRouter,
    LocalFlowerGrid,
    build_algo12_strategy_and_cfg,
    build_client_train_fn_for_algo,
    build_fedavg_baseline,
    build_iid_warmstart_weights,
    build_moon_baseline,
    build_moon_client_train_fn,
    resolve_algo_entry,
)
from llm_selector.algo_catalog import ALL12_BY_ID, ALL12_CATALOG, DEFAULT_10_SEEDS
from llm_selector.claude_client import (
    DEFAULT_CLAUDE_CACHE_PATH,
    DEFAULT_CLAUDE_MODEL,
    ClaudeAlgoSelector,
    has_claude_api_key,
)
from llm_selector.merger import load_jsonl_samples
from llm_selector.prompt_builder import resolve_default_dataset_path


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _select_eval_subset(
    all_samples: list[dict[str, Any]],
    eval_split: str,
    eval_seed: int,
    limit: int | None,
) -> list[dict[str, Any]]:
    split = eval_split.strip().lower()
    if split == "all-550":
        subset = list(all_samples)
    elif split == "stratified-55":
        by_combo: dict[int, list[dict[str, Any]]] = {}
        for s in all_samples:
            by_combo.setdefault(int(s["combo_id"]), []).append(s)
        subset = []
        for cid in sorted(by_combo):
            bucket = by_combo[cid]
            exact = [x for x in bucket if int(x.get("seed", -1)) == int(eval_seed)]
            subset.append(exact[0] if exact else bucket[0])
    elif split.startswith("session-"):
        sid = int(split.split("-", 1)[1])
        subset = [s for s in all_samples if int(s.get("session_id", -1)) == sid]
    else:
        raise ValueError(f"Unsupported --eval-split '{eval_split}'")

    if limit is not None and int(limit) > 0:
        subset = subset[: int(limit)]
    return subset


def run_check_env(args: argparse.Namespace) -> None:
    cuda_ok = torch.cuda.is_available()
    dev_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU"
    ds_path = resolve_default_dataset_path(args.dataset)
    ds_exists = ds_path.is_file()
    samples = load_jsonl_samples([ds_path]) if ds_exists else []
    claude_ok, claude_src = has_claude_api_key()

    print("=== ENVIRONMENT & 12-ALGORITHM (T1..T6) + FEDAVG + MOON READINESS CHECK ===")
    print(f"PyTorch           : {torch.__version__} | CUDA: {cuda_ok} ({dev_name})")
    print(f"Dataset 550 JSONL : {ds_path} (exists={ds_exists}, rows={len(samples)})")
    if samples:
        s0 = samples[0]
        acc_dim = len(s0.get("accuracy_mean", s0.get("A_mean", [])))
        print(
            f"Dataset schema    : signals={len(s0.get('signal_names', []))} x "
            f"clients={s0.get('num_clients')} | accuracy_mean_dim={acc_dim}"
        )

    dummy_cfg = {"num-partitions": 10, "batch-size": 64, "local-epochs": 1}
    for entry in ALL12_CATALOG:
        strat, _ = build_algo12_strategy_and_cfg(entry, dummy_cfg, seed=42)
        assert strat is not None
    print(f"T1..T6 + Baselines: 12 / 12 strategies + FedAvg + MOON OK ({', '.join(ALL12_NAMES)})")
    print(f"Active Selector   : ClaudeSelector (model={args.claude_model}, base_url={ClaudeAlgoSelector(model=args.claude_model, base_url=args.claude_base_url).base_url})")
    print(f"ANTHROPIC_API_KEY : configured={claude_ok} (source={claude_src})")


def run_offline_eval(args: argparse.Namespace) -> dict[str, Any]:
    ds_path = resolve_default_dataset_path(args.dataset)
    if not ds_path.is_file():
        raise FileNotFoundError(f"Reference dataset not found at {ds_path}")

    all_samples = load_jsonl_samples([ds_path])
    eval_samples = _select_eval_subset(
        all_samples,
        eval_split=args.eval_split,
        eval_seed=args.eval_seed,
        limit=args.limit,
    )
    if not eval_samples:
        raise ValueError("Selected evaluation subset is empty")

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = pathlib.Path(args.cache_path) if args.cache_path else DEFAULT_CLAUDE_CACHE_PATH

    selector = ClaudeAlgoSelector(
        model=args.claude_model,
        base_url=args.claude_base_url,
        entries=ALL12_CATALOG,
        temperature=args.temperature,
        thinking_budget=args.thinking_budget,
        include_predicted_scores=args.include_predicted_scores,
        use_cache=not args.no_cache,
        cache_path=cache_path,
        min_interval_sec=args.min_interval_sec,
    )

    print(
        f"=== CLAUDE 12-ALGORITHM EVALUATION | Model={selector.model} | "
        f"Split={args.eval_split} (N={len(eval_samples)}) | Holdout={args.holdout_level} | "
        f"Retrieval={args.retrieval_mode} (top_k={args.top_k_examples}) ==="
    )

    predictions: list[dict[str, Any]] = []
    file_prefix = f"claude_eval_{args.eval_split}_{args.holdout_level}"
    pred_jsonl_path = out_dir / f"{file_prefix}_predictions.jsonl"
    t_start = time.perf_counter()

    with pred_jsonl_path.open("w", encoding="utf-8") as pred_f:
        for idx, sample in enumerate(eval_samples, start=1):
            s_key = str(sample["sample_key"])
            c_id = int(sample["combo_id"])
            excl_combo = c_id if args.holdout_level == "combo" else None

            q_sig = sample["data_signals"] if "data_signals" in sample else sample["X_signals"]
            q_sum = (
                sample.get("data_signals_summary")
                if "data_signals_summary" in sample
                else sample.get("X_summary")
            )
            choice = selector.select_algorithm(
                reference_examples=all_samples,
                query_X=q_sig,
                signal_names=list(sample["signal_names"]),
                query_X_summary=q_sum,
                retrieval_mode=args.retrieval_mode,
                top_k_examples=args.top_k_examples,
                signal_repr=args.signal_repr,
                exclude_sample_key=s_key,
                exclude_combo_id=excl_combo,
                metadata={
                    "sample_key": s_key,
                    "combo_id": c_id,
                    "holdout_level": args.holdout_level,
                },
            )

            sel_id = int(choice["selected_algo_id"])
            sel_name = str(choice["selected_algo_name"])
            raw_acc = sample["accuracy_mean"] if "accuracy_mean" in sample else sample["A_mean"]
            a_vec = [float(v) for v in raw_acc]
            sel_acc = a_vec[sel_id - 1]
            oracle_acc = max(a_vec)
            regret = max(0.0, oracle_acc - sel_acc)

            ranking_desc = [int(x) for x in sample.get("algo_ranking_desc", [])]
            if not ranking_desc:
                order = sorted(range(len(a_vec)), key=lambda i: (-a_vec[i], i))
                ranking_desc = [i + 1 for i in order]
            sel_rank = ranking_desc.index(sel_id) + 1 if sel_id in ranking_desc else 12
            top1_hit = (sel_id == int(sample["best_algo_id"])) or (abs(oracle_acc - sel_acc) <= 1e-9)
            top3_ids = [int(x) for x in sample.get("top3_algo_ids", ranking_desc[:3])]
            top3_hit = sel_id in top3_ids

            rec = {
                "idx": idx,
                "model": selector.model,
                "sample_key": s_key,
                "combo_id": c_id,
                "session_id": int(sample.get("session_id", 0)),
                "partition_name": sample["partition_name"],
                "transform_name": sample["transform_name"],
                "seed": int(sample["seed"]),
                "selected_algo_id": sel_id,
                "selected_algo_name": sel_name,
                "oracle_algo_id": int(sample["best_algo_id"]),
                "oracle_algo_name": sample["best_algo_name"],
                "top3_algo_ids": top3_ids,
                "selected_acc": round(sel_acc, 6),
                "oracle_acc": round(oracle_acc, 6),
                "regret": round(regret, 6),
                "selected_rank": sel_rank,
                "top1_hit": bool(top1_hit),
                "top3_hit": bool(top3_hit),
                "A_mean": [round(x, 6) for x in a_vec],
                "cached": bool(choice["cached"]),
                "latency_sec": choice["latency_sec"],
                "usage": choice.get("usage", {}),
            }
            if "predicted_scores" in choice:
                rec["predicted_scores"] = choice["predicted_scores"]
            predictions.append(rec)
            pred_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            pred_f.flush()

            running_regret = np.mean([p["regret"] for p in predictions]) * 100.0
            running_top3 = np.mean([1.0 if p["top3_hit"] else 0.0 for p in predictions]) * 100.0
            src_tag = "CACHE" if choice["cached"] else f"{choice['latency_sec']:4.1f}s"
            print(
                f"  [{idx:3d}/{len(eval_samples):3d}] {s_key:<48} | "
                f"Claude=#{sel_id:02d} {sel_name:<10} ({sel_acc*100:5.2f}%) vs "
                f"Oracle=#{sample['best_algo_id']:02d} {sample['best_algo_name']:<10} ({oracle_acc*100:5.2f}%) | "
                f"Regret={regret*100:4.2f}% | AvgReg={running_regret:4.2f}% | Top3={running_top3:5.1f}% [{src_tag}]",
                flush=True,
            )

    total_elapsed = round(time.perf_counter() - t_start, 2)
    summary = _build_eval_summary(
        predictions,
        args=args,
        model_name=selector.model,
        elapsed_sec=total_elapsed,
    )

    summary_json_path = out_dir / f"{file_prefix}_summary.json"
    summary_json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_path = out_dir / f"{file_prefix}_leaderboard.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "rank",
            "method",
            "category",
            "mean_acc_pct",
            "mean_regret_pct",
            "median_regret_pct",
            "top1_rate_pct",
            "top3_rate_pct",
            "avg_rank",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary["leaderboard"]:
            writer.writerow({k: row[k] for k in fieldnames})

    sel_csv_path = out_dir / f"{file_prefix}_selection_table.csv"
    with sel_csv_path.open("w", newline="", encoding="utf-8") as f:
        sel_fields = [
            "idx",
            "sample_key",
            "partition_name",
            "transform_name",
            "seed",
            "selected_algo_id",
            "selected_algo_name",
            "selected_acc_pct",
            "oracle_algo_id",
            "oracle_algo_name",
            "oracle_acc_pct",
            "regret_pct",
            "selected_rank",
            "top1_hit",
            "top3_hit",
        ]
        writer = csv.DictWriter(f, fieldnames=sel_fields)
        writer.writeheader()
        for p in predictions:
            writer.writerow(
                {
                    "idx": p["idx"],
                    "sample_key": p["sample_key"],
                    "partition_name": p["partition_name"],
                    "transform_name": p["transform_name"],
                    "seed": p["seed"],
                    "selected_algo_id": p["selected_algo_id"],
                    "selected_algo_name": p["selected_algo_name"],
                    "selected_acc_pct": round(float(p["selected_acc"]) * 100.0, 2),
                    "oracle_algo_id": p["oracle_algo_id"],
                    "oracle_algo_name": p["oracle_algo_name"],
                    "oracle_acc_pct": round(float(p["oracle_acc"]) * 100.0, 2),
                    "regret_pct": round(float(p["regret"]) * 100.0, 2),
                    "selected_rank": p["selected_rank"],
                    "top1_hit": p["top1_hit"],
                    "top3_hit": p["top3_hit"],
                }
            )

    _print_eval_report(summary, summary_json_path, csv_path)
    print(f"Saved selection table -> {sel_csv_path}")
    return summary


def _build_eval_summary(
    predictions: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    model_name: str,
    elapsed_sec: float,
) -> dict[str, Any]:
    n = len(predictions)
    a_mat = np.asarray([p["A_mean"] for p in predictions], dtype=np.float64)
    oracle_accs = np.max(a_mat, axis=1)
    random_accs = np.mean(a_mat, axis=1)

    sel_accs = np.asarray([p["selected_acc"] for p in predictions], dtype=np.float64)
    sel_regrets = oracle_accs - sel_accs
    sel_ranks = np.asarray([p["selected_rank"] for p in predictions], dtype=np.float64)
    top1_hits = np.asarray([1.0 if p["top1_hit"] else 0.0 for p in predictions], dtype=np.float64)
    top3_hits = np.asarray([1.0 if p["top3_hit"] else 0.0 for p in predictions], dtype=np.float64)

    fixed_ranks = np.zeros_like(a_mat)
    for row_i in range(n):
        order = sorted(range(12), key=lambda j: (-a_mat[row_i, j], j))
        for r_pos, algo_idx in enumerate(order, start=1):
            fixed_ranks[row_i, algo_idx] = float(r_pos)

    contenders: list[dict[str, Any]] = [
        {
            "method": "Oracle (Best-of-12)",
            "category": "Upper_Bound",
            "mean_acc_pct": round(float(np.mean(oracle_accs) * 100.0), 3),
            "mean_regret_pct": 0.0,
            "median_regret_pct": 0.0,
            "top1_rate_pct": 100.0,
            "top3_rate_pct": 100.0,
            "avg_rank": 1.0,
        },
        {
            "method": f"ClaudeSelector ({model_name})",
            "category": "Claude_Selector",
            "mean_acc_pct": round(float(np.mean(sel_accs) * 100.0), 3),
            "mean_regret_pct": round(float(np.mean(sel_regrets) * 100.0), 3),
            "median_regret_pct": round(float(np.median(sel_regrets) * 100.0), 3),
            "top1_rate_pct": round(float(np.mean(top1_hits) * 100.0), 2),
            "top3_rate_pct": round(float(np.mean(top3_hits) * 100.0), 2),
            "avg_rank": round(float(np.mean(sel_ranks)), 3),
        },
        {
            "method": "UniformRandom (1/12)",
            "category": "Random_Baseline",
            "mean_acc_pct": round(float(np.mean(random_accs) * 100.0), 3),
            "mean_regret_pct": round(float(np.mean(oracle_accs - random_accs) * 100.0), 3),
            "median_regret_pct": round(float(np.median(oracle_accs - random_accs) * 100.0), 3),
            "top1_rate_pct": round(100.0 / 12.0, 2),
            "top3_rate_pct": 25.0,
            "avg_rank": 6.5,
        },
    ]

    for entry in ALL12_CATALOG:
        j = entry.algo_id - 1
        col_acc = a_mat[:, j]
        col_reg = oracle_accs - col_acc
        col_rnk = fixed_ranks[:, j]
        contenders.append(
            {
                "method": f"#{entry.algo_id:02d} {entry.name}",
                "category": entry.group,
                "mean_acc_pct": round(float(np.mean(col_acc) * 100.0), 3),
                "mean_regret_pct": round(float(np.mean(col_reg) * 100.0), 3),
                "median_regret_pct": round(float(np.median(col_reg) * 100.0), 3),
                "top1_rate_pct": round(float(np.mean(col_rnk == 1.0) * 100.0), 2),
                "top3_rate_pct": round(float(np.mean(col_rnk <= 3.0) * 100.0), 2),
                "avg_rank": round(float(np.mean(col_rnk)), 3),
            }
        )

    contenders_sorted = sorted(
        contenders,
        key=lambda r: (-r["mean_acc_pct"], r["mean_regret_pct"]),
    )
    for idx, row in enumerate(contenders_sorted, start=1):
        row["rank"] = idx

    by_transform: dict[str, list[dict[str, Any]]] = {}
    for p in predictions:
        by_transform.setdefault(str(p["transform_name"]), []).append(p)

    transform_breakdown: list[dict[str, Any]] = []
    for tf_name, rows in sorted(by_transform.items()):
        tf_mat = np.asarray([r["A_mean"] for r in rows], dtype=np.float64)
        best_fixed_idx = int(np.argmax(np.mean(tf_mat, axis=0)))
        best_fixed_entry = ALL12_BY_ID[best_fixed_idx + 1]
        best_fixed_acc = float(np.mean(tf_mat[:, best_fixed_idx]) * 100.0)
        cld_tf_acc = float(np.mean([r["selected_acc"] for r in rows]) * 100.0)
        ora_tf_acc = float(np.mean([r["oracle_acc"] for r in rows]) * 100.0)
        transform_breakdown.append(
            {
                "transform_name": tf_name,
                "num_samples": len(rows),
                "claude_mean_acc_pct": round(cld_tf_acc, 3),
                "oracle_mean_acc_pct": round(ora_tf_acc, 3),
                "claude_mean_regret_pct": round(ora_tf_acc - cld_tf_acc, 3),
                "claude_top1_pct": round(float(np.mean([1.0 if r["top1_hit"] else 0.0 for r in rows]) * 100.0), 2),
                "claude_top3_pct": round(float(np.mean([1.0 if r["top3_hit"] else 0.0 for r in rows]) * 100.0), 2),
                "best_fixed_algo_in_transform": f"#{best_fixed_entry.algo_id} {best_fixed_entry.name}",
                "best_fixed_mean_acc_pct": round(best_fixed_acc, 3),
                "claude_vs_best_fixed_delta_pct": round(cld_tf_acc - best_fixed_acc, 3),
            }
        )

    cld_counts = collections.Counter(int(p["selected_algo_id"]) for p in predictions)
    ora_counts = collections.Counter(int(p["oracle_algo_id"]) for p in predictions)
    selection_dist = [
        {
            "algo_id": e.algo_id,
            "algo_name": e.name,
            "group": e.group,
            "claude_pick_count": cld_counts.get(e.algo_id, 0),
            "oracle_win_count": ora_counts.get(e.algo_id, 0),
        }
        for e in ALL12_CATALOG
    ]

    best_single_fixed = max(
        (r for r in contenders_sorted if r["category"] not in ("Upper_Bound", "Claude_Selector", "Random_Baseline")),
        key=lambda r: r["mean_acc_pct"],
    )
    cld_row = next(r for r in contenders_sorted if r["category"] == "Claude_Selector")

    total_tokens = sum(int(p.get("usage", {}).get("total_tokens", 0)) for p in predictions)
    cache_hits = sum(1 for p in predictions if p.get("cached"))

    return {
        "config": {
            "claude_model": model_name,
            "eval_split": args.eval_split,
            "holdout_level": args.holdout_level,
            "retrieval_mode": args.retrieval_mode,
            "top_k_examples": args.top_k_examples,
            "signal_repr": args.signal_repr,
            "num_evaluated_samples": n,
        },
        "claude_metrics": {
            **cld_row,
            "best_single_fixed_method": best_single_fixed["method"],
            "best_single_fixed_mean_acc_pct": best_single_fixed["mean_acc_pct"],
            "gain_over_best_fixed_pct": round(
                cld_row["mean_acc_pct"] - best_single_fixed["mean_acc_pct"], 3
            ),
            "cache_hits": cache_hits,
            "network_calls": n - cache_hits,
            "total_tokens_uncached": total_tokens,
            "elapsed_sec": elapsed_sec,
        },
        "leaderboard": contenders_sorted,
        "transform_breakdown": transform_breakdown,
        "selection_distribution": selection_dist,
    }


def _print_eval_report(
    summary: dict[str, Any],
    summary_json_path: pathlib.Path,
    csv_path: pathlib.Path,
) -> None:
    cm = summary["claude_metrics"]
    print("\n" + "=" * 102)
    print(
        f"CLAUDE 12-ALGORITHM (T1..T6) BENCHMARK SUMMARY — "
        f"Model={summary['config']['claude_model']} | N={summary['config']['num_evaluated_samples']} | "
        f"Holdout={summary['config']['holdout_level']}"
    )
    print("=" * 102)
    print(
        f"Claude Mean Acc : {cm['mean_acc_pct']:6.3f}% | Mean Regret to Oracle: {cm['mean_regret_pct']:5.3f}% | "
        f"Top-1: {cm['top1_rate_pct']:5.2f}% | Top-3: {cm['top3_rate_pct']:5.2f}% | Avg Rank: {cm['avg_rank']:.2f}/12"
    )
    print(
        f"Best Fixed Algo : {cm['best_single_fixed_method']} ({cm['best_single_fixed_mean_acc_pct']:6.3f}%) | "
        f"Claude Delta vs Best Fixed: {cm['gain_over_best_fixed_pct']:+.3f}%"
    )
    print("-" * 102)
    print(
        f"{'Rank':<5} | {'Method':<34} | {'Category':<28} | "
        f"{'Mean Acc':>8} | {'Regret':>7} | {'Top-1':>6} | {'Top-3':>6} | {'AvgRnk':>6}"
    )
    print("-" * 102)
    for row in summary["leaderboard"]:
        print(
            f"{row['rank']:<5} | {row['method']:<34} | {row['category']:<28} | "
            f"{row['mean_acc_pct']:7.2f}% | {row['mean_regret_pct']:6.2f}% | "
            f"{row['top1_rate_pct']:5.1f}% | {row['top3_rate_pct']:5.1f}% | {row['avg_rank']:6.2f}"
        )
    print("=" * 102)
    print(f"Saved JSON summary -> {summary_json_path}")
    print(f"Saved CSV table    -> {csv_path}")


def _compute_cosine_lr(round_idx: int, total_rounds: int, lr: float, min_lr: float) -> float:
    if total_rounds <= 1:
        return float(lr)
    prog = float(round_idx - 1) / float(total_rounds - 1)
    return float(min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog)))


def run_live_fl_benchmark(args: argparse.Namespace, dynamic: bool) -> dict[str, Any]:
    ds_name = normalize_dataset_name(args.dataset_name)
    num_classes = get_dataset_num_classes(ds_name)
    device = get_device()
    set_global_seed(args.seed)
    model_cls = get_model_class(args.model, num_classes=num_classes)
    initial_sd = {k: v.detach().cpu().clone() for k, v in model_cls().state_dict().items()}
    testloader = load_cifar10_test_fast(batch_size=256, cifar_stats=False, dataset_name=ds_name)

    phase_len = int(getattr(args, "phase_len", 5))
    iid_warmup_rounds = int(getattr(args, "iid_warmup_rounds", 0))
    drift_threshold = float(getattr(args, "drift_threshold", 0.0))
    drift_reset_mode = str(getattr(args, "drift_reset_mode", "none"))
    drift_cooldown_rounds = int(getattr(args, "drift_cooldown_rounds", 0))
    eff_holdout = "none" if bool(getattr(args, "no_holdout", False)) else str(getattr(args, "holdout_level", "combo"))
    eval_metric = str(getattr(args, "eval_metric", "global_test")).strip().lower()
    if eval_metric not in ("global_test", "client_val"):
        raise ValueError(f"Unsupported eval_metric='{eval_metric}'. Use 'client_val' or 'global_test'.")

    client_val_cache: dict[tuple[str, str, str, int], list[Any]] = {}

    def _eval_round_model(ev_model: torch.nn.Module, server_round: int) -> tuple[float, float]:
        if eval_metric != "client_val":
            return test_model(ev_model, testloader, device)
        if dynamic:
            p_n, t_n, r_s = select_round_strategy(
                server_round,
                base_seed=args.seed,
                schedule_mode=args.schedule_mode,
                phase_len=phase_len,
            )
            p_ov, t_ov, eff_rnd = None, None, server_round
        else:
            p_n, t_n, r_s = args.partition, args.transform, int(args.seed)
            p_ov, t_ov, eff_rnd = args.partition, args.transform, 0
        ckey = (ds_name, p_n, t_n, int(r_s))
        if ckey not in client_val_cache:
            vloaders = []
            for cid in range(args.num_partitions):
                _, vl, _, _ = load_dynamic_cifar10_partition(
                    partition_id=cid,
                    num_partitions=args.num_partitions,
                    batch_size=256,
                    server_round=eff_rnd,
                    base_seed=args.seed,
                    schedule_mode=args.schedule_mode,
                    alpha=args.alpha,
                    augment=False,
                    cifar_stats=False,
                    partition_name_override=p_ov,
                    transform_name_override=t_ov,
                    dataset_name=ds_name,
                    phase_len=phase_len,
                )
                vloaders.append(vl)
            client_val_cache[ckey] = vloaders
        c_losses, c_accs = [], []
        for vl in client_val_cache[ckey]:
            cl, ca = test_model(ev_model, vl, device)
            c_losses.append(float(cl))
            c_accs.append(float(ca))
        return float(np.mean(c_losses)), float(np.mean(c_accs))

    base_run_cfg: dict[str, Any] = {
        "dataset-name": ds_name,
        "num-classes": num_classes,
        "num-server-rounds": args.rounds,
        "num-partitions": args.num_partitions,
        "fraction-train": 1.0,
        "fraction-evaluate": 1.0,
        "local-epochs": args.local_epochs,
        "learning-rate": args.lr,
        "batch-size": args.batch_size,
        "dataset-alpha": args.alpha,
        "seed": args.seed,
        "model-name": args.model,
        "weight-decay": 1e-4,
        "data-augment": False,
        "cifar-stats": False,
        "dynamic-partition": bool(dynamic),
        "dynamic-schedule-mode": args.schedule_mode,
        "dynamic-phase-len": phase_len,
        "moon-mu": args.moon_mu,
        "moon-temperature": args.moon_temp,
    }
    if not dynamic:
        base_run_cfg["static-partition-name"] = args.partition
        base_run_cfg["static-transform-name"] = args.transform
        base_run_cfg["use-raw-combo-seed"] = True

    if args.compare_all_12:
        contenders = ["ClaudeSelector", "FedAvg", "MOON"] + list(ALL12_NAMES)
    elif args.compare_algos:
        contenders = ["ClaudeSelector"] + [
            a for a in args.compare_algos if a.lower() != "claudeselector"
        ]
    else:
        contenders = [
            "ClaudeSelector",
            "FedAvg",
            "MOON",
            "FedImp",
            "FedAAW",
            "FedAWA",
            "RegSimAgg",
            "ShapFed-WA",
        ]

    cache_path = pathlib.Path(args.cache_path) if args.cache_path else DEFAULT_CLAUDE_CACHE_PATH
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    start_sd, iid_warm_acc = build_iid_warmstart_weights(
        model_cls=model_cls,
        initial_sd=initial_sd,
        base_run_cfg=base_run_cfg,
        iid_rounds=iid_warmup_rounds,
        lr=args.lr,
        task_identity_cls=TaskIdentity,
        cache_dir=out_dir if not args.no_cache else None,
        testloader=testloader,
    )

    mode_tag = (
        f"DYNAMIC ({args.schedule_mode}"
        + (f", phase={phase_len}" if args.schedule_mode == "block" else "")
        + (f", drift_tau={drift_threshold:g}, reset={drift_reset_mode}" if drift_threshold > 0.0 else "")
        + (f", w_iid={iid_warmup_rounds}r" if iid_warmup_rounds > 0 else "")
        + f", holdout={eff_holdout}, eval={eval_metric}, seed={args.seed})"
        if dynamic
        else f"STATIC ({args.partition} + {args.transform}, holdout={eff_holdout}, eval={eval_metric}, seed={args.seed})"
    )
    print(
        f"=== LIVE {ds_name.upper()} (C={num_classes}) FL BENCHMARK | {mode_tag} | "
        f"Selector=ClaudeSelector({args.claude_model}) | Device={device} | Model={args.model} | "
        f"Rounds={args.rounds} | Contenders={len(contenders)} ===",
        flush=True,
    )

    if dynamic:
        tag = f"fl_dynamic_{ds_name}_{args.schedule_mode}"
        if drift_threshold > 0.0 or drift_reset_mode != "none" or iid_warmup_rounds > 0:
            tau_str = f"{drift_threshold:.2f}".replace(".", "p")
            tag += f"_tau{tau_str}_{drift_reset_mode}_iid{iid_warmup_rounds}"
        if eff_holdout == "none":
            tag += "_noholdout"
        if eval_metric == "client_val":
            tag += "_cval"
        if int(args.seed) != 42:
            tag += f"_s{int(args.seed)}"
    else:
        tag = f"fl_static_{ds_name}_{args.partition}_{args.transform}"
        if eval_metric == "client_val":
            tag += "_cval"
    out_json = out_dir / f"claude_{tag}_{args.model}_results.json"
    lb_csv = out_dir / f"claude_{tag}_{args.model}_leaderboard.csv"
    sel_csv = out_dir / f"claude_{tag}_{args.model}_selection_table.csv"

    def _save_fl_progress(curr_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        curr_ranked = sorted(curr_results, key=lambda r: r["final_acc"], reverse=True)
        out_json.write_text(json.dumps(curr_ranked, indent=2, ensure_ascii=False), encoding="utf-8")
        with lb_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "rank",
                    "algorithm",
                    "group",
                    "final_acc_pct",
                    "best_acc_pct",
                    "mean_last3_acc_pct",
                    "mean_all_acc_pct",
                    "llm_calls",
                    "elapsed_sec",
                ],
            )
            writer.writeheader()
            for idx_r, rr in enumerate(curr_ranked, 1):
                all_accs = [float(h["test_acc"]) for h in rr.get("history", [])]
                mean_all = float(np.mean(all_accs)) if all_accs else float(rr["final_acc"])
                writer.writerow(
                    {
                        "rank": idx_r,
                        "algorithm": rr["algorithm"],
                        "group": rr["group"],
                        "final_acc_pct": round(float(rr["final_acc"]) * 100.0, 2),
                        "best_acc_pct": round(float(rr["best_acc"]) * 100.0, 2),
                        "mean_last3_acc_pct": round(float(rr["mean_last3_acc"]) * 100.0, 2),
                        "mean_all_acc_pct": round(mean_all * 100.0, 2),
                        "llm_calls": rr.get("llm_calls_made", 0),
                        "elapsed_sec": rr["elapsed_sec"],
                    }
                )
        c_row = next((rr for rr in curr_ranked if rr["algorithm"] == "ClaudeSelector"), None)
        if c_row is not None:
            with sel_csv.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        "round",
                        "partition",
                        "transform",
                        "drift_score",
                        "drift_triggered",
                        "llm_called",
                        "weights_reset_to",
                        "selected_algo_id",
                        "selected_algo_name",
                        "test_acc_pct",
                        "test_loss",
                    ],
                )
                writer.writeheader()
                for hh in c_row["history"]:
                    writer.writerow(
                        {
                            "round": hh["round"],
                            "partition": hh["partition"],
                            "transform": hh["transform"],
                            "drift_score": hh.get("drift_score", ""),
                            "drift_triggered": hh.get("drift_triggered", ""),
                            "llm_called": hh.get("llm_called", ""),
                            "weights_reset_to": hh.get("weights_reset_to", "none"),
                            "selected_algo_id": hh.get("selected_algo_id", ""),
                            "selected_algo_name": hh.get("selected_algo_name", ""),
                            "test_acc_pct": round(float(hh["test_acc"]) * 100.0, 2),
                            "test_loss": hh["test_loss"],
                        }
                    )
        return curr_ranked

    # Resume completed contenders automatically across sessions (Kaggle / Colab / Local)
    completed_by_key: dict[str, dict[str, Any]] = {}
    if not args.no_cache and out_json.is_file():
        try:
            prev_rows = json.loads(out_json.read_text(encoding="utf-8"))
            if isinstance(prev_rows, list):
                for row in prev_rows:
                    if (
                        isinstance(row, dict)
                        and isinstance(row.get("history"), list)
                        and len(row["history"]) == int(args.rounds)
                        and row.get("algorithm")
                    ):
                        completed_by_key[str(row["algorithm"]).lower()] = row
        except Exception:
            completed_by_key = {}

    results: list[dict[str, Any]] = []
    for name in contenders:
        low = name.lower()
        if low == "claudeselector":
            check_key = "claudeselector"
        elif low == "fedavg":
            check_key = "fedavg"
        elif low == "moon":
            check_key = "moon"
        else:
            check_key = resolve_algo_entry(name).name.lower()

        if check_key in completed_by_key:
            cached_row = completed_by_key[check_key]
            results.append(cached_row)
            print(
                f"\n>>> [RESUME] Skipping {cached_row['algorithm']} "
                f"(already completed {args.rounds} rounds: Final={cached_row['final_acc']*100:.2f}%)",
                flush=True,
            )
            continue

        print(f"\n>>> Running {name}...", flush=True)
        set_global_seed(args.seed)
        grid = LocalFlowerGrid(args.num_partitions)
        arrays = ArrayRecord({k: v.clone() for k, v in start_sd.items()})
        node_states = {cid: RecordDict() for cid in range(args.num_partitions)}
        TaskIdentity.run_id = 1
        TaskIdentity.task_id = 1
        TaskIdentity.node_id = 0
        history: list[dict[str, Any]] = []
        extra_meta: dict[str, Any] = {}
        t0 = time.perf_counter()

        if low == "claudeselector":
            selector = ClaudeAlgoSelector(
                model=args.claude_model,
                base_url=args.claude_base_url,
                temperature=args.temperature,
                thinking_budget=args.thinking_budget,
                use_cache=not args.no_cache,
                cache_path=cache_path,
                min_interval_sec=args.min_interval_sec,
            )
            router = DynamicClaudeStrategyRouter(
                base_run_cfg=base_run_cfg,
                model_cls=model_cls,
                selector=selector,
                claude_model=selector.model,
                dataset_path=args.dataset,
                retrieval_mode=args.retrieval_mode,
                top_k_examples=args.top_k_examples,
                signal_repr=args.signal_repr,
                reselect_every_round=bool(dynamic),
                exclude_matching_combo=(eff_holdout == "combo"),
                exclude_exact_sample=(eff_holdout != "none"),
                drift_threshold=drift_threshold,
                drift_reset_mode=drift_reset_mode,
                drift_cooldown_rounds=drift_cooldown_rounds,
                w_iid_sd=start_sd,
                seed=args.seed,
                reg_window_size=args.num_partitions,
                reg_start_round=max(3, args.rounds // 2),
            )
            if iid_warm_acc is not None:
                router.update_best_anchor(iid_warm_acc, arrays)

            for rnd in range(1, args.rounds + 1):
                lr_t = _compute_cosine_lr(rnd, args.rounds, args.lr, args.min_lr)
                arrays, agg_metrics, dec = router.run_one_round(
                    server_round=rnd,
                    arrays=arrays,
                    lr=lr_t,
                    grid=grid,
                    node_states=node_states,
                    task_identity_cls=TaskIdentity,
                )
                ev_model = model_cls()
                ev_model.load_state_dict(arrays.to_torch_state_dict())
                t_loss, t_acc = _eval_round_model(ev_model, rnd)
                router.update_best_anchor(float(t_acc), arrays)
                tr_loss = float(agg_metrics.get("train_loss", 0.0)) if agg_metrics else 0.0
                history.append(
                    {
                        "round": rnd,
                        "partition": dec["partition_name"],
                        "transform": dec["transform_name"],
                        "drift_score": round(float(dec.get("drift_score", 0.0)), 4),
                        "drift_triggered": bool(dec.get("drift_triggered", False)),
                        "llm_called": bool(dec.get("llm_called", True)),
                        "weights_reset_to": str(dec.get("weights_reset_to", "none")),
                        "selected_algo_id": dec["selected_algo_id"],
                        "selected_algo_name": dec["selected_algo_name"],
                        "train_loss": round(tr_loss, 4),
                        "test_loss": round(float(t_loss), 4),
                        "test_acc": round(float(t_acc), 4),
                    }
                )
                gate_tag = (
                    f"DRIFT={dec.get('drift_score', 0.0):.2f} -> LLM"
                    + (f"+RESET({dec['weights_reset_to']})" if dec.get("weights_reset_to", "none") != "none" else "")
                    if dec.get("llm_called", True)
                    else f"HOLD(d={dec.get('drift_score', 0.0):.2f}<=tau)"
                )
                print(
                    f"  [ClaudeSelector->#{dec['selected_algo_id']:02d} {dec['selected_algo_name']:<10}] "
                    f"R{rnd:02d}/{args.rounds:02d} | {gate_tag:<32} | Acc={t_acc*100:5.2f}% | Loss={t_loss:.3f}",
                    flush=True,
                )
            total_rnds = max(1, int(args.rounds))
            saved_pct = round(100.0 * router.llm_calls_skipped / total_rnds, 1)
            print(
                f"  [DriftGate Summary] LLM calls: {router.llm_calls_made}/{total_rnds} "
                f"(saved {saved_pct:.1f}%) | Weight resets at rounds: {router.weight_reset_rounds}",
                flush=True,
            )
            extra_meta = {
                "llm_calls_made": router.llm_calls_made,
                "llm_calls_skipped": router.llm_calls_skipped,
                "llm_call_savings_pct": saved_pct,
                "weight_reset_rounds": list(router.weight_reset_rounds),
                "drift_threshold": drift_threshold,
                "drift_reset_mode": drift_reset_mode,
                "iid_warmup_rounds": iid_warmup_rounds,
            }
            grp = f"Claude_Selector({selector.model})"
            name = "ClaudeSelector"
        else:
            if low == "fedavg":
                strat = build_fedavg_baseline(1.0, 1.0)
                run_cfg = dict(base_run_cfg)
                train_fn = build_client_train_fn_for_algo(None, model_cls=model_cls)
                grp = "Baseline"
                canon_name = "FedAvg"
            elif low == "moon":
                strat = build_moon_baseline(
                    moon_mu=args.moon_mu,
                    temperature=args.moon_temp,
                    fraction_train=1.0,
                    fraction_evaluate=1.0,
                )
                run_cfg = dict(base_run_cfg)
                train_fn = build_moon_client_train_fn(model_cls=model_cls)
                grp = f"Baseline(mu={args.moon_mu:g})"
                canon_name = "MOON"
            else:
                entry = resolve_algo_entry(name)
                strat, run_cfg = build_algo12_strategy_and_cfg(
                    entry,
                    base_run_cfg,
                    seed=args.seed,
                    reg_window_size=args.num_partitions,
                    reg_start_round=max(3, args.rounds // 2),
                )
                train_fn = build_client_train_fn_for_algo(entry.algo_id, model_cls=model_cls)
                grp = entry.group
                canon_name = entry.name

            for rnd in range(1, args.rounds + 1):
                lr_t = _compute_cosine_lr(rnd, args.rounds, args.lr, args.min_lr)
                cfg = ConfigRecord({"lr": lr_t, "server-round": rnd})
                TaskIdentity.node_id = 0
                msgs = list(strat.configure_train(rnd, arrays, cfg, grid))
                replies = []
                for msg in msgs:
                    if "server-round" not in msg.content["config"]:
                        msg.content["config"]["server-round"] = rnd
                    cid = int(msg.metadata.dst_node_id)
                    TaskIdentity.node_id = cid
                    ctx = Context(
                        run_id=1,
                        node_id=cid,
                        node_config={"partition-id": cid, "num-partitions": args.num_partitions},
                        state=node_states[cid],
                        run_config=run_cfg,
                    )
                    replies.append(train_fn(msg, ctx))
                TaskIdentity.node_id = 0
                agg_arrays, agg_metrics = strat.aggregate_train(rnd, replies)
                if agg_arrays is not None:
                    arrays = agg_arrays
                ev_model = model_cls()
                ev_model.load_state_dict(arrays.to_torch_state_dict())
                t_loss, t_acc = _eval_round_model(ev_model, rnd)
                tr_loss = float(agg_metrics.get("train_loss", 0.0)) if agg_metrics else 0.0
                if dynamic:
                    p_n, t_n, _ = select_round_strategy(
                        rnd,
                        base_seed=args.seed,
                        schedule_mode=args.schedule_mode,
                        phase_len=phase_len,
                    )
                else:
                    p_n, t_n = args.partition, args.transform
                history.append(
                    {
                        "round": rnd,
                        "partition": p_n,
                        "transform": t_n,
                        "train_loss": round(tr_loss, 4),
                        "test_loss": round(float(t_loss), 4),
                        "test_acc": round(float(t_acc), 4),
                    }
                )
                print(
                    f"  [{canon_name:<14}] R{rnd:02d}/{args.rounds:02d} | "
                    f"Acc={t_acc*100:5.2f}% | Loss={t_loss:.3f}"
                )
            name = canon_name

        elapsed = round(time.perf_counter() - t0, 2)
        accs = [h["test_acc"] for h in history]
        results.append(
            {
                "algorithm": name,
                "group": grp,
                "final_acc": accs[-1],
                "best_acc": max(accs),
                "mean_last3_acc": round(float(np.mean(accs[-3:])), 4),
                "mean_all_acc": round(float(np.mean(accs)), 4),
                "final_loss": history[-1]["test_loss"],
                "elapsed_sec": elapsed,
                **extra_meta,
                "history": history,
            }
        )
        # Incremental checkpoint after EVERY finished algorithm so interrupted sessions resume cleanly
        _save_fl_progress(results)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ranked = _save_fl_progress(results)
    claude_row = next((r for r in ranked if r["algorithm"] == "ClaudeSelector"), None)

    print("\n" + "=" * 92)
    print(f"LIVE FL LEADERBOARD — {ds_name.upper()} {mode_tag} ({args.rounds} ROUNDS, {args.model.upper()})")
    print("=" * 92)
    for idx, r in enumerate(ranked, 1):
        print(
            f"{idx:2d}. {r['algorithm']:<16} | {r['group']:<32} | "
            f"Final={r['final_acc']*100:6.2f}% | Best={r['best_acc']*100:6.2f}% | {r['elapsed_sec']:5.1f}s"
        )
    print("=" * 92)
    print(f"Saved live FL leaderboard -> {lb_csv}")
    if claude_row is not None:
        print(f"Saved Claude round selection table -> {sel_csv}")
    return {"mode": tag, "results": ranked}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Anthropic Claude API 12-Algorithm (T1..T6) Evaluator & Live CIFAR-10 / CIFAR-100 FL Runner"
    )
    parser.add_argument(
        "--mode",
        choices=["check-env", "eval", "fl-static", "fl-dynamic"],
        default="eval",
        help="Execution mode (default: eval)",
    )
    parser.add_argument(
        "--claude-model",
        type=str,
        default=DEFAULT_CLAUDE_MODEL,
        help=f"Anthropic Claude model ID (default: {DEFAULT_CLAUDE_MODEL}, or 'auto' to query /v1/models)",
    )
    parser.add_argument(
        "--claude-base-url",
        type=str,
        default=None,
        help="Optional Anthropic-compatible Base URL (e.g. https://api.miraiapi.com or ANTHROPIC_BASE_URL env)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Path to results/data_signal_and_accuracy_labels.jsonl (auto-detected across local & Colab paths)",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--thinking-budget", type=int, default=None)
    parser.add_argument("--include-predicted-scores", action="store_true")
    parser.add_argument(
        "--retrieval-mode",
        choices=["knn", "all", "stratified"],
        default="knn",
        help="Reference example retrieval mode (default: knn)",
    )
    parser.add_argument("--top-k-examples", type=int, default=60)
    parser.add_argument("--signal-repr", choices=["summary", "matrix", "both"], default="summary")
    parser.add_argument(
        "--holdout-level",
        choices=["combo", "sample", "none"],
        default="combo",
        help="Holdout granularity: 'combo' excludes all 10 seeds of queried combo; 'sample' excludes only that seed; 'none' uses full 550 KB",
    )
    parser.add_argument(
        "--no-holdout",
        action="store_true",
        help="Alias for --holdout-level none (allow Claude to use the full 550-sample reference KB in live FL)",
    )
    parser.add_argument(
        "--eval-split",
        choices=["stratified-55", "session-1", "session-2", "session-3", "session-4", "session-5", "all-550"],
        default="stratified-55",
        help="Subset of 550 samples to evaluate in --mode eval (default: stratified-55)",
    )
    parser.add_argument(
        "--eval-seed",
        type=int,
        default=DEFAULT_10_SEEDS[0],
        help="Representative seed per combo when --eval-split=stratified-55 (default: 42)",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on number of evaluated samples")
    parser.add_argument("--min-interval-sec", type=float, default=0.0, help="Optional pacing between API calls")
    parser.add_argument("--cache-path", type=str, default=None, help="Optional custom JSONL cache path")
    parser.add_argument("--no-cache", action="store_true", help="Disable Claude API disk cache")
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(REPO_ROOT / "results" / "claude_eval"),
        help="Output directory for evaluation tables and FL logs",
    )

    # Live FL options (`fl-static` / `fl-dynamic` on CIFAR-10 or CIFAR-100)
    parser.add_argument(
        "--dataset-name",
        choices=list(SUPPORTED_DATASETS),
        default="cifar10",
        help="Target vision dataset for live FL runs: cifar10 (10 classes) or cifar100 (100 classes)",
    )
    parser.add_argument("--moon-mu", type=float, default=1.0, help="MOON contrastive loss weight mu (default: 1.0)")
    parser.add_argument("--moon-temp", type=float, default=0.5, help="MOON contrastive temperature tau (default: 0.5)")
    parser.add_argument("--partition", choices=sorted(PARTITION_REGISTRY.keys()), default="inner_dirichlet")
    parser.add_argument("--transform", choices=sorted(TRANSFORM_REGISTRY.keys()), default="rotation_clusters")
    parser.add_argument("--schedule-mode", choices=["random", "cyclic", "phased", "block"], default="random")
    parser.add_argument(
        "--phase-len",
        type=int,
        default=5,
        help="Number of consecutive rounds per Non-IID regime when --schedule-mode=block (default: 5)",
    )
    parser.add_argument(
        "--iid-warmup-rounds",
        type=int,
        default=0,
        help="Optional clean IID FedAvg warmup rounds to build shared baseline w_iid (default: 0; J-plan uses 5)",
    )
    parser.add_argument(
        "--drift-threshold",
        type=float,
        default=0.0,
        help="Server-side SignalDriftDetector RMS z-score threshold tau (0.0 disables gate; J-plan uses 0.90)",
    )
    parser.add_argument(
        "--drift-reset-mode",
        choices=list(VALID_DRIFT_RESET_MODES),
        default="none",
        help="Instant 0-round-lag weight reset policy on drift trigger: none, iid_init, or best_anchor",
    )
    parser.add_argument(
        "--drift-cooldown-rounds",
        type=int,
        default=0,
        help="Optional minimum rounds between consecutive LLM switches (default: 0)",
    )
    parser.add_argument("--compare-algos", nargs="+", default=None)
    parser.add_argument(
        "--compare-all-12",
        action="store_true",
        help="Compare ClaudeSelector vs FedAvg + MOON + all 12 T1..T6 algorithms",
    )
    parser.add_argument("--model", choices=sorted(MODEL_REGISTRY.keys()), default="resnet20")
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--num-partitions", type=int, default=10)
    parser.add_argument("--local-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--min-lr", type=float, default=0.002)
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument(
        "--eval-metric",
        choices=["client_val", "global_test"],
        default="global_test",
        help="Live FL evaluation metric: 'client_val' (mean accuracy across K clients' local test/val splits, matching 550-sample benchmark) or 'global_test'",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--offline", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "check-env":
        run_check_env(args)
    elif args.mode == "eval":
        run_offline_eval(args)
    elif args.mode == "fl-static":
        run_live_fl_benchmark(args, dynamic=False)
    elif args.mode == "fl-dynamic":
        run_live_fl_benchmark(args, dynamic=True)


if __name__ == "__main__":
    main()
