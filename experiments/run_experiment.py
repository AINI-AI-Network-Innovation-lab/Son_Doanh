"""Experiment 2: Live Dynamic FL Evaluation (Dynamic RAG+LLM Selector vs Static Baselines)
with visualizations and metric tables exported directly to `docs/test/`.

Usage:
  python -m experiments.run_experiment --dataset cifar10 --kb-path results/kb_cifar10_220.jsonl \
      --retrieval-mode rag_cosine --seed-policy periodic --rounds 20
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import pathlib
import random
import sys
import time
from typing import Any

import numpy as np
import torch
from flwr.common import ArrayRecord, MetricRecord, RecordDict

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.partition_methods import PARTITIONERS
from common.seed_policies import POLICIES
from llm_selector.algo_catalog import (
    ALL12_BY_ID,
    ALL12_BY_NAME,
    ALL12_CATALOG,
    AlgoEntry,
    instantiate_strategy,
)
from llm_selector.claude_client import DEFAULT_CLAUDE_MODEL, ClaudeAlgoSelector
from llm_selector.client_signals import SIGNAL_NAMES, extract_client_signals_from_splits
from llm_selector.fast_ops import fast_eval_accuracy, fast_train_ce
from llm_selector.kb_builder import (
    LocalReplyMessage,
    _build_global_test_tensors,
    _compute_client_metrics_for_strategy,
    build_model,
    load_kb_jsonl,
    resolve_model_arch,
)
from llm_selector.retriever import RETRIEVERS, RiskAwareDriftGate, build_retriever
from llm_selector.signals.splits import build_client_train_splits, resolve_device


def _fedavg_aggregate(state_dicts: list[dict[str, torch.Tensor]], weights: list[int]) -> dict[str, torch.Tensor]:
    """Plain sample-size weighted FedAvg aggregation."""
    total = float(max(1, sum(weights)))
    out: dict[str, torch.Tensor] = {}
    for k in state_dicts[0].keys():
        acc = torch.zeros_like(state_dicts[0][k], dtype=torch.float32)
        for sd, w in zip(state_dicts, weights):
            acc += sd[k].float() * (float(w) / total)
        out[k] = acc.to(dtype=state_dicts[0][k].dtype)
    return out


def _apply_shock_damping(
    prev_sd: dict[str, torch.Tensor],
    new_sd: dict[str, torch.Tensor],
    alpha: float = 0.5,
) -> dict[str, torch.Tensor]:
    """Damped global model update `alpha * new_sd + (1 - alpha) * prev_sd` on sudden loss shocks."""
    out: dict[str, torch.Tensor] = {}
    for k in new_sd.keys():
        if new_sd[k].is_floating_point():
            out[k] = (float(alpha) * new_sd[k].float() + (1.0 - float(alpha)) * prev_sd[k].float()).to(
                dtype=new_sd[k].dtype
            )
        else:
            out[k] = new_sd[k]
    return out


def _build_dynamic_round_schedule(
    num_rounds: int,
    policy_name: str,
    base_seed: int,
) -> list[dict[str, Any]]:
    """Generate per-round `(data_seed, partition_name, is_drift)` using `common.seed_policies.POLICIES`."""
    policy = POLICIES[policy_name]
    part_keys = list(PARTITIONERS.keys())
    schedule: list[dict[str, Any]] = []
    prev_seed: int | None = None

    for r in range(1, int(num_rounds) + 1):
        d_seed = int(policy.get_seed(server_round=r, base_seed=int(base_seed)))
        rng = random.Random(d_seed)
        p_name = rng.choice(part_keys)
        is_drift = (prev_seed is not None) and (d_seed != prev_seed)
        schedule.append(
            {
                "round": r,
                "data_seed": d_seed,
                "partition_name": p_name,
                "is_drift": is_drift,
            }
        )
        prev_seed = d_seed
    return schedule


def _run_one_fl_round(
    global_model: torch.nn.Module,
    strategy: Any | None,
    entry: AlgoEntry | None,
    server_round: int,
    train_splits_norm: list[tuple[torch.Tensor, torch.Tensor]],
    val_splits_norm: list[tuple[torch.Tensor, torch.Tensor]],
    test_imgs_norm: torch.Tensor,
    test_lbls: torch.Tensor,
    *,
    arch: str,
    in_channels: int,
    image_size: int,
    num_classes: int,
    local_epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    shock_damping: bool = False,
    damping_alpha: float = 0.5,
) -> tuple[float, float]:
    """Execute 1 federated round and return `(global_test_acc, client_mean_acc)`."""
    prev_sd = {k: v.detach().cpu().clone() for k, v in global_model.state_dict().items()}
    if strategy is not None:
        strategy.current_global_sd = copy.deepcopy(prev_sd)
    replies: list[LocalReplyMessage] = []
    local_sds: list[dict[str, torch.Tensor]] = []
    local_counts: list[int] = []

    for cid, (tr_x, tr_y) in enumerate(train_splits_norm):
        if int(tr_y.numel()) == 0:
            continue
        local_model = build_model(
            arch, in_channels=in_channels, num_classes=num_classes, image_size=image_size
        ).to(device)
        local_model.load_state_dict(copy.deepcopy(prev_sd))
        model_before = copy.deepcopy(local_model)

        tr_loss = fast_train_ce(
            local_model,
            tr_x,
            tr_y,
            epochs=int(local_epochs),
            batch_size=int(batch_size),
            lr=float(lr),
            device=device,
        )
        local_sds.append(copy.deepcopy(local_model.state_dict()))
        local_counts.append(int(tr_y.numel()))

        if strategy is not None and entry is not None:
            c_metrics = _compute_client_metrics_for_strategy(
                entry, model_before, tr_x, tr_y, tr_loss, num_classes=num_classes, device=device
            )
            replies.append(
                LocalReplyMessage(
                    content=RecordDict(
                        {
                            "arrays": ArrayRecord(local_model.state_dict()),
                            "metrics": MetricRecord(c_metrics),
                        }
                    ),
                    src_node_id=cid,
                )
            )

    if strategy is not None and replies:
        agg_arrays, _ = strategy.aggregate_train(server_round=server_round, replies=replies)
        new_sd = agg_arrays.to_torch_state_dict() if agg_arrays is not None else _fedavg_aggregate(local_sds, local_counts)
    else:
        new_sd = _fedavg_aggregate(local_sds, local_counts)

    if shock_damping:
        new_sd = _apply_shock_damping(prev_sd, new_sd, alpha=damping_alpha)

    global_model.load_state_dict(new_sd, strict=True)
    g_acc = float(fast_eval_accuracy(global_model, test_imgs_norm, test_lbls, device=device))
    c_accs = [
        float(fast_eval_accuracy(global_model, vx, vy, device=device))
        for vx, vy in val_splits_norm
        if int(vy.numel()) > 0
    ]
    c_mean = float(np.mean(c_accs)) if c_accs else g_acc
    return g_acc, c_mean


def compute_summary_metrics(
    accs: list[float],
    baseline_accs_dict: dict[str, list[float]],
    drift_rounds: list[int],
    llm_calls: int = 0,
    switches: int = 0,
    latencies: list[float] | None = None,
    alpha_tail: float = 0.20,
) -> dict[str, float]:
    """Compute Mean Acc, Final Acc, Worst-Case Floor, WorstDrop_20%, LLM Call Rate, and Latency."""
    t_total = max(1, len(accs))
    drift_indices = [r - 1 for r in drift_rounds if 1 <= r <= len(accs)] or list(range(len(accs)))
    floor_val = float(min(accs[i] for i in drift_indices))

    deltas: list[float] = []
    for idx in range(len(accs)):
        best_static = max((b[idx] for b in baseline_accs_dict.values()), default=accs[idx])
        deltas.append(max(0.0, best_static - accs[idx]))
    k_tail = max(1, int(round(alpha_tail * len(deltas))))
    worst_drop = float(np.mean(sorted(deltas, reverse=True)[:k_tail]))

    return {
        "mean_acc": round(float(np.mean(accs)), 4),
        "final_acc": round(float(accs[-1]), 4),
        "worst_case_floor": round(floor_val, 4),
        "worst_drop_20pct": round(worst_drop, 4),
        "llm_call_rate": round(float(llm_calls) / float(t_total), 4),
        "switch_rate": round(float(switches) / float(t_total), 4),
        "avg_latency_sec": round(float(np.mean(latencies)) if latencies else 0.0, 4),
    }


def visualize_experiment_results(
    results: dict[str, Any],
    run_name: str,
    out_dir: pathlib.Path,
) -> list[pathlib.Path]:
    """Generate publication-ready plots and CSV/JSON tables in `docs/test/`."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[pathlib.Path] = []

    # Save JSON
    json_path = out_dir / f"{run_name}_results.json"
    json_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    saved.append(json_path)

    # Save Metrics CSV
    csv_path = out_dir / f"{run_name}_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        cols = [
            "method",
            "mean_acc",
            "final_acc",
            "worst_case_floor",
            "worst_drop_20pct",
            "llm_call_rate",
            "switch_rate",
            "avg_latency_sec",
        ]
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for name, m in results["summary_metrics"].items():
            writer.writerow({"method": name, **m})
    saved.append(csv_path)

    rounds = [s["round"] for s in results["schedule"]]
    drift_rounds = [s["round"] for s in results["schedule"] if s["is_drift"]]
    dyn_logs = results["dynamic_logs"]
    dyn_accs = [x["global_test_acc"] * 100.0 for x in dyn_logs]

    # Plot 1: Accuracy Curve + Drift Gate Panel
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7.8), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})
    for b_name, b_accs in results["baseline_accs"].items():
        ax1.plot(rounds, [v * 100.0 for v in b_accs], linestyle="--", marker="o", markersize=4, alpha=0.8, label=b_name)
    ax1.plot(
        rounds,
        dyn_accs,
        color="#2ca02c",
        linewidth=2.4,
        marker="s",
        markersize=5,
        label=f"Dynamic Selector ({results['config']['retrieval_mode']})",
    )
    for dr in drift_rounds:
        ax1.axvline(dr, color="#d62728", linestyle=":", alpha=0.55)
    ax1.set_ylabel("Global Test Accuracy (%)", fontsize=10)
    ax1.set_title(
        f"Dynamic FL Evaluation ({results['config']['dataset'].upper()} | policy={results['config']['seed_policy']} | "
        f"mode={results['config']['retrieval_mode']})",
        fontsize=12,
        fontweight="bold",
    )
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="best", fontsize=9)

    d_vals = [x["d_t"] for x in dyn_logs]
    colors = [
        "#d62728" if x["action"] == "call_llm" else ("#1f77b4" if x["action"] == "fallback_fedavg" else "#999999")
        for x in dyn_logs
    ]
    ax2.bar(rounds, d_vals, color=colors, width=0.55, alpha=0.88)
    ax2.axhline(results["config"]["tau"], color="#d62728", linestyle="--", linewidth=1.2, label=f"tau={results['config']['tau']}")
    ax2.set_xlabel("Communication Round", fontsize=10)
    ax2.set_ylabel("Drift Score d_t", fontsize=10)
    ax2.set_title("Risk-Aware Drift Gate (Red=Call LLM | Blue=FedAvg Fallback | Grey=Hold)", fontsize=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    p_curve = out_dir / f"{run_name}_accuracy_and_gate.png"
    fig.savefig(p_curve, dpi=180)
    plt.close(fig)
    saved.append(p_curve)

    # Plot 2: Mean Acc, Worst-Case Floor, and WorstDrop_20% Comparison
    methods = list(results["summary_metrics"].keys())
    means = [results["summary_metrics"][m]["mean_acc"] * 100.0 for m in methods]
    floors = [results["summary_metrics"][m]["worst_case_floor"] * 100.0 for m in methods]
    wdrops = [results["summary_metrics"][m]["worst_drop_20pct"] * 100.0 for m in methods]

    x = np.arange(len(methods))
    w = 0.26
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.bar(x - w, means, width=w, label="Mean Acc (%)", color="#1f77b4")
    ax.bar(x, floors, width=w, label="Worst-Case Floor (%)", color="#2ca02c")
    ax.bar(x + w, wdrops, width=w, label="WorstDrop_20% (lower is better)", color="#d62728", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Percentage (%)", fontsize=10)
    ax.set_title(f"Safety Floor & WorstDrop_20% Comparison ({results['config']['dataset'].upper()})", fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    p_bar = out_dir / f"{run_name}_floor_and_worstdrop.png"
    fig.savefig(p_bar, dpi=180)
    plt.close(fig)
    saved.append(p_bar)

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run live Dynamic FL evaluation vs static baselines and export plots to docs/test/."
    )
    parser.add_argument("--dataset", type=str, default="cifar10", choices=["cifar10", "tiny_imagenet"])
    parser.add_argument(
        "--arch",
        type=str,
        default="auto",
        choices=["auto", "lenet", "resnet20_gn", "resnet18_gn", "resnet18"],
    )
    parser.add_argument("--kb-path", type=str, default=str(REPO_ROOT / "results" / "kb_cifar10_220.jsonl"))
    parser.add_argument("--retrieval-mode", type=str, default="rag_cosine", choices=sorted(RETRIEVERS.keys()))
    parser.add_argument("--seed-policy", type=str, default="periodic", choices=sorted(POLICIES.keys()))
    parser.add_argument("--baselines", type=str, default="FedAvg,FedImp,FedAWA,FedA2W")
    parser.add_argument("--claude-model", type=str, default=DEFAULT_CLAUDE_MODEL)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--num-clients", type=int, default=10)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--tau", type=float, default=0.75)
    parser.add_argument("--tau-loss", type=float, default=0.12)
    parser.add_argument("--tau-loss-std", type=float, default=0.15)
    parser.add_argument("--tau-loss-max", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--disable-risk-gate", action="store_true")
    parser.add_argument("--disable-iid-fallback", action="store_true")
    parser.add_argument("--disable-shock-damping", action="store_true")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--viz-dir", type=str, default=str(REPO_ROOT / "docs" / "test"))
    args = parser.parse_args()

    device = resolve_device(None)
    kb_records = load_kb_jsonl(args.kb_path)
    if not kb_records:
        raise FileNotFoundError(
            f"Knowledge base not found or empty at '{args.kb_path}'. Run experiments/build_kb.py first."
        )

    retriever = build_retriever(args.retrieval_mode, kb_records, SIGNAL_NAMES)
    gate = RiskAwareDriftGate(
        tau=args.tau,
        tau_loss=args.tau_loss,
        tau_loss_std=args.tau_loss_std,
        tau_loss_max=args.tau_loss_max,
        enable_risk_gate=not args.disable_risk_gate,
        enable_approx_iid_fallback=not args.disable_iid_fallback,
        enable_shock_damping=not args.disable_shock_damping,
    )
    selector = ClaudeAlgoSelector(model=args.claude_model, entries=ALL12_CATALOG)

    test_imgs_norm, test_lbls, in_ch, img_sz, num_classes = _build_global_test_tensors(args.dataset)
    schedule = _build_dynamic_round_schedule(args.rounds, args.seed_policy, args.seed)

    # Pre-build splits per unique (data_seed, partition_name) so all methods see identical data
    splits_cache: dict[tuple[int, str], tuple[Any, Any, Any]] = {}
    for item in schedule:
        key = (item["data_seed"], item["partition_name"])
        if key not in splits_cache:
            tr_raw, va_raw = build_client_train_splits(
                partition_name=item["partition_name"],
                transform_name="identity",
                seed=item["data_seed"],
                num_partitions=args.num_clients,
                dataset_name=args.dataset,
                return_val_splits=True,
            )
            tr_norm = [((x.float() - 0.5) / 0.5, torch.as_tensor(y, dtype=torch.long)) for x, y in tr_raw]
            va_norm = [((x.float() - 0.5) / 0.5, torch.as_tensor(y, dtype=torch.long)) for x, y in va_raw]
            splits_cache[key] = (tr_raw, tr_norm, va_norm)

    resolved_arch = resolve_model_arch(args.arch, args.dataset)
    torch.manual_seed(args.seed)
    init_sd = copy.deepcopy(
        build_model(resolved_arch, in_channels=in_ch, num_classes=num_classes, image_size=img_sz).state_dict()
    )

    # 1. Run Static Baselines
    baseline_names = [b.strip() for b in args.baselines.split(",") if b.strip()]
    baseline_accs: dict[str, list[float]] = {}
    for b_name in baseline_names:
        model_b = build_model(
            resolved_arch, in_channels=in_ch, num_classes=num_classes, image_size=img_sz
        ).to(device)
        model_b.load_state_dict(copy.deepcopy(init_sd))
        entry_b = ALL12_BY_NAME.get(b_name.lower())
        strat_b = instantiate_strategy(entry_b, seed=args.seed)[0] if entry_b is not None else None
        accs_b: list[float] = []
        for item in schedule:
            _, tr_norm, va_norm = splits_cache[(item["data_seed"], item["partition_name"])]
            g_acc, _ = _run_one_fl_round(
                model_b,
                strat_b,
                entry_b,
                item["round"],
                tr_norm,
                va_norm,
                test_imgs_norm,
                test_lbls,
                arch=resolved_arch,
                in_channels=in_ch,
                image_size=img_sz,
                num_classes=num_classes,
                local_epochs=args.local_epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                device=device,
            )
            accs_b.append(g_acc)
        baseline_accs[b_name] = accs_b
        print(f"[Baseline {b_name}] mean={np.mean(accs_b):.4f} final={accs_b[-1]:.4f}", flush=True)

    # 2. Run Dynamic RAG + Risk-Aware Drift Gate + LLM Selector
    dyn_model = build_model(
        resolved_arch, in_channels=in_ch, num_classes=num_classes, image_size=img_sz
    ).to(device)
    dyn_model.load_state_dict(copy.deepcopy(init_sd))
    anchor_vec: np.ndarray | None = None
    active_entry: AlgoEntry | None = None
    active_strategy: Any | None = None
    active_algo_name = "FedAvg"
    llm_calls = 0
    switches = 0
    latencies: list[float] = []
    dyn_logs: list[dict[str, Any]] = []

    for item in schedule:
        r = item["round"]
        tr_raw, tr_norm, va_norm = splits_cache[(item["data_seed"], item["partition_name"])]
        t0 = time.perf_counter()

        sig_out = extract_client_signals_from_splits(
            client_splits=tr_raw,
            num_classes=num_classes,
            device=device,
            model=dyn_model,
        )
        cur_vec = retriever.encode_summary(sig_out["data_signals_summary"])
        d_t = 0.0 if anchor_vec is None else retriever.distance(anchor_vec, cur_vec)
        gate_res = gate.evaluate(server_round=r, d_t=d_t, cur_summary=sig_out["data_signals_summary"])

        prev_algo_name = active_algo_name
        if gate_res["action"] == "call_llm":
            llm_calls += 1
            sel = selector.select_algorithm(
                reference_examples=kb_records,
                query_X=sig_out["data_signals"],
                signal_names=sig_out["signal_names"],
                query_X_summary=sig_out["data_signals_summary"],
                retrieval_mode=args.retrieval_mode,
                top_k_examples=args.top_k,
                zero_leakage_prompt=True,
                return_object=True,
            )
            active_entry = ALL12_BY_ID[sel.selected_algo_id]
            active_strategy, _ = instantiate_strategy(active_entry, seed=args.seed + r)
            active_algo_name = active_entry.name
            anchor_vec = cur_vec
        elif gate_res["action"] == "fallback_fedavg":
            active_entry = None
            active_strategy = None
            active_algo_name = "FedAvg"
            anchor_vec = cur_vec

        if r > 1 and active_algo_name != prev_algo_name:
            switches += 1

        lat = time.perf_counter() - t0
        latencies.append(lat)

        g_acc, c_acc = _run_one_fl_round(
            dyn_model,
            active_strategy,
            active_entry,
            r,
            tr_norm,
            va_norm,
            test_imgs_norm,
            test_lbls,
            arch=resolved_arch,
            in_channels=in_ch,
            image_size=img_sz,
            num_classes=num_classes,
            local_epochs=args.local_epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device=device,
            shock_damping=bool(gate_res["trigger_shock_damping"]),
        )
        dyn_logs.append(
            {
                "round": r,
                "partition_name": item["partition_name"],
                "is_drift": item["is_drift"],
                "selected_algo": active_algo_name,
                "global_test_acc": round(g_acc, 4),
                "client_mean_acc": round(c_acc, 4),
                "latency_sec": round(lat, 4),
                **gate_res,
            }
        )
        print(
            f"[R{r:02d}] part={item['partition_name']:<24} action={gate_res['action']:<15} "
            f"algo={active_algo_name:<10} acc={g_acc:.4f} d_t={d_t:.3f}",
            flush=True,
        )

    drift_rounds = [s["round"] for s in schedule if s["is_drift"]]
    summary_metrics: dict[str, dict[str, float]] = {}
    for b_name, b_accs in baseline_accs.items():
        summary_metrics[b_name] = compute_summary_metrics(b_accs, baseline_accs, drift_rounds)
    dyn_accs = [x["global_test_acc"] for x in dyn_logs]
    summary_metrics[f"Dynamic({args.retrieval_mode})"] = compute_summary_metrics(
        dyn_accs,
        baseline_accs,
        drift_rounds,
        llm_calls=llm_calls,
        switches=switches,
        latencies=latencies,
    )

    run_name = args.run_name or f"{args.dataset}_{args.seed_policy}_{args.retrieval_mode}_seed{args.seed}"
    results_payload = {
        "config": vars(args),
        "schedule": schedule,
        "baseline_accs": baseline_accs,
        "dynamic_logs": dyn_logs,
        "summary_metrics": summary_metrics,
    }
    saved = visualize_experiment_results(results_payload, run_name=run_name, out_dir=pathlib.Path(args.viz_dir))
    print(f"\n[run_experiment] Saved {len(saved)} visualization/table outputs to {args.viz_dir}:")
    for p in saved:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
