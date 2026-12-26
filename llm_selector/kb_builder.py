"""Unified Knowledge Base Builder for Dynamic FL Aggregator Selection.

Generates `len(PARTITIONERS) * seeds_per_partition` scenarios (default: 11 * 20 = 220 samples)
by drawing random data seeds per partitioner, extracting the 16 pre-aggregation signals at t=0,
and running all 12 candidate FL aggregation algorithms to convergence.

Each output JSONL record contains:
  - `data_signals` ([16 x K]) and `data_signals_summary` (16 x 4 = 64-D) at t=0
  - `client_mean_acc` ([12]) & `client_mean_ranking` (sorted algo IDs descending)
  - `global_test_acc` ([12]) & `global_test_ranking` (sorted algo IDs descending)
  - `best_algo_id`, `top3_algo_ids`, and `accuracy_mean` (for direct RAG retrieval)
"""

from __future__ import annotations

import argparse
import copy
import json
import pathlib
import random
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from flwr.common import ArrayRecord, MetricRecord, RecordDict

from common.partition_methods import PARTITIONERS
from llm_selector.algo_catalog import ALL12_CATALOG, AlgoEntry, get_algo_index_map, instantiate_strategy
from llm_selector.client_signals import (
    SIGNAL_NAMES,
    extract_client_signals_from_splits,
)
from llm_selector.fast_ops import (
    fast_eval_accuracy,
    fast_full_batch_grad_norm_sq,
    fast_jsd_bound_disagreement,
    fast_train_ce,
)
from llm_selector.signals.splits import (
    DATASET_HF_MAP,
    build_client_train_splits,
    load_hf_dataset_split,
    resolve_device,
)


class KBNet(nn.Module):
    """Standard LeNet-style CNN supporting CIFAR-10 (3x32x32, 10), MNIST (1x28x28, 10), and CIFAR-100 (3x32x32, 100)."""

    def __init__(self, in_channels: int = 3, num_classes: int = 10, image_size: int = 32) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        feat_dim = ((image_size - 4) // 2 - 4) // 2
        self.fc1 = nn.Linear(16 * feat_dim * feat_dim, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


def load_kb_jsonl(path: str | pathlib.Path) -> list[dict[str, Any]]:
    """Load knowledge-base records from a JSONL file."""
    p = pathlib.Path(path)
    if not p.is_file():
        return []
    records: list[dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                records.append(obj)
        except json.JSONDecodeError:
            continue
    return records


def _build_global_test_tensors(dataset_name: str) -> tuple[torch.Tensor, torch.Tensor, int, int, int]:
    """Load standard centralized test split as `(imgs_norm, labels, in_channels, image_size, num_classes)`."""
    from torchvision.transforms import ToTensor

    ds_key = dataset_name.strip().lower()
    _, img_col, lbl_col, num_classes = DATASET_HF_MAP[ds_key]
    hf_test = load_hf_dataset_split(ds_key, split="test")
    to_tensor = ToTensor()

    imgs = torch.stack([to_tensor(item[img_col]) for item in hf_test], dim=0).float()
    lbls = torch.tensor(list(hf_test[lbl_col]), dtype=torch.long)
    in_ch = int(imgs.shape[1])
    img_sz = int(imgs.shape[2])
    imgs_norm = (imgs - 0.5) / 0.5
    return imgs_norm, lbls, in_ch, img_sz, num_classes


def _compute_client_metrics_for_strategy(
    entry: AlgoEntry,
    model_before: nn.Module,
    tr_imgs_norm: torch.Tensor,
    tr_lbls: torch.Tensor,
    train_loss: float,
    num_classes: int,
    device: torch.device,
) -> dict[str, Any]:
    """Compute exact client-side metrics expected by `entry`'s strategy."""
    n_k = int(tr_lbls.numel())
    metrics: dict[str, Any] = {
        "num-examples": n_k,
        "train_loss": float(train_loss),
    }
    counts = np.bincount(tr_lbls.cpu().numpy(), minlength=num_classes).astype(np.float64)
    probs = counts / max(1.0, float(n_k))
    nz = probs[probs > 0.0]

    if entry.name == "FedDisco":
        metrics["discrepancy"] = float(np.sum(np.abs(probs - 1.0 / float(num_classes))))
    elif entry.name == "FedImp":
        ent = float(-np.sum(nz * np.log(nz)) / np.log(float(num_classes))) if nz.size > 0 else 0.0
        metrics["label_entropy"] = max(0.0, min(1.0, ent))
    elif entry.name == "FedLA":
        metrics["label_counts"] = counts.tolist()
    elif entry.name == "FedGBE":
        metrics["bound_disagreement"] = float(
            fast_jsd_bound_disagreement(model_before, tr_imgs_norm, tr_lbls, device=device)
        )
    elif entry.name == "FedAAW":
        metrics["grad_norm_sq"] = float(
            fast_full_batch_grad_norm_sq(model_before, tr_imgs_norm, tr_lbls, device=device)
        )
    return metrics


def _run_algorithm_to_convergence(
    entry: AlgoEntry,
    init_state_dict: dict[str, torch.Tensor],
    train_splits_norm: list[tuple[torch.Tensor, torch.Tensor]],
    val_splits_norm: list[tuple[torch.Tensor, torch.Tensor]],
    test_imgs_norm: torch.Tensor,
    test_lbls: torch.Tensor,
    *,
    in_channels: int,
    image_size: int,
    num_classes: int,
    max_rounds: int,
    local_epochs: int,
    batch_size: int,
    lr: float,
    patience: int,
    min_delta: float,
    seed: int,
    device: torch.device,
) -> tuple[float, float]:
    """Run one FL algorithm until convergence and return `(client_mean_acc, global_test_acc)`."""
    torch.manual_seed(int(seed))
    strategy, _ = instantiate_strategy(entry, seed=int(seed))
    global_model = KBNet(in_channels=in_channels, num_classes=num_classes, image_size=image_size).to(device)
    global_model.load_state_dict(copy.deepcopy(init_state_dict))

    best_global_acc = -1.0
    best_client_acc = 0.0
    stale_rounds = 0

    for srv_round in range(1, int(max_rounds) + 1):
        replies: list[RecordDict] = []
        global_sd = copy.deepcopy(global_model.state_dict())

        for cid, (tr_x, tr_y) in enumerate(train_splits_norm):
            if int(tr_y.numel()) == 0:
                continue
            local_model = KBNet(
                in_channels=in_channels, num_classes=num_classes, image_size=image_size
            ).to(device)
            local_model.load_state_dict(copy.deepcopy(global_sd))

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
            c_metrics = _compute_client_metrics_for_strategy(
                entry,
                model_before,
                tr_x,
                tr_y,
                tr_loss,
                num_classes=num_classes,
                device=device,
            )
            replies.append(
                RecordDict(
                    {
                        "arrays": ArrayRecord(local_model.state_dict()),
                        "metrics": MetricRecord(c_metrics),
                    }
                )
            )

        if not replies:
            break

        # Aggregate via the algorithm's Flower strategy
        agg_arrays, _ = strategy.aggregate_train(server_round=srv_round, replies=replies)
        if agg_arrays is not None:
            global_model.load_state_dict(agg_arrays.to_torch_state_dict(), strict=True)

        # Evaluate on standard global test set and per-client validation sets
        g_acc = float(fast_eval_accuracy(global_model, test_imgs_norm, test_lbls, device=device))
        c_accs = [
            float(fast_eval_accuracy(global_model, vx, vy, device=device))
            for vx, vy in val_splits_norm
            if int(vy.numel()) > 0
        ]
        c_mean = float(np.mean(c_accs)) if c_accs else g_acc

        if g_acc > best_global_acc + float(min_delta):
            best_global_acc = g_acc
            best_client_acc = c_mean
            stale_rounds = 0
        else:
            stale_rounds += 1
            if patience > 0 and stale_rounds >= int(patience):
                break

    return round(best_client_acc, 4), round(best_global_acc, 4)


def build_knowledge_base(
    *,
    dataset_name: str = "cifar10",
    seeds_per_partition: int = 20,
    num_clients: int = 10,
    max_rounds: int = 20,
    local_epochs: int = 1,
    batch_size: int = 64,
    lr: float = 0.01,
    patience: int = 5,
    min_delta: float = 0.002,
    base_rng_seed: int = 2026,
    output_path: str | pathlib.Path = "results/kb_cifar10_220.jsonl",
    entries: list[AlgoEntry] | None = None,
    device: torch.device | str | None = None,
) -> list[dict[str, Any]]:
    """Generate the unified RAG knowledge base (`11 partitioners x seeds_per_partition` samples)."""
    exec_device = resolve_device(device)
    algos = list(entries) if entries is not None else list(ALL12_CATALOG)
    out_p = pathlib.Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    existing = load_kb_jsonl(out_p)
    done_keys = {str(r.get("sample_key")) for r in existing}
    records = list(existing)

    test_imgs_norm, test_lbls, in_ch, img_sz, num_classes = _build_global_test_tensors(dataset_name)
    rng = random.Random(int(base_rng_seed))

    for p_name in PARTITIONERS.keys():
        # Draw distinct random seeds for this partitioner
        seeds = [rng.randint(1, 1_000_000) for _ in range(int(seeds_per_partition))]
        for seed in seeds:
            sample_key = f"{dataset_name}__{p_name}__identity__seed{seed}"
            if sample_key in done_keys:
                continue

            train_splits, val_splits = build_client_train_splits(
                partition_name=p_name,
                transform_name="identity",
                seed=seed,
                num_partitions=num_clients,
                dataset_name=dataset_name,
                return_val_splits=True,
            )

            # Initialize shared w_0 for fair comparison and Signal #16 extraction at t=0
            torch.manual_seed(int(seed))
            init_model = KBNet(in_channels=in_ch, num_classes=num_classes, image_size=img_sz)
            init_sd = copy.deepcopy(init_model.state_dict())

            sig_out = extract_client_signals_from_splits(
                client_splits=train_splits,
                num_classes=num_classes,
                device=exec_device,
                model=init_model,
            )

            train_splits_norm = [
                ((x.float() - 0.5) / 0.5, torch.as_tensor(y, dtype=torch.long))
                for x, y in train_splits
            ]
            val_splits_norm = [
                ((x.float() - 0.5) / 0.5, torch.as_tensor(y, dtype=torch.long))
                for x, y in val_splits
            ]

            client_mean_acc: list[float] = []
            global_test_acc: list[float] = []
            for entry in algos:
                c_acc, g_acc = _run_algorithm_to_convergence(
                    entry=entry,
                    init_state_dict=init_sd,
                    train_splits_norm=train_splits_norm,
                    val_splits_norm=val_splits_norm,
                    test_imgs_norm=test_imgs_norm,
                    test_lbls=test_lbls,
                    in_channels=in_ch,
                    image_size=img_sz,
                    num_classes=num_classes,
                    max_rounds=max_rounds,
                    local_epochs=local_epochs,
                    batch_size=batch_size,
                    lr=lr,
                    patience=patience,
                    min_delta=min_delta,
                    seed=seed,
                    device=exec_device,
                )
                client_mean_acc.append(c_acc)
                global_test_acc.append(g_acc)

            client_ranking = [
                algos[i].algo_id
                for i in sorted(range(len(algos)), key=lambda i: (-client_mean_acc[i], i))
            ]
            global_ranking = [
                algos[i].algo_id
                for i in sorted(range(len(algos)), key=lambda i: (-global_test_acc[i], i))
            ]

            record: dict[str, Any] = {
                "sample_key": sample_key,
                "dataset_name": dataset_name,
                "partition_name": p_name,
                "transform_name": "identity",
                "seed": int(seed),
                "num_clients": int(num_clients),
                "signal_names": list(SIGNAL_NAMES),
                "data_signals": sig_out["data_signals"],
                "data_signals_summary": sig_out["data_signals_summary"],
                "algo_index_map": get_algo_index_map(algos),
                "client_mean_acc": client_mean_acc,
                "client_mean_ranking": client_ranking,
                "global_test_acc": global_test_acc,
                "global_test_ranking": global_ranking,
                "accuracy_mean": global_test_acc,
                "best_algo_id": global_ranking[0],
                "top3_algo_ids": global_ranking[:3],
            }

            with out_p.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            records.append(record)
            done_keys.add(sample_key)
            print(
                f"[KB] {sample_key} | best_global={global_ranking[0]} "
                f"({max(global_test_acc):.4f}) | best_client={client_ranking[0]} "
                f"({max(client_mean_acc):.4f})",
                flush=True,
            )

    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Build unified RAG knowledge base (11 partitioners x N seeds).")
    parser.add_argument("--dataset", type=str, default="cifar10", choices=["cifar10", "mnist", "cifar100"])
    parser.add_argument("--seeds-per-partition", type=int, default=20)
    parser.add_argument("--num-clients", type=int, default=10)
    parser.add_argument("--max-rounds", type=int, default=20)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--base-seed", type=int, default=2026)
    parser.add_argument("--out", type=str, default="results/kb_cifar10_220.jsonl")
    args = parser.parse_args()

    build_knowledge_base(
        dataset_name=args.dataset,
        seeds_per_partition=args.seeds_per_partition,
        num_clients=args.num_clients,
        max_rounds=args.max_rounds,
        local_epochs=args.local_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        base_rng_seed=args.base_seed,
        output_path=args.out,
    )


if __name__ == "__main__":
    main()
