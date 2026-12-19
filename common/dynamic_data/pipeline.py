"""Per-round strategy selection and unified 3-stage dynamic CIFAR-10 loader."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from torch.utils.data import DataLoader

from common.dynamic_data.contracts import (
    ClientRawSplit,
    validate_partition_output,
    validate_transform_output,
)
from common.dynamic_data.dataset import (
    CIFAR10_STATS_NORM,
    CIFAR10_STD_NORM,
    RoundDynamicDataset,
    active_num_classes_scope,
    get_dataset_num_classes,
    get_dataset_stats_norm,
    load_base_cifar10_train,
    normalize_dataset_name,
)
from common.dynamic_data.partitioners import PARTITION_REGISTRY
from common.dynamic_data.transforms import TRANSFORM_REGISTRY

_ROUND_INDEX_CACHE: dict[tuple[str, int, int, str, int], dict[int, np.ndarray]] = {}


def select_round_strategy(
    server_round: int,
    base_seed: int = 42,
    schedule_mode: str = "random",
    partition_pool: Optional[list[str]] = None,
    transform_pool: Optional[list[str]] = None,
    phase_len: int = 5,
) -> tuple[str, str, int]:
    """Deterministically pick (partition_name, transform_name, round_seed) for `server_round`."""
    p_list = partition_pool or list(PARTITION_REGISTRY.keys())
    t_list = transform_pool or list(TRANSFORM_REGISTRY.keys())
    round_seed = int(base_seed + server_round * 1009)
    rng = np.random.default_rng(round_seed)

    if schedule_mode == "cyclic":
        p_name = p_list[(server_round - 1) % len(p_list)]
        t_name = t_list[(server_round - 1) % len(t_list)]
    elif schedule_mode == "phased":
        if server_round <= 3:
            p_name, t_name = "balanced_iid", "identity"
        elif server_round <= 6:
            p_name, t_name = "inner_dirichlet", "brightness_contrast_shift"
        else:
            p_name, t_name = "classwise_dirichlet", "heterogeneous_label_noise"
    elif schedule_mode == "block":
        # Hold BOTH (partition, transform) AND client data split (`round_seed`) strictly fixed
        # for a random duration n in [2, max_phase_len] (n <= 5 by default), then shift to a new regime.
        max_len = max(1, int(phase_len))
        min_len = 2 if max_len >= 2 else 1
        target_round = max(1, int(server_round))
        blk_rng = np.random.default_rng(int(base_seed) * 31 + 17)

        p_cycle: list[str] = []
        t_cycle: list[str] = []
        p_name, t_name = p_list[0], t_list[0]
        cur_end = 0
        block_idx = 0
        while cur_end < target_round:
            if not p_cycle:
                p_cycle = [str(p_list[i]) for i in blk_rng.permutation(len(p_list))]
                if cur_end > 0 and len(p_cycle) > 1 and p_cycle[0] == p_name:
                    p_cycle[0], p_cycle[-1] = p_cycle[-1], p_cycle[0]
            if not t_cycle:
                t_cycle = [str(t_list[i]) for i in blk_rng.permutation(len(t_list))]
                if cur_end > 0 and len(t_cycle) > 1 and t_cycle[0] == t_name:
                    t_cycle[0], t_cycle[-1] = t_cycle[-1], t_cycle[0]
            p_name = p_cycle.pop(0)
            t_name = t_cycle.pop(0)
            if p_name == "left_tail_overfit" and t_name == "heterogeneous_label_noise":
                t_name = "identity"
            dur = int(blk_rng.integers(min_len, max_len + 1))
            cur_end += dur
            block_idx += 1
        # Keep round_seed constant across all rounds inside the same phase so client datasets stay fixed
        round_seed = int(base_seed + block_idx * 1009)
    else:  # "random" (default)
        p_name = str(p_list[int(rng.integers(0, len(p_list)))])
        t_name = str(t_list[int(rng.integers(0, len(t_list)))])
        if p_name == "left_tail_overfit" and t_name == "heterogeneous_label_noise":
            t_name = "identity"

    return p_name, t_name, round_seed


def load_dynamic_cifar10_partition(
    partition_id: int,
    num_partitions: int,
    batch_size: int,
    server_round: int = 1,
    base_seed: int = 42,
    schedule_mode: str = "random",
    alpha: float = 0.3,
    test_size: float = 0.2,
    augment: bool = False,
    cifar_stats: bool = False,
    partition_name_override: Optional[str] = None,
    transform_name_override: Optional[str] = None,
    dataset_name: str = "cifar10",
    phase_len: int = 5,
) -> tuple[DataLoader, DataLoader, list[int], dict[str, Any]]:
    """Run Step 1 (Partition + Validate) -> Step 2 (Transform + Validate) -> Step 3 (DataLoader)."""
    ds_name = normalize_dataset_name(dataset_name)
    imgs_all, y_all, feats_all = load_base_cifar10_train(dataset_name=ds_name)

    p_name, t_name, round_seed = select_round_strategy(
        server_round=server_round,
        base_seed=base_seed,
        schedule_mode=schedule_mode,
        phase_len=phase_len,
    )
    if partition_name_override is not None:
        p_name = partition_name_override
    if transform_name_override is not None:
        t_name = transform_name_override

    # Step 1: Partition indices + validate output contract
    cache_key = (ds_name, server_round, num_partitions, p_name, round_seed)
    if cache_key not in _ROUND_INDEX_CACHE:
        _ROUND_INDEX_CACHE.clear()
        raw_parts = PARTITION_REGISTRY[p_name](
            y_all, feats_all, num_partitions, round_seed, {"alpha": alpha}
        )
        _ROUND_INDEX_CACHE[cache_key] = validate_partition_output(
            raw_parts, num_partitions=num_partitions, n_total=len(y_all), name=p_name
        )

    client_indices = _ROUND_INDEX_CACHE[cache_key][partition_id]
    rng_split = np.random.default_rng(round_seed + partition_id * 17)
    perm_idx = rng_split.permutation(client_indices)

    n_val = max(1, int(round(len(perm_idx) * test_size)))
    if len(perm_idx) - n_val < 2:
        n_val = max(0, len(perm_idx) - 2)
    val_idx = perm_idx[:n_val]
    tr_idx = perm_idx[n_val:]

    # Step 2: Client-level transform + validate output contract
    tr_raw = ClientRawSplit(
        images_0_1=imgs_all[tr_idx].clone(),
        labels=y_all[tr_idx].copy(),
        partition_id=partition_id,
        num_partitions=num_partitions,
        round_seed=round_seed,
    )
    val_raw = ClientRawSplit(
        images_0_1=imgs_all[val_idx].clone(),
        labels=y_all[val_idx].copy(),
        partition_id=partition_id,
        num_partitions=num_partitions,
        round_seed=round_seed,
    )
    tf_fn = TRANSFORM_REGISTRY[t_name]
    with active_num_classes_scope(get_dataset_num_classes(ds_name)):
        tr_imgs, tr_lbls = validate_transform_output(
            *tf_fn(tr_raw.images_0_1, tr_raw.labels, tr_raw.partition_id, tr_raw.num_partitions, tr_raw.round_seed),
            expected_shape=tuple(tr_raw.images_0_1.shape),
            name=t_name,
        )
        val_imgs, val_lbls = validate_transform_output(
            *tf_fn(val_raw.images_0_1, val_raw.labels, val_raw.partition_id, val_raw.num_partitions, val_raw.round_seed),
            expected_shape=tuple(val_raw.images_0_1.shape),
            name=t_name,
        )

    # Step 3: Normalize & wrap into unified DataLoaders
    use_stats = cifar_stats or augment
    norm_mean, norm_std = (
        get_dataset_stats_norm(ds_name) if use_stats else CIFAR10_STD_NORM
    )
    train_ds = RoundDynamicDataset(tr_imgs, tr_lbls, norm_mean, norm_std, augment=augment)
    val_ds = RoundDynamicDataset(val_imgs, val_lbls, norm_mean, norm_std, augment=False)

    trainloader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    valloader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    round_meta = {
        "dataset_name": ds_name,
        "server_round": int(server_round),
        "partition_name": p_name,
        "transform_name": t_name,
        "round_seed": int(round_seed),
        "num_examples": int(len(train_ds)),
    }
    return trainloader, valloader, tr_lbls.tolist(), round_meta
