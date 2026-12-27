"""Dataset loading and client split builders for CIFAR-10 and Tiny-ImageNet."""

from __future__ import annotations

import numpy as np
import torch

from common.partition_methods import PARTITIONERS
from common.transform_methods import TRANSFORM

_HF_DATASET_CACHE: dict[tuple[str, str], object] = {}

DATASET_HF_MAP: dict[str, tuple[str, str, str, int]] = {
    # dataset_name -> (hf_repo, image_col, label_col, num_classes)
    "cifar10": ("uoft-cs/cifar10", "img", "label", 10),
    "tiny_imagenet": ("zh-plus/tiny-imagenet", "image", "label", 200),
}

DATASET_EVAL_SPLIT_MAP: dict[str, str] = {
    "cifar10": "test",
    "tiny_imagenet": "valid",
}


def resolve_device(device: torch.device | str | None) -> torch.device:
    """Resolve `torch.device` defaulting to CUDA when available."""
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if isinstance(device, str):
        return torch.device(device)
    return device


def load_hf_dataset_split(dataset_name: str = "cifar10", split: str = "train"):
    """Load and cache a HuggingFace dataset split for `cifar10` or `tiny_imagenet`."""
    ds_key = dataset_name.strip().lower()
    resolved_split = DATASET_EVAL_SPLIT_MAP.get(ds_key, split) if split == "test" else split
    key = (ds_key, resolved_split)
    if key not in _HF_DATASET_CACHE:
        from datasets import load_dataset

        if ds_key not in DATASET_HF_MAP:
            raise ValueError(
                f"Unsupported dataset '{dataset_name}'. Supported: {sorted(DATASET_HF_MAP.keys())}"
            )
        hf_repo, _, _, _ = DATASET_HF_MAP[ds_key]
        _HF_DATASET_CACHE[key] = load_dataset(hf_repo, split=resolved_split)
    return _HF_DATASET_CACHE[key]


def build_client_train_splits(
    partition_name: str,
    transform_name: str = "identity",
    seed: int = 42,
    num_partitions: int = 10,
    alpha: float = 0.3,
    test_size: float = 0.2,
    subsample_ratio: float = 1.0,
    dataset_name: str = "cifar10",
    return_val_splits: bool = False,
) -> list[tuple[torch.Tensor, np.ndarray]] | tuple[
    list[tuple[torch.Tensor, np.ndarray]],
    list[tuple[torch.Tensor, np.ndarray]],
]:
    """Build `(tr_imgs_0_1, tr_lbls)` client splits using `common.partition_methods.PARTITIONERS`."""
    del alpha
    from torchvision.transforms import ToTensor

    ds_key = dataset_name.strip().lower()
    _, img_col, lbl_col, _ = DATASET_HF_MAP[ds_key]
    hf_train = load_hf_dataset_split(ds_key, split="train")

    partitioner = PARTITIONERS[partition_name]
    partitioner.setup(hf_train, int(num_partitions))
    tf_obj = TRANSFORM[transform_name]
    to_tensor = ToTensor()

    train_splits: list[tuple[torch.Tensor, np.ndarray]] = []
    val_splits: list[tuple[torch.Tensor, np.ndarray]] = []

    for cid in range(int(num_partitions)):
        c_idx = np.asarray(
            partitioner.get_partition_indices(cid, seed=int(seed)), dtype=np.int64
        )
        rng_split = np.random.default_rng(int(seed) + cid * 17)
        perm_idx = rng_split.permutation(c_idx)
        if 0.0 < subsample_ratio < 1.0:
            keep = max(8, int(round(len(perm_idx) * subsample_ratio)))
            perm_idx = perm_idx[:keep]

        n_val = max(1, int(round(len(perm_idx) * test_size)))
        if len(perm_idx) - n_val < 2:
            n_val = max(0, len(perm_idx) - 2)
        val_idx = perm_idx[:n_val].tolist()
        tr_idx = perm_idx[n_val:].tolist()

        def _extract_tensor_pair(indices: list[int]) -> tuple[torch.Tensor, np.ndarray]:
            if not indices:
                img_sz = 64 if ds_key == "tiny_imagenet" else 32
                return torch.empty((0, 3, img_sz, img_sz), dtype=torch.float32), np.empty((0,), dtype=np.int64)
            subset = hf_train.select(indices)
            raw_imgs = torch.stack([to_tensor(item[img_col].convert("RGB")) for item in subset], dim=0)
            raw_lbls = torch.tensor(list(subset[lbl_col]), dtype=torch.long)
            t_gen = torch.Generator().manual_seed(int(seed) * 100 + cid)
            batch = tf_obj(
                {"img": raw_imgs, "label": raw_lbls},
                generator=t_gen,
                partition_id=cid,
                num_partitions=int(num_partitions),
            )
            out_imgs = batch["img"]
            out_lbls = (
                batch["label"].cpu().numpy()
                if isinstance(batch["label"], torch.Tensor)
                else np.asarray(batch["label"], dtype=np.int64)
            )
            return out_imgs, out_lbls

        train_splits.append(_extract_tensor_pair(tr_idx))
        if return_val_splits:
            val_splits.append(_extract_tensor_pair(val_idx))

    if return_val_splits:
        return train_splits, val_splits
    return train_splits
