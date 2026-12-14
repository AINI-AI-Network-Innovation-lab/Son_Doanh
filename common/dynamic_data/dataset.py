"""RAM-cached CIFAR-10 base loader and unified TensorDict Dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset

CIFAR10_STD_NORM = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
CIFAR10_STATS_NORM = ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))

_BASE_TRAIN_CACHE: Optional[tuple[torch.Tensor, np.ndarray, np.ndarray]] = None
_BASE_TEST_CACHE: dict[bool, Dataset] = {}


class RoundDynamicDataset(Dataset):
    """Unified TensorDict dataset yielding ``{'img', 'label'}`` after dynamic transforms."""

    def __init__(
        self,
        images_0_1: torch.Tensor,
        labels: np.ndarray,
        norm_mean: tuple[float, float, float],
        norm_std: tuple[float, float, float],
        augment: bool = False,
    ) -> None:
        self.labels = torch.as_tensor(labels, dtype=torch.long)
        self.augment = augment
        mean = torch.tensor(norm_mean, dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor(norm_std, dtype=torch.float32).view(3, 1, 1)
        if augment:
            self.images = images_0_1.clone()
            self.mean = mean
            self.std = std
        else:
            self.images = (images_0_1 - mean) / std
            self.mean = None
            self.std = None

    def __len__(self) -> int:
        return int(self.labels.size(0))

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        img = self.images[idx]
        if self.augment:
            padded = F.pad(img, (4, 4, 4, 4), mode="constant", value=0.0)
            top = int(torch.randint(0, 9, (1,)).item())
            left = int(torch.randint(0, 9, (1,)).item())
            img = padded[:, top : top + 32, left : left + 32]
            if bool(torch.rand(1).item() < 0.5):
                img = torch.flip(img, dims=[2])
            img = (img - self.mean) / self.std
        return {"img": img, "label": self.labels[idx]}


def _default_cache_file() -> Path:
    cache_dir = Path(__file__).resolve().parents[2] / "data"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / "cifar10_tensor_cache.pt"


def _hf_to_uint8_nchw(hf_split) -> tuple[torch.Tensor, np.ndarray]:
    """Convert HuggingFace CIFAR-10 split into uint8 [N, 3, 32, 32] and int64 labels."""
    arr = np.stack([np.asarray(img, dtype=np.uint8) for img in hf_split["img"]], axis=0)
    imgs_u8 = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()
    labels = np.asarray(hf_split["label"], dtype=np.int64)
    return imgs_u8, labels


def _ensure_cifar10_cache() -> dict[str, Any]:
    cache_path = _default_cache_file()
    if cache_path.exists():
        return torch.load(cache_path, weights_only=False)
    ds_train = load_dataset("uoft-cs/cifar10", split="train")
    ds_test = load_dataset("uoft-cs/cifar10", split="test")
    tr_u8, tr_y = _hf_to_uint8_nchw(ds_train)
    te_u8, te_y = _hf_to_uint8_nchw(ds_test)
    payload = {"tr_u8": tr_u8, "tr_y": tr_y, "te_u8": te_u8, "te_y": te_y}
    torch.save(payload, cache_path)
    return payload


def load_base_cifar10_train() -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Load CIFAR-10 train split into RAM once as (images[50000,3,32,32], labels[50000], feats[50000,12])."""
    global _BASE_TRAIN_CACHE
    if _BASE_TRAIN_CACHE is not None:
        return _BASE_TRAIN_CACHE

    payload = _ensure_cifar10_cache()
    imgs = payload["tr_u8"].float().div_(255.0)
    labels = np.asarray(payload["tr_y"], dtype=np.int64)

    mean_rgb = imgs.mean(dim=(2, 3))
    std_rgb = imgs.std(dim=(2, 3))
    top_rgb = imgs[:, :, :16, :].mean(dim=(2, 3))
    bot_rgb = imgs[:, :, 16:, :].mean(dim=(2, 3))
    feats = torch.cat([mean_rgb, std_rgb, top_rgb, bot_rgb], dim=1).numpy().astype(np.float32)

    _BASE_TRAIN_CACHE = (imgs, labels, feats)
    return _BASE_TRAIN_CACHE


def load_cifar10_test_fast(
    batch_size: int = 128, cifar_stats: bool = False
) -> DataLoader:
    """Fast RAM-cached centralized CIFAR-10 test DataLoader."""
    if cifar_stats not in _BASE_TEST_CACHE:
        payload = _ensure_cifar10_cache()
        imgs = payload["te_u8"].float().div_(255.0)
        labels = np.asarray(payload["te_y"], dtype=np.int64)
        norm_mean, norm_std = CIFAR10_STATS_NORM if cifar_stats else CIFAR10_STD_NORM
        _BASE_TEST_CACHE[cifar_stats] = RoundDynamicDataset(
            imgs, labels, norm_mean, norm_std, augment=False
        )
    return DataLoader(_BASE_TEST_CACHE[cifar_stats], batch_size=batch_size, shuffle=False)
