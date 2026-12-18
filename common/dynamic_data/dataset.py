"""RAM-cached CIFAR-10 / CIFAR-100 base loader and unified TensorDict Dataset."""

from __future__ import annotations

import contextvars
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset

CIFAR10_STD_NORM = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
CIFAR10_STATS_NORM = ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
CIFAR100_STATS_NORM = ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))

SUPPORTED_DATASETS: tuple[str, ...] = ("cifar10", "cifar100")
DATASET_NUM_CLASSES: dict[str, int] = {
    "cifar10": 10,
    "cifar100": 100,
}

_ACTIVE_NUM_CLASSES_VAR: contextvars.ContextVar[int] = contextvars.ContextVar(
    "active_cifar_num_classes", default=10
)


def get_active_num_classes() -> int:
    """Return active dataset class count (`10` by default, `100` inside CIFAR-100 pipelines)."""
    return int(_ACTIVE_NUM_CLASSES_VAR.get())


@contextmanager
def active_num_classes_scope(num_classes: int) -> Iterator[None]:
    """Temporarily set active class count for 5-arg `TransformFn` calls (e.g. single-class CIFAR-100 clients)."""
    token = _ACTIVE_NUM_CLASSES_VAR.set(int(num_classes))
    try:
        yield
    finally:
        _ACTIVE_NUM_CLASSES_VAR.reset(token)

_BASE_TRAIN_CACHE_BY_DS: dict[str, tuple[torch.Tensor, np.ndarray, np.ndarray]] = {}
_BASE_TEST_CACHE_BY_DS: dict[tuple[str, bool], Dataset] = {}


def normalize_dataset_name(dataset_name: str = "cifar10") -> str:
    """Normalize dataset identifier to `'cifar10'` or `'cifar100'`."""
    key = str(dataset_name or "cifar10").strip().lower().replace("-", "").replace("_", "")
    if key not in DATASET_NUM_CLASSES:
        raise ValueError(
            f"Unsupported dataset_name='{dataset_name}'. Choose from: {list(SUPPORTED_DATASETS)}"
        )
    return key


def get_dataset_num_classes(dataset_name: str = "cifar10") -> int:
    """Return number of classes (`10` for CIFAR-10, `100` for CIFAR-100)."""
    return DATASET_NUM_CLASSES[normalize_dataset_name(dataset_name)]


def get_dataset_stats_norm(
    dataset_name: str = "cifar10",
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Return per-channel `(mean, std)` normalization statistics for CIFAR-10 or CIFAR-100."""
    ds = normalize_dataset_name(dataset_name)
    return CIFAR100_STATS_NORM if ds == "cifar100" else CIFAR10_STATS_NORM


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


def _default_cache_file(dataset_name: str = "cifar10") -> Path:
    ds = normalize_dataset_name(dataset_name)
    cache_dir = Path(__file__).resolve().parents[2] / "data"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{ds}_tensor_cache.pt"


def _hf_to_uint8_nchw(hf_split, label_col: str = "label") -> tuple[torch.Tensor, np.ndarray]:
    """Convert HuggingFace CIFAR-10 / CIFAR-100 split into uint8 [N, 3, 32, 32] and int64 labels."""
    img_col = "img" if "img" in hf_split.column_names else "image"
    arr = np.stack([np.asarray(img, dtype=np.uint8) for img in hf_split[img_col]], axis=0)
    imgs_u8 = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()
    labels = np.asarray(hf_split[label_col], dtype=np.int64)
    return imgs_u8, labels


def _load_via_torchvision(dataset_name: str, cache_dir: Path) -> dict[str, Any]:
    """Fallback loader via `torchvision.datasets.CIFAR10 / CIFAR100` when HF cache is offline/unavailable."""
    from torchvision.datasets import CIFAR10, CIFAR100

    ds_cls = CIFAR100 if dataset_name == "cifar100" else CIFAR10
    tv_root = str(cache_dir / "torchvision")
    tr_ds = ds_cls(root=tv_root, train=True, download=True)
    te_ds = ds_cls(root=tv_root, train=False, download=True)
    tr_u8 = torch.from_numpy(np.asarray(tr_ds.data, dtype=np.uint8)).permute(0, 3, 1, 2).contiguous()
    tr_y = np.asarray(tr_ds.targets, dtype=np.int64)
    te_u8 = torch.from_numpy(np.asarray(te_ds.data, dtype=np.uint8)).permute(0, 3, 1, 2).contiguous()
    te_y = np.asarray(te_ds.targets, dtype=np.int64)
    return {"tr_u8": tr_u8, "tr_y": tr_y, "te_u8": te_u8, "te_y": te_y}


def _ensure_cifar_cache(dataset_name: str = "cifar10") -> dict[str, Any]:
    ds = normalize_dataset_name(dataset_name)
    cache_path = _default_cache_file(ds)
    if cache_path.exists():
        return torch.load(cache_path, weights_only=False)

    hf_repo = "uoft-cs/cifar100" if ds == "cifar100" else "uoft-cs/cifar10"
    try:
        ds_train = load_dataset(hf_repo, split="train")
        ds_test = load_dataset(hf_repo, split="test")
        lbl_col = "fine_label" if "fine_label" in ds_train.column_names else "label"
        tr_u8, tr_y = _hf_to_uint8_nchw(ds_train, label_col=lbl_col)
        te_u8, te_y = _hf_to_uint8_nchw(ds_test, label_col=lbl_col)
        payload = {"tr_u8": tr_u8, "tr_y": tr_y, "te_u8": te_u8, "te_y": te_y}
    except Exception:
        payload = _load_via_torchvision(ds, cache_path.parent)

    torch.save(payload, cache_path)
    return payload


def load_base_cifar10_train(
    dataset_name: str = "cifar10",
) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Load CIFAR-10 or CIFAR-100 train split into RAM once as `(images[50000,3,32,32], labels[50000], feats[50000,12])`."""
    ds = normalize_dataset_name(dataset_name)
    if ds in _BASE_TRAIN_CACHE_BY_DS:
        return _BASE_TRAIN_CACHE_BY_DS[ds]

    payload = _ensure_cifar_cache(ds)
    imgs = payload["tr_u8"].float().div_(255.0)
    labels = np.asarray(payload["tr_y"], dtype=np.int64)

    mean_rgb = imgs.mean(dim=(2, 3))
    std_rgb = imgs.std(dim=(2, 3))
    top_rgb = imgs[:, :, :16, :].mean(dim=(2, 3))
    bot_rgb = imgs[:, :, 16:, :].mean(dim=(2, 3))
    feats = torch.cat([mean_rgb, std_rgb, top_rgb, bot_rgb], dim=1).numpy().astype(np.float32)

    _BASE_TRAIN_CACHE_BY_DS[ds] = (imgs, labels, feats)
    return _BASE_TRAIN_CACHE_BY_DS[ds]


load_base_cifar_train = load_base_cifar10_train


def load_cifar10_test_fast(
    batch_size: int = 128,
    cifar_stats: bool = False,
    dataset_name: str = "cifar10",
) -> DataLoader:
    """Fast RAM-cached centralized CIFAR-10 or CIFAR-100 test DataLoader."""
    ds = normalize_dataset_name(dataset_name)
    key = (ds, bool(cifar_stats))
    if key not in _BASE_TEST_CACHE_BY_DS:
        payload = _ensure_cifar_cache(ds)
        imgs = payload["te_u8"].float().div_(255.0)
        labels = np.asarray(payload["te_y"], dtype=np.int64)
        norm_mean, norm_std = (
            get_dataset_stats_norm(ds) if cifar_stats else CIFAR10_STD_NORM
        )
        _BASE_TEST_CACHE_BY_DS[key] = RoundDynamicDataset(
            imgs, labels, norm_mean, norm_std, augment=False
        )
    return DataLoader(_BASE_TEST_CACHE_BY_DS[key], batch_size=batch_size, shuffle=False)


load_cifar_test_fast = load_cifar10_test_fast
