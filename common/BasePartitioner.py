"""Abstract base class for dataset partitioners synchronized by ``data_seed``."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class BasePartitioner(ABC):
    """Base interface for all FL horizontal dataset partitioners.

    All clients sharing the same ``data_seed`` receive the same deterministic
    partition indices. When ``seed`` does not change across rounds, the cached
    ``_partition_indices`` is reused without recomputing the split.
    """

    def __init__(
        self,
        num_partitions: int | None = None,
        dataset: Any | None = None,
        seed: int = 42,
    ) -> None:
        self.num_partitions = num_partitions
        self.dataset = dataset
        self._seed = int(seed)
        self._rng = np.random.default_rng(self._seed)
        self._partition_indices: dict[int, list[int]] | None = None
        self._labels_cache: np.ndarray | None = None
        self._features_cache: np.ndarray | None = None

    def setup(self, dataset: Any, num_partitions: int) -> None:
        """Bind dataset and partition count; reset cache if either changed."""
        if self.dataset is not dataset or self.num_partitions != num_partitions:
            self.dataset = dataset
            self.num_partitions = num_partitions
            self._partition_indices = None
            self._labels_cache = None
            self._features_cache = None

    def get_seed(self) -> int:
        """Return the active partition seed."""
        return self._seed

    def set_seed(self, value: int) -> None:
        """Update seed and invalidate cached partition indices if seed changed."""
        value = int(value)
        if value != self._seed:
            self._seed = value
            self._rng = np.random.default_rng(self._seed)
            self._partition_indices = None

    def _get_labels(self) -> np.ndarray:
        """Extract 1D integer label array from ``self.dataset`` (cached)."""
        if self._labels_cache is not None:
            return self._labels_cache
        if self.dataset is None:
            raise ValueError("Dataset has not been set on partitioner.")

        if isinstance(self.dataset, dict) and "label" in self.dataset:
            labels = np.asarray(self.dataset["label"], dtype=np.int64)
        elif hasattr(self.dataset, "column_names") and "label" in self.dataset.column_names:
            labels = np.asarray(self.dataset["label"], dtype=np.int64)
        elif hasattr(self.dataset, "targets"):
            labels = np.asarray(self.dataset.targets, dtype=np.int64)
        elif hasattr(self.dataset, "labels"):
            labels = np.asarray(self.dataset.labels, dtype=np.int64)
        else:
            labels = np.asarray([int(item["label"]) for item in self.dataset], dtype=np.int64)

        self._labels_cache = labels
        return labels

    def _get_image_features(self) -> np.ndarray | None:
        """Extract lightweight 6-D RGB mean/std descriptors for embedding partitioners."""
        if self._features_cache is not None:
            return self._features_cache
        if self.dataset is None:
            return None

        if isinstance(self.dataset, dict) and "features" in self.dataset:
            self._features_cache = np.asarray(self.dataset["features"], dtype=np.float32)
            return self._features_cache

        if hasattr(self.dataset, "features_6d") and self.dataset.features_6d is not None:
            self._features_cache = np.asarray(self.dataset.features_6d, dtype=np.float32)
            return self._features_cache

        imgs_col = None
        if isinstance(self.dataset, dict) and "img" in self.dataset:
            imgs_col = self.dataset["img"]
        elif hasattr(self.dataset, "column_names") and "img" in self.dataset.column_names:
            imgs_col = self.dataset["img"]

        if imgs_col is None:
            return None

        feats_list: list[np.ndarray] = []
        for img in imgs_col:
            arr = np.asarray(img, dtype=np.float32)
            if arr.max() > 1.5:
                arr = arr / 255.0
            if arr.ndim == 3:
                # Handle HWC or CHW
                if arr.shape[-1] in (1, 3):
                    mean = arr.mean(axis=(0, 1))
                    std = arr.std(axis=(0, 1))
                else:
                    mean = arr.mean(axis=(1, 2))
                    std = arr.std(axis=(1, 2))
                feats_list.append(np.concatenate([mean, std], axis=0))
            else:
                flat = arr.reshape(-1)
                feats_list.append(np.array([flat.mean(), flat.std()], dtype=np.float32))

        self._features_cache = np.asarray(feats_list, dtype=np.float32)
        return self._features_cache

    @abstractmethod
    def _build_partitions(self) -> dict[int, list[int]]:
        """Build mapping ``{partition_id: [sample_idx, ...]}`` using ``self._rng``."""
        pass

    def get_partition_indices(
        self, partition_id: int, seed: int | None = None
    ) -> list[int]:
        """Return cached list of sample indices for ``partition_id``."""
        if self.dataset is None or self.num_partitions is None:
            raise ValueError("Dataset and num_partitions must be configured via setup().")
        if seed is not None:
            self.set_seed(seed)
        if self._partition_indices is None:
            self._partition_indices = self._build_partitions()
        return self._partition_indices[partition_id]

    def load_partition(self, partition_id: int, seed: int | None = None) -> Any:
        """Return the dataset subset assigned to ``partition_id``."""
        indices = self.get_partition_indices(partition_id, seed=seed)
        if hasattr(self.dataset, "select"):
            return self.dataset.select(indices)
        return indices
