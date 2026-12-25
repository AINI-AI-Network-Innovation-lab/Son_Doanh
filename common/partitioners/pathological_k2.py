"""Pathological K=2 classes-per-client partitioner."""

from __future__ import annotations

import numpy as np

from common.BasePartitioner import BasePartitioner


class PathologicalK2Partitioner(BasePartitioner):
    """Each client receives exactly ``classes_per_client`` classes."""

    def __init__(self, classes_per_client: int = 2, **kwargs) -> None:
        super().__init__(**kwargs)
        self.classes_per_client = int(classes_per_client)

    def _build_partitions(self) -> dict[int, list[int]]:
        y = self._get_labels()
        K = int(self.num_partitions)
        classes = self._rng.permutation(np.unique(y))
        C = len(classes)

        client_classes: dict[int, list[int]] = {k: [] for k in range(K)}
        for k in range(K):
            for j in range(self.classes_per_client):
                client_classes[k].append(int(classes[(k + j) % C]))

        class_owners: dict[int, list[int]] = {int(c): [] for c in classes}
        for k, cls_list in client_classes.items():
            for c in cls_list:
                class_owners[c].append(k)

        out: dict[int, list[int]] = {k: [] for k in range(K)}
        for c in classes:
            owners = class_owners[int(c)]
            if not owners:
                continue
            idx_c = self._rng.permutation(np.where(y == c)[0])
            for owner, chunk in zip(owners, np.array_split(idx_c, len(owners))):
                out[owner].extend(chunk.tolist())
        return out
