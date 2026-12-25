"""Heterogeneous symmetric label noise transform."""

from __future__ import annotations

from typing import Any

import torch

from common.BaseTransform import BaseTransform


class HeterogeneousLabelNoiseTransform(BaseTransform):
    """Flip ``flip_prob`` labels randomly on ``affected_frac`` of clients."""

    def __init__(
        self,
        affected_frac: float = 0.4,
        flip_prob: float = 0.30,
        num_classes: int = 10,
    ) -> None:
        self.affected_frac = float(affected_frac)
        self.flip_prob = float(flip_prob)
        self.num_classes = int(num_classes)

    def __call__(
        self,
        batch: dict[str, Any],
        generator: torch.Generator | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if "label" not in batch:
            return batch
        partition_id = kwargs.get("partition_id")
        num_partitions = kwargs.get("num_partitions")
        if partition_id is not None and num_partitions is not None:
            cutoff = max(1, int(round(self.affected_frac * int(num_partitions))))
            if int(partition_id) >= cutoff:
                return batch

        labels = batch["label"]
        n = len(labels)
        if n == 0 or self.flip_prob <= 0.0:
            return batch

        probs = torch.rand((n,), generator=generator)
        offsets = torch.randint(1, self.num_classes, (n,), generator=generator)

        if isinstance(labels, torch.Tensor):
            mask = probs.to(labels.device) < self.flip_prob
            flipped = (labels + offsets.to(labels.device)) % self.num_classes
            batch["label"] = torch.where(mask, flipped, labels)
        else:
            new_labels = []
            for i, lbl in enumerate(labels):
                if float(probs[i].item()) < self.flip_prob:
                    new_labels.append((int(lbl) + int(offsets[i].item())) % self.num_classes)
                else:
                    new_labels.append(int(lbl))
            batch["label"] = new_labels
        return batch
