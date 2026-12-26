"""Ordinary Euclidean Baseline Retriever: clamped Z-score on 64-D numerical signals + L2 distance."""

from __future__ import annotations

from typing import Any

import numpy as np

from llm_selector.retrievers.base import (
    BaseRetriever,
    extract_sample_summary,
    fit_zscore,
    summary_to_vector,
    transform_zscore,
)


class EuclideanRetriever(BaseRetriever):
    """Ordinary Euclidean distance baseline on standardized 64-D signal vectors."""

    mode_name: str = "euclidean"
    display_name: str = "Ordinary Euclidean (Z-Score + L2)"
    metric: str = "euclidean"

    def __init__(
        self,
        signal_names: list[str],
        ref_samples: list[dict[str, Any]],
        ref_vectors: np.ndarray,
        tau_p99: float,
        *,
        mu: np.ndarray,
        sd: np.ndarray,
        z_floor: float = 0.01,
        z_clip: float = 5.0,
    ) -> None:
        super().__init__(signal_names, ref_samples, ref_vectors, tau_p99)
        self.mu = mu
        self.sd = sd
        self.z_floor = float(z_floor)
        self.z_clip = float(z_clip)

    @classmethod
    def fit(
        cls,
        reference_samples: list[dict[str, Any]],
        signal_names: list[str],
        **kwargs: Any,
    ) -> "EuclideanRetriever":
        if not reference_samples:
            raise ValueError("reference_samples must be non-empty")

        z_floor = float(kwargs.get("z_floor", 0.01))
        z_clip = float(kwargs.get("z_clip", 5.0))
        sig_list = [str(s) for s in signal_names]

        raw = np.vstack(
            [summary_to_vector(extract_sample_summary(s), sig_list) for s in reference_samples]
        ).astype(np.float64)
        mu, sd, ref_vecs = fit_zscore(raw, z_floor=z_floor, z_clip=z_clip)
        tau_p99 = cls._calibrate_intra_p99(ref_vecs, reference_samples, metric=cls.metric)
        return cls(
            signal_names=sig_list,
            ref_samples=reference_samples,
            ref_vectors=ref_vecs,
            tau_p99=tau_p99,
            mu=mu,
            sd=sd,
            z_floor=z_floor,
            z_clip=z_clip,
        )

    def encode_summary(self, query_summary: dict[str, dict[str, float]]) -> np.ndarray:
        vec = summary_to_vector(query_summary, self.signal_names)[None, :]
        return transform_zscore(vec, self.mu, self.sd, z_clip=self.z_clip)[0]
