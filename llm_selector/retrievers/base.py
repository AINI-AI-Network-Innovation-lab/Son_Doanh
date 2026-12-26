"""Base retriever interface and shared embedding/distance utilities for Standard RAG and Euclidean baseline."""

from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod
from typing import Any, Callable

import numpy as np


def summary_to_vector(
    summary: dict[str, dict[str, float]],
    signal_names: list[str],
) -> np.ndarray:
    """Convert `{signal: {mean, std, min, max}}` into a `(4 * len(signal_names),)` float64 vector."""
    vals: list[float] = []
    for name in signal_names:
        st = summary.get(name)
        if st is None:
            vals.extend(
                [1.0, 0.0, 1.0, 1.0]
                if name == "pre_update_loss"
                else [0.0, 0.0, 0.0, 0.0]
            )
        else:
            vals.extend(
                [
                    float(st["mean"]),
                    float(st["std"]),
                    float(st["min"]),
                    float(st["max"]),
                ]
            )
    return np.asarray(vals, dtype=np.float64)


def summary_to_text(
    summary: dict[str, dict[str, float]],
    signal_names: list[str],
) -> str:
    """Serialize a signal summary dictionary into a compact structured text string for Text-Embedding RAG."""
    parts: list[str] = []
    for name in signal_names:
        st = summary.get(name, {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0})
        parts.append(
            f"{name}: mean={float(st['mean']):.3f}, std={float(st['std']):.3f}, "
            f"min={float(st['min']):.3f}, max={float(st['max']):.3f}"
        )
    return " | ".join(parts)


def fit_zscore(
    raw: np.ndarray,
    z_floor: float = 0.01,
    z_clip: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit clamped Z-score standardization strictly on reference vectors."""
    mu = raw.mean(axis=0, keepdims=True)
    sd = np.maximum(raw.std(axis=0, ddof=0, keepdims=True), float(z_floor))
    z = (raw - mu) / sd
    if z_clip > 0:
        z = np.clip(z, -float(z_clip), float(z_clip))
    return mu, sd, z


def transform_zscore(
    raw: np.ndarray,
    mu: np.ndarray,
    sd: np.ndarray,
    z_clip: float = 5.0,
) -> np.ndarray:
    """Apply previously fitted clamped Z-score standardization."""
    z = (raw - mu) / sd
    if z_clip > 0:
        z = np.clip(z, -float(z_clip), float(z_clip))
    return z


def l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization shared across Cosine RAG retrievers."""
    norms = np.linalg.norm(mat, axis=-1, keepdims=True) + 1e-12
    return mat / norms


def pairwise_distance(a: np.ndarray, b: np.ndarray, metric: str) -> np.ndarray:
    """Compute distance between query vector `a` (`[D]`) and matrix `b` (`[N, D]`)."""
    if metric == "cosine":
        a_norm = float(np.linalg.norm(a)) + 1e-12
        b_norms = np.linalg.norm(b, axis=1) + 1e-12
        cos_sim = (b @ a) / (b_norms * a_norm)
        return np.clip(1.0 - cos_sim, 0.0, 2.0)
    if metric == "euclidean":
        diff = b - a[None, :]
        return np.sqrt(np.sum(diff * diff, axis=1))
    raise ValueError(f"Unsupported metric='{metric}'. Expected 'euclidean' or 'cosine'.")


def extract_sample_summary(sample: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Extract the signal summary dict from a knowledge-base record."""
    if "data_signals_summary" in sample and isinstance(sample["data_signals_summary"], dict):
        return sample["data_signals_summary"]
    if "X_summary" in sample and isinstance(sample["X_summary"], dict):
        return sample["X_summary"]
    return {}


def make_default_text_encoder(
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    fallback_dim: int = 256,
) -> Callable[[list[str]], np.ndarray]:
    """Return a text encoder using `sentence_transformers` if installed, else deterministic hashed n-gram embeddings."""
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore

        st_model = SentenceTransformer(model_name)

        def _st_encode(texts: list[str]) -> np.ndarray:
            vecs = st_model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            return np.asarray(vecs, dtype=np.float64)

        return _st_encode
    except Exception:
        token_re = re.compile(r"[a-zA-Z0-9_.\-]+")

        def _hashed_encode(texts: list[str]) -> np.ndarray:
            out = np.zeros((len(texts), int(fallback_dim)), dtype=np.float64)
            for row_idx, txt in enumerate(texts):
                tokens = token_re.findall(txt.lower())
                for tok in tokens:
                    digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
                    h = int.from_bytes(digest, "little")
                    bucket = h % int(fallback_dim)
                    sign = 1.0 if ((h >> 63) & 1) == 0 else -1.0
                    out[row_idx, bucket] += sign
            return l2_normalize_rows(out)

        return _hashed_encode


class BaseRetriever(ABC):
    """Abstract base class for FL historical knowledge-base retrievers."""

    mode_name: str = "base"
    display_name: str = "BaseRetriever"
    metric: str = "cosine"
    ood_multiplier: float = 1.15

    def __init__(
        self,
        signal_names: list[str],
        ref_samples: list[dict[str, Any]],
        ref_vectors: np.ndarray,
        tau_p99: float,
    ) -> None:
        self.signal_names = [str(s) for s in signal_names]
        self.ref_samples = list(ref_samples)
        self.ref_vectors = np.asarray(ref_vectors, dtype=np.float64)
        self.tau_p99 = float(tau_p99)

    @classmethod
    @abstractmethod
    def fit(
        cls,
        reference_samples: list[dict[str, Any]],
        signal_names: list[str],
        **kwargs: Any,
    ) -> "BaseRetriever":
        """Fit the retriever strictly on `reference_samples` (zero data leakage)."""

    @abstractmethod
    def encode_summary(self, query_summary: dict[str, dict[str, float]]) -> np.ndarray:
        """Encode a single query signal summary dict into the retriever vector space."""

    @classmethod
    def _calibrate_intra_p99(
        cls,
        ref_vecs: np.ndarray,
        ref_samples: list[dict[str, Any]],
        *,
        metric: str,
    ) -> float:
        """Estimate the 99th-percentile intra-regime distance threshold `tau_p99`."""
        n = len(ref_samples)
        if n < 2:
            return 0.5 if metric == "cosine" else 5.0
        intra: list[float] = []
        for i in range(n):
            ci = ref_samples[i].get("combo_id", ref_samples[i].get("partition_name"))
            if ci is None:
                continue
            dists = pairwise_distance(ref_vecs[i], ref_vecs[i + 1 :], metric=metric)
            for offset, d in enumerate(dists):
                cj = ref_samples[i + 1 + offset].get(
                    "combo_id", ref_samples[i + 1 + offset].get("partition_name")
                )
                if cj == ci:
                    intra.append(float(d))
        if not intra:
            return 0.5 if metric == "cosine" else 5.0
        return float(np.percentile(intra, 99))

    def distance(self, vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        """Compute distance between two encoded vectors using this retriever's metric."""
        return float(pairwise_distance(vec_a, vec_b[None, :], metric=self.metric)[0])

    def retrieve_top_k(
        self,
        query_summary: dict[str, dict[str, float]],
        top_k: int = 10,
    ) -> tuple[list[dict[str, Any]], list[float], dict[str, Any]]:
        """Retrieve Top-K nearest historical scenarios and build `retrieval_meta`."""
        q_vec = self.encode_summary(query_summary)
        dists = pairwise_distance(q_vec, self.ref_vectors, metric=self.metric)
        k_eff = max(1, min(int(top_k), len(self.ref_samples)))
        order = np.argsort(dists, kind="mergesort")[:k_eff]
        top_samples = [self.ref_samples[int(i)] for i in order]
        top_dists = [round(float(dists[int(i)]), 4) for i in order]

        median_top10 = round(float(np.median(top_dists[: min(10, len(top_dists))])), 4)
        ood_status = (
            "out_of_distribution"
            if median_top10 > (self.ood_multiplier * self.tau_p99)
            else "in_distribution"
        )
        meta: dict[str, Any] = {
            "method": self.display_name,
            "mode": self.mode_name,
            "metric": self.metric,
            "embedding_dim": int(self.ref_vectors.shape[1]),
            "top_k": k_eff,
            "nearest_dist": top_dists[0],
            "median_top10_dist": median_top10,
            "intra_regime_p99_threshold": round(float(self.tau_p99), 4),
            "ood_status": ood_status,
        }
        return top_samples, top_dists, meta
