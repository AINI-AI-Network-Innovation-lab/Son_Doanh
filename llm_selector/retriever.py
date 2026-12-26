"""Retriever registry and factory for dynamic FL algorithm selection.

Registered retrieval modes in `RETRIEVERS`:
  - `"euclidean"`: Ordinary Euclidean baseline (Z-score + L2 distance).
  - `"rag_cosine"`: RAG 1 — Numerical Cosine RAG (Z-score + L2-norm + Cosine distance).
  - `"rag_text"`: RAG 2 — Text-Embedding RAG (structured text + text embedding + Cosine distance).
"""

from __future__ import annotations

from typing import Any

from llm_selector.retrievers.base import BaseRetriever, summary_to_text, summary_to_vector
from llm_selector.retrievers.drift_gate import RiskAwareDriftGate
from llm_selector.retrievers.euclidean import EuclideanRetriever
from llm_selector.retrievers.rag_cosine import NumericalCosineRAGRetriever
from llm_selector.retrievers.rag_text import TextEmbeddingRAGRetriever

RETRIEVERS: dict[str, type[BaseRetriever]] = {
    "euclidean": EuclideanRetriever,
    "rag_cosine": NumericalCosineRAGRetriever,
    "rag_text": TextEmbeddingRAGRetriever,
}

# Convenient aliases so callers using "knn" or "cosine" map cleanly into RETRIEVERS.
_MODE_ALIASES: dict[str, str] = {
    "knn": "euclidean",
    "l2": "euclidean",
    "ordinary_euclidean": "euclidean",
    "cosine": "rag_cosine",
    "numerical_cosine": "rag_cosine",
    "rag1": "rag_cosine",
    "text": "rag_text",
    "text_embedding": "rag_text",
    "rag2": "rag_text",
}

_RETRIEVER_CACHE: dict[tuple[Any, ...], BaseRetriever] = {}


def normalize_retriever_mode(mode: str) -> str:
    """Normalize a retrieval mode string to one of the canonical keys in `RETRIEVERS`."""
    key = str(mode).strip().lower()
    key = _MODE_ALIASES.get(key, key)
    if key not in RETRIEVERS:
        supported = ", ".join(sorted(RETRIEVERS.keys()))
        raise ValueError(f"Unsupported retrieval mode '{mode}'. Supported modes: {supported}")
    return key


def get_retriever_class(mode: str) -> type[BaseRetriever]:
    """Return the registered `BaseRetriever` subclass for `mode`."""
    return RETRIEVERS[normalize_retriever_mode(mode)]


def build_retriever(
    mode: str,
    reference_samples: list[dict[str, Any]],
    signal_names: list[str],
    **kwargs: Any,
) -> BaseRetriever:
    """Instantiate and fit a retriever from `RETRIEVERS[mode]` strictly on `reference_samples`."""
    cls = get_retriever_class(mode)
    return cls.fit(reference_samples=reference_samples, signal_names=signal_names, **kwargs)


def get_or_fit_retriever(
    mode: str,
    reference_samples: list[dict[str, Any]],
    signal_names: list[str],
    **kwargs: Any,
) -> BaseRetriever:
    """Cached wrapper around `build_retriever` keyed by mode, sample keys, and signal names."""
    canonical_mode = normalize_retriever_mode(mode)
    # Skip cache if a custom callable encoder is supplied
    if kwargs.get("text_encoder_fn") is not None:
        return build_retriever(canonical_mode, reference_samples, signal_names, **kwargs)

    sample_keys = tuple(
        str(s.get("sample_key", f"{s.get('partition_name')}_{s.get('seed')}_{i}"))
        for i, s in enumerate(reference_samples)
    )
    cache_key = (
        canonical_mode,
        tuple(str(x) for x in signal_names),
        sample_keys,
        round(float(kwargs.get("z_floor", 0.01)), 6),
        round(float(kwargs.get("z_clip", 5.0)), 6),
        str(kwargs.get("embedding_model", "")),
    )
    cached = _RETRIEVER_CACHE.get(cache_key)
    if cached is not None:
        return cached
    retriever = build_retriever(canonical_mode, reference_samples, signal_names, **kwargs)
    _RETRIEVER_CACHE[cache_key] = retriever
    return retriever


__all__ = [
    "BaseRetriever",
    "EuclideanRetriever",
    "NumericalCosineRAGRetriever",
    "RETRIEVERS",
    "RiskAwareDriftGate",
    "TextEmbeddingRAGRetriever",
    "build_retriever",
    "get_or_fit_retriever",
    "get_retriever_class",
    "normalize_retriever_mode",
    "summary_to_text",
    "summary_to_vector",
]
