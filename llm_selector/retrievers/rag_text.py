"""RAG 2 — Text-Embedding RAG Retriever: structured text serialization + dense text embedding + Cosine distance."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from llm_selector.retrievers.base import (
    BaseRetriever,
    extract_sample_summary,
    l2_normalize_rows,
    make_default_text_encoder,
    summary_to_text,
)


class TextEmbeddingRAGRetriever(BaseRetriever):
    """Standard RAG (Variant 2): serializes 16 signals to structured text, embeds, and ranks via Cosine distance."""

    mode_name: str = "rag_text"
    display_name: str = "Standard RAG — Text-Embedding Cosine"
    metric: str = "cosine"

    def __init__(
        self,
        signal_names: list[str],
        ref_samples: list[dict[str, Any]],
        ref_vectors: np.ndarray,
        tau_p99: float,
        *,
        text_encoder_fn: Callable[[list[str]], np.ndarray],
    ) -> None:
        super().__init__(signal_names, ref_samples, ref_vectors, tau_p99)
        self.text_encoder_fn = text_encoder_fn

    @classmethod
    def fit(
        cls,
        reference_samples: list[dict[str, Any]],
        signal_names: list[str],
        **kwargs: Any,
    ) -> "TextEmbeddingRAGRetriever":
        if not reference_samples:
            raise ValueError("reference_samples must be non-empty")

        text_encoder_fn = kwargs.get("text_encoder_fn")
        if text_encoder_fn is None:
            model_name = str(kwargs.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2"))
            text_encoder_fn = make_default_text_encoder(model_name=model_name)

        sig_list = [str(s) for s in signal_names]
        texts = [
            summary_to_text(extract_sample_summary(s), sig_list)
            for s in reference_samples
        ]
        raw_vecs = np.asarray(text_encoder_fn(texts), dtype=np.float64)
        ref_vecs = l2_normalize_rows(raw_vecs)
        tau_p99 = cls._calibrate_intra_p99(ref_vecs, reference_samples, metric=cls.metric)
        return cls(
            signal_names=sig_list,
            ref_samples=reference_samples,
            ref_vectors=ref_vecs,
            tau_p99=tau_p99,
            text_encoder_fn=text_encoder_fn,
        )

    def encode_summary(self, query_summary: dict[str, dict[str, float]]) -> np.ndarray:
        txt = summary_to_text(query_summary, self.signal_names)
        vec = np.asarray(self.text_encoder_fn([txt]), dtype=np.float64)
        return l2_normalize_rows(vec)[0]
