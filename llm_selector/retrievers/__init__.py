"""Modular retriever implementations for FL knowledge-base lookup."""

from llm_selector.retrievers.base import (
    BaseRetriever,
    fit_zscore,
    l2_normalize_rows,
    make_default_text_encoder,
    pairwise_distance,
    summary_to_text,
    summary_to_vector,
    transform_zscore,
)
from llm_selector.retrievers.drift_gate import RiskAwareDriftGate
from llm_selector.retrievers.euclidean import EuclideanRetriever
from llm_selector.retrievers.rag_cosine import NumericalCosineRAGRetriever
from llm_selector.retrievers.rag_text import TextEmbeddingRAGRetriever

__all__ = [
    "BaseRetriever",
    "EuclideanRetriever",
    "NumericalCosineRAGRetriever",
    "RiskAwareDriftGate",
    "TextEmbeddingRAGRetriever",
    "fit_zscore",
    "l2_normalize_rows",
    "make_default_text_encoder",
    "pairwise_distance",
    "summary_to_text",
    "summary_to_vector",
    "transform_zscore",
]
