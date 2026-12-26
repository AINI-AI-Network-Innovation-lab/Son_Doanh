"""Drift-Resilient Dynamic FL Aggregator Selector Package.

Core modules:
  - `algo_catalog`: English catalog of the 12 candidate FL aggregation algorithms.
  - `client_signals` & `signals/`: 16 privacy-preserving pre-aggregation signals (64-D summary).
  - `retriever` & `retrievers/`: Modular `BaseRetriever` + `RETRIEVERS` registry
    (`euclidean`, `rag_cosine`, `rag_text`) and `RiskAwareDriftGate`.
  - `prompt_builder`: Zero-leakage English prompt construction and JSON output validator.
  - `claude_client` & `claude/`: Modular Anthropic Claude API client (`config`, `request`, `parser`).
  - `kb_builder`: Unified offline knowledge-base generator (11 partitioners x N random seeds).
"""

from llm_selector.algo_catalog import (
    ALGO_BY_ID,
    ALGO_BY_NAME,
    ALGO_CATALOG,
    ALL12_BY_ID,
    ALL12_BY_NAME,
    ALL12_CATALOG,
    DEFAULT_10_SEEDS,
    T456_CATALOG,
    AlgoEntry,
    build_55_combos,
    get_algo_index_map,
    instantiate_strategy,
)
from llm_selector.claude_client import (
    DEFAULT_CLAUDE_MODEL,
    ClaudeAlgoSelector,
    ClaudeAPIError,
    ClaudeConfig,
    SelectionResult,
    has_claude_api_key,
    resolve_claude_api_key,
)
from llm_selector.client_signals import (
    CLIENT_SIGNAL_SPECS,
    SIGNAL_NAMES,
    ClientSignalSpec,
    compute_pre_update_loss_signal,
    extract_client_signals_from_splits,
    extract_sample_client_signals,
    get_signal_catalog_dicts,
    summarize_client_signals,
)
from llm_selector.kb_builder import build_knowledge_base, load_kb_jsonl
from llm_selector.prompt_builder import (
    build_zero_leakage_prompt_bundle,
    parse_and_validate_llm_choice,
    resolve_default_dataset_path,
    select_reference_examples,
    select_reference_examples_with_meta,
)
from llm_selector.retriever import (
    RETRIEVERS,
    BaseRetriever,
    EuclideanRetriever,
    NumericalCosineRAGRetriever,
    RiskAwareDriftGate,
    TextEmbeddingRAGRetriever,
    build_retriever,
    get_or_fit_retriever,
    get_retriever_class,
    normalize_retriever_mode,
)

__all__ = [
    "ALGO_BY_ID",
    "ALGO_BY_NAME",
    "ALGO_CATALOG",
    "ALL12_BY_ID",
    "ALL12_BY_NAME",
    "ALL12_CATALOG",
    "AlgoEntry",
    "BaseRetriever",
    "CLIENT_SIGNAL_SPECS",
    "ClaudeAPIError",
    "ClaudeAlgoSelector",
    "ClaudeConfig",
    "ClientSignalSpec",
    "DEFAULT_10_SEEDS",
    "DEFAULT_CLAUDE_MODEL",
    "EuclideanRetriever",
    "NumericalCosineRAGRetriever",
    "RETRIEVERS",
    "RiskAwareDriftGate",
    "SIGNAL_NAMES",
    "SelectionResult",
    "T456_CATALOG",
    "TextEmbeddingRAGRetriever",
    "build_55_combos",
    "build_knowledge_base",
    "build_retriever",
    "build_zero_leakage_prompt_bundle",
    "compute_pre_update_loss_signal",
    "extract_client_signals_from_splits",
    "extract_sample_client_signals",
    "get_algo_index_map",
    "get_or_fit_retriever",
    "get_retriever_class",
    "get_signal_catalog_dicts",
    "has_claude_api_key",
    "instantiate_strategy",
    "load_kb_jsonl",
    "normalize_retriever_mode",
    "parse_and_validate_llm_choice",
    "resolve_claude_api_key",
    "resolve_default_dataset_path",
    "select_reference_examples",
    "select_reference_examples_with_meta",
    "summarize_client_signals",
]
