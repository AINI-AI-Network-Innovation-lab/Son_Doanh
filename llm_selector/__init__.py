"""LLM-guided FL Aggregation Selector package (Preparation Phase & Prompt Phase)."""

from llm_selector.algo_catalog import (
    ALGO_BY_ID,
    ALGO_BY_NAME,
    ALGO_CATALOG,
    DEFAULT_10_SEEDS,
    AlgoEntry,
    build_55_combos,
    get_algo_index_map,
    instantiate_strategy,
)
from llm_selector.merger import load_jsonl_samples, merge_session_files
from llm_selector.prep_runner import generate_prep_sample, run_prep_grid
from llm_selector.prompt_builder import (
    build_context_payload,
    build_prompt_bundle,
    build_system_prompt,
    format_example_ya,
    parse_and_validate_llm_choice,
)
from llm_selector.signal_extractor import (
    build_combo_client_data,
    run_round1_and_extract_signals,
)

__all__ = [
    "ALGO_BY_ID",
    "ALGO_BY_NAME",
    "ALGO_CATALOG",
    "AlgoEntry",
    "DEFAULT_10_SEEDS",
    "build_55_combos",
    "build_combo_client_data",
    "build_context_payload",
    "build_prompt_bundle",
    "build_system_prompt",
    "format_example_ya",
    "generate_prep_sample",
    "get_algo_index_map",
    "instantiate_strategy",
    "load_jsonl_samples",
    "merge_session_files",
    "parse_and_validate_llm_choice",
    "run_prep_grid",
    "run_round1_and_extract_signals",
]
