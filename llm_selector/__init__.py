"""FL Signal-Space Experimental Suite (12-Algorithm Convergence, Privacy-Safe t=0 Signals & Dataset Merger)."""

from llm_selector.algo_catalog import (
    ALGO_BY_ID,
    ALGO_BY_NAME,
    ALGO_CATALOG,
    ALL12_BY_ID,
    ALL12_CATALOG,
    DEFAULT_10_SEEDS,
    T456_CATALOG,
    AlgoEntry,
    build_55_combos,
    get_algo_index_map,
    instantiate_strategy,
)
from llm_selector.client_signals import (
    CLIENT_SIGNAL_SPECS,
    SIGNAL_NAMES,
    ClientSignalSpec,
    extract_client_signals_from_splits,
    extract_sample_client_signals,
    get_signal_catalog_dicts,
    summarize_client_signals,
)
from llm_selector.merger import load_jsonl_samples, merge_session_files
from llm_selector.prep_runner import generate_prep_sample, run_prep_grid
from llm_selector.signal_extractor import (
    build_combo_client_data,
    run_round1_and_extract_signals,
)
from llm_selector.t456_runner import generate_t456_or_all12_sample, run_t456_grid

__all__ = [
    "ALGO_BY_ID",
    "ALGO_BY_NAME",
    "ALGO_CATALOG",
    "ALL12_BY_ID",
    "ALL12_CATALOG",
    "AlgoEntry",
    "CLIENT_SIGNAL_SPECS",
    "ClientSignalSpec",
    "DEFAULT_10_SEEDS",
    "SIGNAL_NAMES",
    "T456_CATALOG",
    "build_55_combos",
    "build_combo_client_data",
    "extract_client_signals_from_splits",
    "extract_sample_client_signals",
    "generate_prep_sample",
    "generate_t456_or_all12_sample",
    "get_algo_index_map",
    "get_signal_catalog_dicts",
    "instantiate_strategy",
    "load_jsonl_samples",
    "merge_session_files",
    "run_prep_grid",
    "run_round1_and_extract_signals",
    "run_t456_grid",
    "summarize_client_signals",
]
