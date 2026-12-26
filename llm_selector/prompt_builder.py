"""English prompt builder, retriever wiring, and JSON output validator for dynamic FL aggregator selection."""

from __future__ import annotations

import json
import pathlib
from typing import Any

import numpy as np

from llm_selector.algo_catalog import ALL12_CATALOG, REPO_ROOT, AlgoEntry, get_algo_index_map
from llm_selector.retriever import (
    RETRIEVERS,
    get_or_fit_retriever,
    normalize_retriever_mode,
)
from llm_selector.signals.specs import CLIENT_SIGNAL_SPECS, SIGNAL_NAMES

# Neutral academic English guide for the 16 pre-aggregation signals (zero partition/transform leakage)
SIGNAL_NEUTRAL_GUIDE: dict[str, str] = {
    spec.name: f"[{spec.code}, range {spec.value_range}] {spec.diagnostic_role}"
    for spec in CLIENT_SIGNAL_SPECS
}

FORBIDDEN_LEAKAGE_TOKENS: tuple[str, ...] = (
    "iid_partition",
    "dirichlet_partition",
    "pathological_partition",
    "quantity_skew",
    "noise_skew",
    "feature_skew",
    "label_noise",
    "rotation_transform",
    "brightness_transform",
    "gaussian_noise",
)


def _round_nested(obj: Any, digits: int = 4) -> Any:
    if isinstance(obj, float):
        return round(obj, digits)
    if isinstance(obj, list):
        return [_round_nested(x, digits=digits) for x in obj]
    if isinstance(obj, dict):
        return {k: _round_nested(v, digits=digits) for k, v in obj.items()}
    return obj


def _compute_summary_from_matrix(
    X: list[list[float]],
    signal_names: list[str],
    digits: int = 4,
) -> dict[str, dict[str, float]]:
    mat = np.asarray(X, dtype=np.float64)
    out: dict[str, dict[str, float]] = {}
    for idx, name in enumerate(signal_names):
        row = mat[idx] if idx < mat.shape[0] else np.zeros((1,), dtype=np.float64)
        out[name] = {
            "mean": round(float(np.mean(row)), digits),
            "std": round(float(np.std(row)), digits),
            "min": round(float(np.min(row)), digits),
            "max": round(float(np.max(row)), digits),
        }
    return out


def _sample_signals(sample: dict[str, Any]) -> list[list[float]]:
    if "data_signals" in sample:
        return sample["data_signals"]
    return sample.get("X_signals", [])


def _sample_summary(sample: dict[str, Any]) -> dict[str, dict[str, float]] | None:
    if "data_signals_summary" in sample and isinstance(sample["data_signals_summary"], dict):
        return sample["data_signals_summary"]
    if "X_summary" in sample and isinstance(sample["X_summary"], dict):
        return sample["X_summary"]
    return None


def _sample_accuracy_mean(sample: dict[str, Any]) -> list[float]:
    if "global_test_acc" in sample and isinstance(sample["global_test_acc"], list):
        return [float(x) for x in sample["global_test_acc"]]
    if "client_mean_acc" in sample and isinstance(sample["client_mean_acc"], list):
        return [float(x) for x in sample["client_mean_acc"]]
    if "accuracy_mean" in sample and isinstance(sample["accuracy_mean"], list):
        return [float(x) for x in sample["accuracy_mean"]]
    return [float(x) for x in sample.get("Y_mean", [])]


def _compact_summary_rows(
    sample: dict[str, Any],
    signal_names: list[str],
    digits: int = 4,
) -> list[list[float]]:
    sm = _sample_summary(sample)
    if sm is None:
        sm = _compute_summary_from_matrix(_sample_signals(sample), signal_names, digits=digits)
    rows: list[list[float]] = []
    for name in signal_names:
        st = sm.get(name, {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0})
        rows.append(
            [
                round(float(st["mean"]), digits),
                round(float(st["std"]), digits),
                round(float(st["min"]), digits),
                round(float(st["max"]), digits),
            ]
        )
    return rows


def resolve_default_dataset_path(repo_root: pathlib.Path | None = None) -> pathlib.Path:
    """Locate the default knowledge-base JSONL file under `results/`."""
    root = repo_root if repo_root is not None else REPO_ROOT
    candidates = [
        root / "results" / "kb_cifar10_220.jsonl",
        root / "results" / "final_llm_dataset_550.jsonl",
        root / "results" / "all12_signals_550.jsonl",
    ]
    for p in candidates:
        if p.is_file():
            return p
    return candidates[0]


def _filter_reference_pool(
    samples: list[dict[str, Any]],
    *,
    exclude_sample_key: str | None = None,
    exclude_combo_id: int | None = None,
    exclude_partition_transform: tuple[str, str] | None = None,
    exclude_partition_name: str | None = None,
    exclude_transform_name: str | None = None,
) -> list[dict[str, Any]]:
    filtered: list[dict[str, Any]] = []
    for s in samples:
        if exclude_sample_key is not None and str(s.get("sample_key")) == str(exclude_sample_key):
            continue
        if exclude_combo_id is not None and s.get("combo_id") is not None:
            if int(s["combo_id"]) == int(exclude_combo_id):
                continue
        if exclude_partition_transform is not None:
            p_ex, t_ex = exclude_partition_transform
            if str(s.get("partition_name")) == str(p_ex) and str(s.get("transform_name")) == str(t_ex):
                continue
        if exclude_partition_name is not None and str(s.get("partition_name")) == str(exclude_partition_name):
            continue
        if exclude_transform_name is not None and str(s.get("transform_name")) == str(exclude_transform_name):
            continue
        filtered.append(s)
    return filtered


def select_reference_examples_with_meta(
    samples: list[dict[str, Any]],
    *,
    query_X: list[list[float]] | None = None,
    signal_names: list[str] | None = None,
    query_X_summary: dict[str, dict[str, float]] | None = None,
    retrieval_mode: str = "rag_cosine",
    top_k: int = 10,
    exclude_sample_key: str | None = None,
    exclude_combo_id: int | None = None,
    exclude_partition_transform: tuple[str, str] | None = None,
    exclude_partition_name: str | None = None,
    exclude_transform_name: str | None = None,
    retriever_kwargs: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[float], dict[str, Any]]:
    """Retrieve Top-K historical reference examples via `RETRIEVERS[retrieval_mode]` with `retrieval_meta`.

    Supported `retrieval_mode` values:
      - `"euclidean"` (Ordinary Euclidean baseline; alias `"knn"`)
      - `"rag_cosine"` (RAG 1 — Numerical Cosine RAG; default)
      - `"rag_text"` (RAG 2 — Text-Embedding RAG)
      - `"all"` / `"stratified"` (unranked full or round-robin subset)
    """
    filtered = _filter_reference_pool(
        samples,
        exclude_sample_key=exclude_sample_key,
        exclude_combo_id=exclude_combo_id,
        exclude_partition_transform=exclude_partition_transform,
        exclude_partition_name=exclude_partition_name,
        exclude_transform_name=exclude_transform_name,
    )
    if not filtered:
        return [], [], {"method": retrieval_mode, "top_k": 0, "ood_status": "unknown"}

    sig_list = (
        [str(x) for x in signal_names]
        if signal_names is not None
        else [str(x) for x in filtered[0].get("signal_names", SIGNAL_NAMES)]
    )
    mode_raw = str(retrieval_mode).strip().lower()

    if mode_raw in ("all", "stratified"):
        chosen = filtered[: max(1, min(int(top_k), len(filtered)))] if mode_raw == "stratified" else filtered
        return chosen, [0.0] * len(chosen), {
            "method": mode_raw,
            "mode": mode_raw,
            "metric": "none",
            "top_k": len(chosen),
            "ood_status": "not_measured",
        }

    if query_X_summary is not None:
        q_sum = query_X_summary
    elif query_X is not None:
        q_sum = _compute_summary_from_matrix(query_X, sig_list, digits=6)
    else:
        raise ValueError(f"retrieval_mode='{retrieval_mode}' requires query_X_summary or query_X")

    canonical_mode = normalize_retriever_mode(mode_raw)
    retriever = get_or_fit_retriever(
        mode=canonical_mode,
        reference_samples=filtered,
        signal_names=sig_list,
        **(retriever_kwargs or {}),
    )
    return retriever.retrieve_top_k(q_sum, top_k=top_k)


def select_reference_examples(
    samples: list[dict[str, Any]],
    *,
    query_X: list[list[float]] | None = None,
    signal_names: list[str] | None = None,
    query_X_summary: dict[str, dict[str, float]] | None = None,
    retrieval_mode: str = "rag_cosine",
    top_k: int = 10,
    exclude_sample_key: str | None = None,
    exclude_combo_id: int | None = None,
    exclude_partition_transform: tuple[str, str] | None = None,
    exclude_partition_name: str | None = None,
    exclude_transform_name: str | None = None,
    retriever_kwargs: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Retrieve Top-K historical reference examples using `RETRIEVERS[retrieval_mode]`."""
    chosen, _, _ = select_reference_examples_with_meta(
        samples,
        query_X=query_X,
        signal_names=signal_names,
        query_X_summary=query_X_summary,
        retrieval_mode=retrieval_mode,
        top_k=top_k,
        exclude_sample_key=exclude_sample_key,
        exclude_combo_id=exclude_combo_id,
        exclude_partition_transform=exclude_partition_transform,
        exclude_partition_name=exclude_partition_name,
        exclude_transform_name=exclude_transform_name,
        retriever_kwargs=retriever_kwargs,
    )
    return chosen


def assert_zero_prompt_leakage(system_prompt: str, context_json_str: str) -> None:
    """Raise `AssertionError` if any partitioner or transform name leaks into the prompt."""
    combined = (system_prompt + "\n" + context_json_str).lower()
    leaked = [tok for tok in FORBIDDEN_LEAKAGE_TOKENS if tok.lower() in combined]
    if leaked:
        raise AssertionError(
            f"Zero-leakage violation: found forbidden regime tokens {leaked} in prompt!"
        )


def build_zero_leakage_system_prompt(
    signal_names: list[str] | None = None,
    entries: list[AlgoEntry] | None = None,
    include_predicted_scores: bool = False,
) -> str:
    """Build a static, zero-leakage English System Prompt suitable for Anthropic Prompt Caching."""
    algos = list(entries) if entries is not None else list(ALL12_CATALOG)
    m_algos = len(algos)
    sig_list = [str(s) for s in signal_names] if signal_names is not None else list(SIGNAL_NAMES)
    d_sig = len(sig_list)

    sig_lines = [
        f"  {idx:2d}. `{s_name}` (row {idx - 1}): "
        f"{SIGNAL_NEUTRAL_GUIDE.get(s_name, 'Pre-aggregation local client diagnostic signal.')}"
        for idx, s_name in enumerate(sig_list, start=1)
    ]
    signals_block = "\n".join(sig_lines)

    algo_lines = [
        f"- Index {e.algo_id}: {e.name} [{e.paper_ref}] ({e.group})\n"
        f"  + Aggregation mechanism: {e.mechanism_desc}"
        for e in algos
    ]
    algo_block = "\n".join(algo_lines)

    input_contract = {
        "query": {
            "num_clients": "Positive integer K: number of participating clients in the current FL round.",
            "algo_index_map": f"Mapping from string indices '1'..'{m_algos}' to canonical algorithm names.",
            "signal_names": f"Ordered list of {d_sig} signal names matching rows 0..{d_sig - 1}.",
            "data_signals_summary": "Cross-client {mean, std, min, max} statistics for each signal.",
            "data_signals": f"Real-valued matrix [{d_sig} x K] extracted prior to aggregation.",
        },
        "retrieval_meta": {
            "method": "Retrieval method used to query the historical knowledge base.",
            "metric": "Distance metric ('cosine' or 'euclidean').",
            "nearest_dist": "Distance from the current query to the rank-1 nearest historical scenario.",
            "median_top10_dist": "Median distance across the top-10 nearest historical scenarios.",
            "intra_regime_p99_threshold": "99th-percentile intra-regime distance threshold tau_p99.",
            "ood_status": "'in_distribution' if close to the knowledge base, or 'out_of_distribution' if novel.",
        },
        "nearest_reference_examples": (
            f"Top-K nearest historical scenarios ordered by ascending distance. Each entry contains: "
            f"rank, dist, X_stat ([{d_sig} x 4] of [mean, std, min, max]), "
            f"accuracy_mean (converged accuracy across the {m_algos} algorithms), "
            "best_algo_id, and top3_algo_ids."
        ),
    }

    output_contract: dict[str, str] = {
        "selected_algo_id": f"Single integer in [1, {m_algos}] identifying the selected aggregator.",
        "selected_algo_name": "Exact canonical algorithm name matching selected_algo_id in algo_index_map.",
    }
    if include_predicted_scores:
        output_contract["predicted_scores"] = (
            f"List of {m_algos} floats estimating expected accuracy [A_1, ..., A_{m_algos}]."
        )
        example_out = (
            '{"selected_algo_id": 5, "selected_algo_name": "FedA2W", '
            '"predicted_scores": [0.61, 0.62, 0.59, 0.60, 0.65, 0.63, 0.42, 0.64, 0.45, 0.58, 0.54, 0.63]}'
        )
    else:
        example_out = '{"selected_algo_id": 5, "selected_algo_name": "FedA2W"}'

    return (
        "# 1. ROLE AND OBJECTIVE\n"
        "- Role: You are the global model aggregation algorithm selector for a dynamic Federated Learning system.\n"
        f"- Objective: Given the {d_sig} pre-aggregation client diagnostic signals (`query`), the mathematical "
        f"mechanisms of the {m_algos} candidate algorithms, and the Top-K nearest historical scenarios "
        "(`nearest_reference_examples`), select EXACTLY ONE algorithm in `1.."
        f"{m_algos}` that maximizes convergence accuracy while protecting against worst-case accuracy collapse.\n\n"
        f"# 2. DEFINITIONS OF THE {d_sig} PRE-AGGREGATION CLIENT SIGNALS\n"
        f"{signals_block}\n\n"
        f"# 3. MATHEMATICAL MECHANISMS OF THE {m_algos} CANDIDATE ALGORITHMS\n"
        f"{algo_block}\n\n"
        "# 4. GENERALIZATION AND REASONING RULES\n"
        "1. Do not assume the query belongs to any fixed named partitioner; read the numerical axes directly "
        "from `query.data_signals_summary` and `query.data_signals` (sample-size skew, label skewness, peer "
        "alignment, photometric/domain shift, label-feature disagreement, and pre-update model loss shock).\n"
        "2. Inspect `retrieval_meta.ood_status` and the distances `dist` in `nearest_reference_examples`:\n"
        "   - When `ood_status == 'in_distribution'`: assign high weight to the empirical `accuracy_mean` "
        "profile of the closest neighbors, favoring algorithms with both high mean and strong stability.\n"
        "   - When `ood_status == 'out_of_distribution'`: do not rely solely on rank-1; synthesize the broader "
        "neighbor trend with first-principles reasoning from Section 3.\n"
        "3. Return ONLY a single valid JSON object (or invoke the `select_fl_algorithm` tool) with no extra prose.\n\n"
        "# 5. INPUT AND OUTPUT SCHEMA\n"
        "## 5.1. User Context JSON Schema:\n"
        f"{json.dumps(input_contract, ensure_ascii=False, indent=2)}\n\n"
        "## 5.2. Mandatory Output JSON Schema:\n"
        f"{json.dumps(output_contract, ensure_ascii=False, indent=2)}\n"
        f"Valid output example: {example_out}\n"
    )


def build_zero_leakage_context_payload(
    *,
    query_X: list[list[float]],
    signal_names: list[str],
    nearest_examples: list[dict[str, Any]],
    nearest_dists: list[float],
    retrieval_meta: dict[str, Any],
    query_X_summary: dict[str, dict[str, float]] | None = None,
    entries: list[AlgoEntry] | None = None,
    round_digits: int = 4,
    signal_repr: str = "summary",
) -> dict[str, Any]:
    """Build strictly leak-free User Context JSON containing the query and Top-K RAG neighbors."""
    algos = list(entries) if entries is not None else list(ALL12_CATALOG)
    sig_list = [str(s) for s in signal_names]
    if not sig_list:
        raise ValueError("signal_names must be non-empty")
    if len(query_X) != len(sig_list):
        raise ValueError(f"query_X row count ({len(query_X)}) != signal_names ({len(sig_list)})")
    k_clients = len(query_X[0]) if query_X else 0
    if k_clients <= 0:
        raise ValueError("query_X must have at least 1 client column")

    rounded_x = _round_nested(query_X, digits=round_digits)
    summary_obj = (
        query_X_summary
        if query_X_summary is not None
        else _compute_summary_from_matrix(query_X, sig_list, digits=round_digits)
    )

    ref_records: list[dict[str, Any]] = []
    for rank_idx, (s, d_val) in enumerate(zip(nearest_examples, nearest_dists), start=1):
        a_vec = [round(float(a), round_digits) for a in _sample_accuracy_mean(s)]
        ranked = s.get("top3_algo_ids") or s.get("global_test_ranking")
        if not ranked:
            order = sorted(range(len(a_vec)), key=lambda i: (-a_vec[i], i))
            ranked = [i + 1 for i in order[:3]]
        best_id = int(s.get("best_algo_id", ranked[0]))
        rec: dict[str, Any] = {
            "rank": rank_idx,
            "dist": round(float(d_val), 4),
        }
        if signal_repr in ("summary", "both"):
            rec["X_stat"] = _compact_summary_rows(s, sig_list, digits=round_digits)
        if signal_repr in ("matrix", "both"):
            rec["X"] = _round_nested(_sample_signals(s), digits=round_digits)
        rec["accuracy_mean"] = a_vec
        if "client_mean_acc" in s:
            rec["client_mean_acc"] = [round(float(a), round_digits) for a in s["client_mean_acc"]]
        if "global_test_acc" in s:
            rec["global_test_acc"] = [round(float(a), round_digits) for a in s["global_test_acc"]]
        rec["best_algo_id"] = best_id
        rec["top3_algo_ids"] = [int(x) for x in ranked[:3]]
        ref_records.append(rec)

    return {
        "query": {
            "num_clients": int(k_clients),
            "algo_index_map": get_algo_index_map(algos),
            "signal_names": sig_list,
            "data_signals_summary": summary_obj,
            "data_signals": rounded_x,
        },
        "retrieval_meta": retrieval_meta,
        "nearest_reference_examples": ref_records,
    }


def build_zero_leakage_prompt_bundle(
    *,
    nearest_examples: list[dict[str, Any]],
    nearest_dists: list[float],
    retrieval_meta: dict[str, Any],
    query_X: list[list[float]],
    signal_names: list[str],
    query_X_summary: dict[str, dict[str, float]] | None = None,
    entries: list[AlgoEntry] | None = None,
    round_digits: int = 4,
    signal_repr: str = "summary",
    include_predicted_scores: bool = False,
    verify_zero_leakage: bool = True,
) -> dict[str, Any]:
    """Return strictly zero-leakage `{'system_prompt', 'context', 'context_json_str', 'messages'}`."""
    algos = list(entries) if entries is not None else list(ALL12_CATALOG)
    sys_prompt = build_zero_leakage_system_prompt(
        signal_names=signal_names,
        entries=algos,
        include_predicted_scores=include_predicted_scores,
    )
    ctx_obj = build_zero_leakage_context_payload(
        query_X=query_X,
        signal_names=signal_names,
        nearest_examples=nearest_examples,
        nearest_dists=nearest_dists,
        retrieval_meta=retrieval_meta,
        query_X_summary=query_X_summary,
        entries=algos,
        round_digits=round_digits,
        signal_repr=signal_repr,
    )
    ctx_json_str = json.dumps(ctx_obj, ensure_ascii=False, separators=(",", ":"))
    if verify_zero_leakage:
        assert_zero_prompt_leakage(sys_prompt, ctx_json_str)
    return {
        "system_prompt": sys_prompt,
        "context": ctx_obj,
        "context_json_str": ctx_json_str,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": ctx_json_str},
        ],
    }


def build_client_signals_prompt_bundle(
    *,
    examples_samples: list[dict[str, Any]],
    query_X: list[list[float]],
    signal_names: list[str],
    query_X_summary: dict[str, dict[str, float]] | None = None,
    entries: list[AlgoEntry] | None = None,
    round_digits: int = 4,
    signal_repr: str = "summary",
    include_predicted_scores: bool = False,
    nearest_dists: list[float] | None = None,
    retrieval_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Unified prompt bundle entry point delegating to `build_zero_leakage_prompt_bundle`."""
    dists = nearest_dists if nearest_dists is not None else [0.0] * len(examples_samples)
    meta = retrieval_meta if retrieval_meta is not None else {
        "method": "Standard RAG",
        "top_k": len(examples_samples),
        "ood_status": "in_distribution",
    }
    return build_zero_leakage_prompt_bundle(
        nearest_examples=examples_samples,
        nearest_dists=dists,
        retrieval_meta=meta,
        query_X=query_X,
        signal_names=signal_names,
        query_X_summary=query_X_summary,
        entries=entries,
        round_digits=round_digits,
        signal_repr=signal_repr,
        include_predicted_scores=include_predicted_scores,
        verify_zero_leakage=False,
    )


def parse_and_validate_llm_choice(
    raw_text: str,
    *,
    entries: list[AlgoEntry] | None = None,
    require_predicted_scores: bool = False,
) -> dict[str, Any]:
    """Parse and validate LLM JSON output against the candidate algorithm catalog."""
    algos = list(entries) if entries is not None else list(ALL12_CATALOG)
    id_to_name = {e.algo_id: e.name for e in algos}
    name_to_id = {e.name.lower(): e.algo_id for e in algos}

    txt = str(raw_text).strip()
    if "{" in txt and "}" in txt:
        txt = txt[txt.find("{") : txt.rfind("}") + 1]
    obj = json.loads(txt)
    if not isinstance(obj, dict):
        raise ValueError("LLM output must be a JSON object")

    algo_id = obj.get("selected_algo_id")
    algo_name = str(obj.get("selected_algo_name", "")).strip()

    if algo_id is not None:
        algo_id_int = int(algo_id)
        if algo_id_int not in id_to_name:
            raise ValueError(f"selected_algo_id={algo_id_int} is out of valid range {sorted(id_to_name)}")
        canonical_name = id_to_name[algo_id_int]
    elif algo_name.lower() in name_to_id:
        algo_id_int = name_to_id[algo_name.lower()]
        canonical_name = id_to_name[algo_id_int]
    else:
        raise ValueError(f"Cannot resolve valid algorithm from {obj}")

    out: dict[str, Any] = {
        "selected_algo_id": algo_id_int,
        "selected_algo_name": canonical_name,
    }
    if "predicted_scores" in obj:
        scores = [float(x) for x in obj["predicted_scores"]]
        if len(scores) != len(algos):
            raise ValueError(f"predicted_scores length {len(scores)} != {len(algos)}")
        out["predicted_scores"] = scores
    elif require_predicted_scores:
        raise ValueError("Missing required field 'predicted_scores'")

    return out


# Backward-compatible aliases
build_system_prompt = build_zero_leakage_system_prompt
build_client_signals_system_prompt = build_zero_leakage_system_prompt
build_context_payload = build_zero_leakage_context_payload
build_client_signals_context_payload = build_zero_leakage_context_payload
build_prompt_bundle = build_client_signals_prompt_bundle

__all__ = [
    "FORBIDDEN_LEAKAGE_TOKENS",
    "RETRIEVERS",
    "SIGNAL_NEUTRAL_GUIDE",
    "assert_zero_prompt_leakage",
    "build_client_signals_context_payload",
    "build_client_signals_prompt_bundle",
    "build_client_signals_system_prompt",
    "build_context_payload",
    "build_prompt_bundle",
    "build_system_prompt",
    "build_zero_leakage_context_payload",
    "build_zero_leakage_prompt_bundle",
    "build_zero_leakage_system_prompt",
    "parse_and_validate_llm_choice",
    "resolve_default_dataset_path",
    "select_reference_examples",
    "select_reference_examples_with_meta",
]
