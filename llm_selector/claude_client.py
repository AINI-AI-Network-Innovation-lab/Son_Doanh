"""Facade for the modular Anthropic Claude FL Aggregator Selector (`llm_selector/claude/`)."""

from __future__ import annotations

import json
import pathlib
import time
from typing import Any

import httpx

from llm_selector.algo_catalog import ALL12_CATALOG, AlgoEntry
from llm_selector.claude import (
    ANTHROPIC_API_BASE_URL,
    ANTHROPIC_API_VERSION,
    DEFAULT_CLAUDE_CACHE_PATH,
    DEFAULT_CLAUDE_MODEL,
    PREFERRED_CLAUDE_FALLBACKS,
    TOOL_NAME_SELECT_ALGO,
    ClaudeAPIError,
    ClaudeConfig,
    ClaudeResponseCache,
    SelectionResult,
    build_claude_messages_payload,
    build_claude_selection_tool,
    build_selection_result,
    compute_request_cache_key,
    dispatch_claude_request,
    extract_json_from_claude_response,
    has_claude_api_key,
    normalize_anthropic_base_url,
    parse_claude_sse_stream,
    resolve_claude_api_key,
)
from llm_selector.prompt_builder import (
    build_zero_leakage_prompt_bundle,
    select_reference_examples_with_meta,
)


class ClaudeAlgoSelector:
    """High-level Claude API selector orchestrating config, RAG retrieval, request dispatch, and parsing."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_CLAUDE_MODEL,
        api_key: str | None = None,
        entries: list[AlgoEntry] | None = None,
        temperature: float = 0.0,
        thinking_budget: int | None = None,
        include_predicted_scores: bool = False,
        enable_prompt_caching: bool = True,
        stream: bool = True,
        use_cache: bool = True,
        cache_path: str | pathlib.Path | None = DEFAULT_CLAUDE_CACHE_PATH,
        max_retries: int = 5,
        retry_base_delay_sec: float = 2.5,
        min_interval_sec: float = 0.0,
        timeout_sec: float = 90.0,
        base_url: str | None = None,
        http_transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = str(model or DEFAULT_CLAUDE_MODEL).strip()
        self._explicit_api_key = api_key
        self.entries = list(entries) if entries is not None else list(ALL12_CATALOG)
        self.temperature = float(temperature)
        self.thinking_budget = thinking_budget
        self.include_predicted_scores = bool(include_predicted_scores)
        self.enable_prompt_caching = bool(enable_prompt_caching)
        self.stream = bool(stream)
        self.use_cache = bool(use_cache)
        self.cache = ClaudeResponseCache(cache_path if use_cache else None)
        self.max_retries = max(0, int(max_retries))
        self.retry_base_delay_sec = max(0.05, float(retry_base_delay_sec))
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        self.timeout_sec = max(10.0, float(timeout_sec))
        self.base_url = normalize_anthropic_base_url(base_url)
        self._transport = http_transport
        self._last_network_call_ts: float = 0.0

    def _pace(self) -> None:
        if self.min_interval_sec > 0.0 and self._last_network_call_ts > 0.0:
            wait_for = self.min_interval_sec - (time.perf_counter() - self._last_network_call_ts)
            if wait_for > 0.0:
                time.sleep(wait_for)
        self._last_network_call_ts = time.perf_counter()

    def select_from_prompt_bundle(
        self,
        bundle: dict[str, Any],
        *,
        metadata: dict[str, Any] | None = None,
        return_object: bool = False,
    ) -> dict[str, Any] | SelectionResult:
        """Invoke Claude (or disk cache) on a pre-built prompt bundle and return validated selection."""
        sys_prompt = str(bundle["system_prompt"])
        ctx_str = str(bundle["context_json_str"])

        cache_key = compute_request_cache_key(
            model=f"claude:{self.model}",
            system_prompt=sys_prompt,
            context_json_str=ctx_str,
            temperature=self.temperature,
            include_predicted_scores=self.include_predicted_scores,
            thinking_budget=self.thinking_budget,
        )

        if self.use_cache:
            cached = self.cache.get(cache_key)
            if cached is not None and "choice" in cached:
                res_obj = build_selection_result(
                    json.dumps(cached["choice"], ensure_ascii=False),
                    entries=self.entries,
                    model=str(cached.get("model", self.model)),
                    cached=True,
                    latency_sec=0.0,
                    usage=cached.get("usage", {}),
                    require_predicted_scores=self.include_predicted_scores,
                )
                return res_obj if return_object else res_obj.to_dict()

        resolved_key, key_source = resolve_claude_api_key(self._explicit_api_key)
        raw_text, usage, active_model, latency = dispatch_claude_request(
            base_url=self.base_url,
            api_key=resolved_key,
            key_source=key_source,
            model=self.model,
            system_prompt=sys_prompt,
            context_json_str=ctx_str,
            temperature=self.temperature,
            num_algos=len(self.entries),
            include_predicted_scores=self.include_predicted_scores,
            thinking_budget=self.thinking_budget,
            enable_prompt_caching=self.enable_prompt_caching,
            stream=self.stream,
            max_retries=self.max_retries,
            retry_base_delay_sec=self.retry_base_delay_sec,
            timeout_sec=self.timeout_sec,
            transport=self._transport,
            pace_fn=self._pace,
        )
        self.model = active_model

        res_obj = build_selection_result(
            raw_text,
            entries=self.entries,
            model=active_model,
            cached=False,
            latency_sec=latency,
            usage=usage,
            require_predicted_scores=self.include_predicted_scores,
        )

        if self.use_cache:
            eff_key = compute_request_cache_key(
                model=f"claude:{active_model}",
                system_prompt=sys_prompt,
                context_json_str=ctx_str,
                temperature=self.temperature,
                include_predicted_scores=self.include_predicted_scores,
                thinking_budget=self.thinking_budget,
            )
            cache_record: dict[str, Any] = {
                "model": active_model,
                "choice": {
                    "selected_algo_id": res_obj.selected_algo_id,
                    "selected_algo_name": res_obj.selected_algo_name,
                    **(
                        {"predicted_scores": res_obj.predicted_scores}
                        if res_obj.predicted_scores is not None
                        else {}
                    ),
                },
                "raw_text": raw_text,
                "usage": usage,
                "created_at": round(time.time(), 3),
            }
            if metadata:
                cache_record["metadata"] = metadata
            self.cache.put(eff_key, cache_record)

        return res_obj if return_object else res_obj.to_dict()

    def select_algorithm(
        self,
        *,
        reference_examples: list[dict[str, Any]],
        query_X: list[list[float]],
        signal_names: list[str],
        query_X_summary: dict[str, dict[str, float]] | None = None,
        retrieval_mode: str = "rag_cosine",
        top_k_examples: int = 10,
        signal_repr: str = "summary",
        exclude_sample_key: str | None = None,
        exclude_combo_id: int | None = None,
        exclude_partition_transform: tuple[str, str] | None = None,
        exclude_partition_name: str | None = None,
        exclude_transform_name: str | None = None,
        zero_leakage_prompt: bool = True,
        retriever_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        return_object: bool = False,
    ) -> dict[str, Any] | SelectionResult:
        """Retrieve Top-K examples via `RETRIEVERS[retrieval_mode]`, build prompt, and invoke Claude."""
        selected_refs, selected_dists, retrieval_meta = select_reference_examples_with_meta(
            reference_examples,
            query_X=query_X,
            signal_names=signal_names,
            query_X_summary=query_X_summary,
            retrieval_mode=retrieval_mode,
            top_k=top_k_examples,
            exclude_sample_key=exclude_sample_key,
            exclude_combo_id=exclude_combo_id,
            exclude_partition_transform=exclude_partition_transform,
            exclude_partition_name=exclude_partition_name,
            exclude_transform_name=exclude_transform_name,
            retriever_kwargs=retriever_kwargs,
        )
        bundle = build_zero_leakage_prompt_bundle(
            nearest_examples=selected_refs,
            nearest_dists=selected_dists,
            retrieval_meta=retrieval_meta,
            query_X=query_X,
            signal_names=signal_names,
            query_X_summary=query_X_summary,
            entries=self.entries,
            signal_repr=signal_repr,
            include_predicted_scores=self.include_predicted_scores,
            verify_zero_leakage=bool(zero_leakage_prompt),
        )
        res_obj = self.select_from_prompt_bundle(
            bundle, metadata=metadata, return_object=True
        )
        assert isinstance(res_obj, SelectionResult)
        res_obj.num_reference_examples = len(selected_refs)
        res_obj.retrieval_mode = retrieval_mode
        res_obj.retrieval_meta = retrieval_meta
        return res_obj if return_object else res_obj.to_dict()


__all__ = [
    "ANTHROPIC_API_BASE_URL",
    "ANTHROPIC_API_VERSION",
    "DEFAULT_CLAUDE_CACHE_PATH",
    "DEFAULT_CLAUDE_MODEL",
    "PREFERRED_CLAUDE_FALLBACKS",
    "TOOL_NAME_SELECT_ALGO",
    "ClaudeAPIError",
    "ClaudeAlgoSelector",
    "ClaudeConfig",
    "ClaudeResponseCache",
    "SelectionResult",
    "build_claude_messages_payload",
    "build_claude_selection_tool",
    "compute_request_cache_key",
    "extract_json_from_claude_response",
    "has_claude_api_key",
    "normalize_anthropic_base_url",
    "parse_claude_sse_stream",
    "resolve_claude_api_key",
]
