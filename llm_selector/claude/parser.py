"""Claude API response parsers (JSON & SSE stream) and structured `SelectionResult` object."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from llm_selector.algo_catalog import AlgoEntry
from llm_selector.claude.config import TOOL_NAME_SELECT_ALGO, ClaudeAPIError
from llm_selector.prompt_builder import parse_and_validate_llm_choice


@dataclass
class SelectionResult:
    """Structured selection object returned to the FL server after parsing Claude's output."""

    selected_algo_id: int
    selected_algo_name: str
    model: str
    cached: bool = False
    latency_sec: float = 0.0
    usage: dict[str, int] = field(default_factory=dict)
    raw_text: str = ""
    predicted_scores: list[float] | None = None
    num_reference_examples: int = 0
    retrieval_mode: str = "rag_cosine"
    retrieval_meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to a plain dictionary for backward compatibility with dict-based callers."""
        out: dict[str, Any] = {
            "selected_algo_id": self.selected_algo_id,
            "selected_algo_name": self.selected_algo_name,
            "model": self.model,
            "cached": self.cached,
            "latency_sec": self.latency_sec,
            "usage": dict(self.usage),
            "raw_text": self.raw_text,
            "num_reference_examples": self.num_reference_examples,
            "retrieval_mode": self.retrieval_mode,
            "retrieval_meta": dict(self.retrieval_meta),
        }
        if self.predicted_scores is not None:
            out["predicted_scores"] = list(self.predicted_scores)
        return out


def extract_usage_dict(resp_json: dict[str, Any]) -> dict[str, int]:
    """Normalize Anthropic `usage` token counters into a consistent dictionary."""
    usage_raw = resp_json.get("usage") or {}
    in_tok = int(usage_raw.get("input_tokens", 0))
    out_tok = int(usage_raw.get("output_tokens", 0))
    cc = int(usage_raw.get("cache_creation_input_tokens", 0))
    cr = int(usage_raw.get("cache_read_input_tokens", 0))
    return {
        "prompt_tokens": in_tok + cc + cr,
        "input_tokens_uncached": in_tok,
        "cache_creation_input_tokens": cc,
        "cache_read_input_tokens": cr,
        "output_tokens": out_tok,
        "total_tokens": in_tok + cc + cr + out_tok,
    }


def extract_json_from_claude_response(resp_json: dict[str, Any]) -> str:
    """Extract JSON choice string from Anthropic `tool_use` block (or `text` block fallback)."""
    content = resp_json.get("content")
    if not isinstance(content, list) or not content:
        raise ClaudeAPIError(
            f"Claude response contained no content blocks: {json.dumps(resp_json, ensure_ascii=False)[:400]}"
        )

    for block in content:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "tool_use" and block.get("name") == TOOL_NAME_SELECT_ALGO:
            tool_input = block.get("input")
            if isinstance(tool_input, dict):
                return json.dumps(tool_input, ensure_ascii=False)

    text_blocks = [
        str(b.get("text", "")).strip()
        for b in content
        if isinstance(b, dict) and b.get("type") == "text" and str(b.get("text", "")).strip()
    ]
    for txt in reversed(text_blocks):
        if "{" in txt and "}" in txt:
            start, end = txt.find("{"), txt.rfind("}")
            if end > start:
                return txt[start : end + 1]
    if text_blocks:
        return text_blocks[-1]

    raise ClaudeAPIError(
        f"Claude response contained neither '{TOOL_NAME_SELECT_ALGO}' tool_use nor JSON text."
    )


def parse_claude_sse_stream(lines_iter: Any) -> tuple[str, dict[str, int]]:
    """Parse Anthropic `/v1/messages` SSE stream into `(choice_json_str, usage_dict)`."""
    in_tok = out_tok = cache_create = cache_read = 0
    tool_blocks: list[dict[str, Any]] = []
    text_blocks: list[str] = []

    active_type: str | None = None
    active_tool_name: str | None = None
    active_tool_init: dict[str, Any] | None = None
    active_json_parts: list[str] = []
    active_text_parts: list[str] = []

    def _flush() -> None:
        nonlocal active_type, active_tool_name, active_tool_init, active_json_parts, active_text_parts
        if active_type == "tool_use":
            joined = "".join(active_json_parts).strip()
            parsed_in: dict[str, Any] | None = None
            if joined:
                try:
                    obj = json.loads(joined)
                    if isinstance(obj, dict):
                        parsed_in = obj
                except json.JSONDecodeError:
                    parsed_in = None
            if parsed_in is None and isinstance(active_tool_init, dict) and active_tool_init:
                parsed_in = active_tool_init
            if parsed_in is not None:
                tool_blocks.append({"name": active_tool_name, "input": parsed_in})
        elif active_type == "text":
            txt = "".join(active_text_parts).strip()
            if txt:
                text_blocks.append(txt)
        active_type = None
        active_tool_name = None
        active_tool_init = None
        active_json_parts = []
        active_text_parts = []

    for raw_line in lines_iter:
        line = (
            raw_line.decode("utf-8", errors="ignore").strip()
            if isinstance(raw_line, bytes)
            else str(raw_line).strip()
        )
        if not line or not line.startswith("data:"):
            continue
        data_str = line[len("data:") :].strip()
        if not data_str or data_str == "[DONE]":
            continue
        try:
            evt = json.loads(data_str)
        except json.JSONDecodeError:
            continue
        if not isinstance(evt, dict):
            continue

        etype = evt.get("type")
        if etype == "error":
            err_obj = evt.get("error") or evt
            raise ClaudeAPIError(f"Claude SSE stream error: {json.dumps(err_obj, ensure_ascii=False)[:400]}")
        if etype == "message_start":
            u = (evt.get("message") or {}).get("usage") or {}
            in_tok = int(u.get("input_tokens", in_tok))
            out_tok = int(u.get("output_tokens", out_tok))
            cache_create = int(u.get("cache_creation_input_tokens", cache_create))
            cache_read = int(u.get("cache_read_input_tokens", cache_read))
        elif etype == "content_block_start":
            _flush()
            cb = evt.get("content_block") or {}
            cb_type = cb.get("type")
            if cb_type == "tool_use":
                active_type = "tool_use"
                active_tool_name = str(cb.get("name", ""))
                init_in = cb.get("input")
                active_tool_init = init_in if isinstance(init_in, dict) and init_in else None
            elif cb_type == "text":
                active_type = "text"
                init_txt = cb.get("text")
                if isinstance(init_txt, str) and init_txt:
                    active_text_parts.append(init_txt)
        elif etype == "content_block_delta":
            delta = evt.get("delta") or {}
            dtype = delta.get("type")
            if dtype == "input_json_delta" and active_type == "tool_use":
                pj = delta.get("partial_json")
                if isinstance(pj, str):
                    active_json_parts.append(pj)
            elif dtype == "text_delta" and active_type == "text":
                td = delta.get("text")
                if isinstance(td, str):
                    active_text_parts.append(td)
        elif etype == "content_block_stop":
            _flush()
        elif etype == "message_delta":
            d_usage = evt.get("usage") or {}
            if "output_tokens" in d_usage:
                out_tok = int(d_usage["output_tokens"])

    _flush()
    usage = {
        "prompt_tokens": in_tok + cache_create + cache_read,
        "input_tokens_uncached": in_tok,
        "cache_creation_input_tokens": cache_create,
        "cache_read_input_tokens": cache_read,
        "output_tokens": out_tok,
        "total_tokens": in_tok + cache_create + cache_read + out_tok,
    }

    for tb in tool_blocks:
        if tb["name"] == TOOL_NAME_SELECT_ALGO:
            return json.dumps(tb["input"], ensure_ascii=False), usage
    if tool_blocks:
        return json.dumps(tool_blocks[-1]["input"], ensure_ascii=False), usage

    for txt in reversed(text_blocks):
        if "{" in txt and "}" in txt:
            s_idx, e_idx = txt.find("{"), txt.rfind("}")
            if e_idx > s_idx:
                return txt[s_idx : e_idx + 1], usage
    if text_blocks:
        return text_blocks[-1], usage

    raise ClaudeAPIError("Claude SSE stream finished without emitting tool_use or JSON text")


def build_selection_result(
    raw_text: str,
    *,
    entries: list[AlgoEntry],
    model: str,
    cached: bool,
    latency_sec: float,
    usage: dict[str, int],
    require_predicted_scores: bool = False,
) -> SelectionResult:
    """Validate raw JSON text and return a typed `SelectionResult` object."""
    validated = parse_and_validate_llm_choice(
        raw_text,
        entries=entries,
        require_predicted_scores=require_predicted_scores,
    )
    return SelectionResult(
        selected_algo_id=int(validated["selected_algo_id"]),
        selected_algo_name=str(validated["selected_algo_name"]),
        predicted_scores=validated.get("predicted_scores"),
        model=model,
        cached=cached,
        latency_sec=latency_sec,
        usage=usage,
        raw_text=raw_text,
    )
