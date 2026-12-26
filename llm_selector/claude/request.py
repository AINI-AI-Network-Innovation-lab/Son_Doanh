"""Claude API request construction, model fallback discovery, and resilient HTTP/SSE dispatch."""

from __future__ import annotations

import json
import random
import time
from typing import Any

import httpx

from llm_selector.claude.config import (
    ANTHROPIC_API_VERSION,
    DEFAULT_CLAUDE_MODEL,
    PREFERRED_CLAUDE_FALLBACKS,
    TOOL_NAME_SELECT_ALGO,
    ClaudeAPIError,
)
from llm_selector.claude.parser import (
    extract_json_from_claude_response,
    extract_usage_dict,
    parse_claude_sse_stream,
)


def build_claude_selection_tool(
    num_algos: int = 12,
    include_predicted_scores: bool = False,
) -> dict[str, Any]:
    """Return Anthropic `tools` schema enforcing `selected_algo_id` and `selected_algo_name`."""
    props: dict[str, Any] = {
        "selected_algo_id": {
            "type": "integer",
            "minimum": 1,
            "maximum": int(num_algos),
            "description": f"1-based index of the chosen FL aggregation algorithm in [1, {int(num_algos)}].",
        },
        "selected_algo_name": {
            "type": "string",
            "description": "Exact canonical algorithm name matching selected_algo_id in algo_index_map.",
        },
    }
    required = ["selected_algo_id", "selected_algo_name"]
    if include_predicted_scores:
        props["predicted_scores"] = {
            "type": "array",
            "items": {"type": "number"},
            "description": f"Estimated accuracy for each candidate algorithm 1..{int(num_algos)}.",
        }
        required.append("predicted_scores")

    return {
        "name": TOOL_NAME_SELECT_ALGO,
        "description": (
            "Record the single optimal FL server aggregation algorithm selected from "
            "the pre-aggregation client diagnostic signals and RAG reference examples."
        ),
        "input_schema": {
            "type": "object",
            "properties": props,
            "required": required,
        },
    }


def build_claude_messages_payload(
    system_prompt: str,
    context_json_str: str,
    *,
    model: str = DEFAULT_CLAUDE_MODEL,
    temperature: float = 0.0,
    num_algos: int = 12,
    include_predicted_scores: bool = False,
    thinking_budget: int | None = None,
    max_tokens: int = 1024,
    enable_prompt_caching: bool = True,
) -> dict[str, Any]:
    """Construct `POST /v1/messages` payload with ephemeral System Prompt caching and Tool Use."""
    sys_block: dict[str, Any] = {"type": "text", "text": system_prompt}
    if enable_prompt_caching:
        sys_block["cache_control"] = {"type": "ephemeral"}

    tool_def = build_claude_selection_tool(
        num_algos=num_algos,
        include_predicted_scores=include_predicted_scores,
    )
    payload: dict[str, Any] = {
        "model": str(model).strip(),
        "system": [sys_block],
        "messages": [{"role": "user", "content": context_json_str}],
        "tools": [tool_def],
    }

    if thinking_budget is not None and int(thinking_budget) >= 1024:
        tb = int(thinking_budget)
        payload["max_tokens"] = max(int(max_tokens) + tb, tb + 512)
        payload["thinking"] = {"type": "enabled", "budget_tokens": tb}
        payload["temperature"] = 1.0
        payload["tool_choice"] = {"type": "auto"}
    else:
        payload["max_tokens"] = max(256, int(max_tokens))
        payload["temperature"] = float(temperature)
        payload["tool_choice"] = {"type": "tool", "name": TOOL_NAME_SELECT_ALGO}

    return payload


def discover_active_claude_model(
    base_url: str,
    headers: dict[str, str],
    *,
    timeout_cfg: httpx.Timeout,
    transport: httpx.BaseTransport | None = None,
    exclude: set[str] | None = None,
) -> str | None:
    """Query `GET /v1/models` and pick the highest-priority available fallback model."""
    excluded = {m.lower() for m in (exclude or set())}
    try:
        with httpx.Client(timeout=timeout_cfg, transport=transport) as client:
            resp = client.get(f"{base_url}/models", headers=headers)
            if resp.status_code in (401, 403) and "x-api-key" in headers:
                bearer_headers = {**headers, "authorization": f"Bearer {headers['x-api-key']}"}
                resp = client.get(f"{base_url}/models", headers=bearer_headers)
            if resp.status_code == 200:
                items = resp.json().get("data") or []
                model_ids = [
                    str(m.get("id", ""))
                    for m in items
                    if isinstance(m, dict)
                    and m.get("id")
                    and str(m.get("id", "")).lower() not in excluded
                ]
                by_lower = {mid.lower(): mid for mid in model_ids}
                for exact_pref in PREFERRED_CLAUDE_FALLBACKS:
                    if exact_pref.lower() in by_lower:
                        return by_lower[exact_pref.lower()]
                for sub in ("sonnet-5.5", "opus-5.5", "sonnet-5", "sonnet", "opus", "claude"):
                    matches = [mid for mid in model_ids if sub in mid.lower()]
                    if matches:
                        return matches[0]
                if model_ids:
                    return model_ids[0]
    except Exception:
        pass

    for fallback_m in PREFERRED_CLAUDE_FALLBACKS:
        if fallback_m.lower() not in excluded:
            return fallback_m
    return None


def dispatch_claude_request(
    *,
    base_url: str,
    api_key: str,
    key_source: str,
    model: str,
    system_prompt: str,
    context_json_str: str,
    temperature: float,
    num_algos: int,
    include_predicted_scores: bool,
    thinking_budget: int | None,
    enable_prompt_caching: bool,
    stream: bool,
    max_retries: int,
    retry_base_delay_sec: float,
    timeout_sec: float,
    transport: httpx.BaseTransport | None = None,
    pace_fn: Any = None,
) -> tuple[str, dict[str, int], str, float]:
    """Execute Claude `/v1/messages` request with retries, model fallback, and SSE/JSON handling.

    Returns `(raw_json_text, usage_dict, active_model, latency_sec)`.
    """
    url = f"{base_url}/messages"
    headers = {
        "content-type": "application/json",
        "x-api-key": api_key,
        "anthropic-version": ANTHROPIC_API_VERSION,
    }
    timeout_cfg = httpx.Timeout(
        connect=min(25.0, timeout_sec),
        read=timeout_sec,
        write=min(30.0, timeout_sec),
        pool=min(25.0, timeout_sec),
    )

    active_model = model
    if active_model.lower() == "auto":
        discovered = discover_active_claude_model(
            base_url, headers, timeout_cfg=timeout_cfg, transport=transport
        )
        if discovered:
            active_model = discovered

    tried_models: set[str] = {active_model}
    last_err: Exception | None = None

    for attempt in range(max_retries + 1):
        payload = build_claude_messages_payload(
            system_prompt=system_prompt,
            context_json_str=context_json_str,
            model=active_model,
            temperature=temperature,
            num_algos=num_algos,
            include_predicted_scores=include_predicted_scores,
            thinking_budget=thinking_budget,
            enable_prompt_caching=enable_prompt_caching,
        )
        if stream:
            payload["stream"] = True

        if pace_fn is not None:
            pace_fn()

        t0 = time.perf_counter()
        attempt_headers = {**headers, "connection": "close"} if attempt > 0 else dict(headers)

        try:
            with httpx.Client(timeout=timeout_cfg, transport=transport) as client:
                if stream:
                    req_headers = {**attempt_headers, "accept": "text/event-stream"}
                    with client.stream("POST", url, headers=req_headers, json=payload) as resp:
                        status_code = resp.status_code
                        resp_headers = dict(resp.headers)
                        ctype = resp_headers.get("content-type", "").lower()
                        if status_code >= 400:
                            err_body = resp.read().decode("utf-8", errors="ignore")
                            raw_text, usage = "", {}
                        elif "text/event-stream" in ctype:
                            raw_text, usage = parse_claude_sse_stream(resp.iter_lines())
                            err_body = ""
                        else:
                            resp_json = json.loads(resp.read().decode("utf-8"))
                            raw_text = extract_json_from_claude_response(resp_json)
                            usage = extract_usage_dict(resp_json)
                            err_body = ""
                else:
                    resp = client.post(url, headers=attempt_headers, json=payload)
                    status_code = resp.status_code
                    resp_headers = dict(resp.headers)
                    if status_code >= 400:
                        err_body = resp.text
                        raw_text, usage = "", {}
                    else:
                        resp_json = resp.json()
                        raw_text = extract_json_from_claude_response(resp_json)
                        usage = extract_usage_dict(resp_json)
                        err_body = ""
        except (httpx.TimeoutException, httpx.TransportError, ClaudeAPIError) as exc:
            if isinstance(exc, ClaudeAPIError) and "SSE stream" not in str(exc):
                raise
            last_err = exc
            if attempt >= max_retries:
                raise ClaudeAPIError(
                    f"Claude network request failed after {attempt + 1} attempts: {exc}"
                ) from exc
            delay = min(35.0, retry_base_delay_sec * (2**attempt)) + random.uniform(0.2, 1.0)
            time.sleep(delay)
            continue

        latency = round(time.perf_counter() - t0, 4)

        if status_code in (403, 404):
            discovered = discover_active_claude_model(
                base_url, headers, timeout_cfg=timeout_cfg, transport=transport, exclude=tried_models
            )
            if discovered and discovered not in tried_models:
                active_model = discovered
                tried_models.add(discovered)
                continue

        if status_code in (408, 429, 500, 502, 503, 504, 520, 522, 524, 529):
            last_err = ClaudeAPIError(f"Claude HTTP {status_code}: {err_body[:300]}", status_code=status_code)
            if attempt >= max_retries:
                raise last_err
            retry_after = resp_headers.get("retry-after") or resp_headers.get("Retry-After")
            if retry_after and retry_after.replace(".", "", 1).isdigit():
                delay = max(float(retry_after), retry_base_delay_sec)
            else:
                delay = min(40.0, retry_base_delay_sec * (2**attempt)) + random.uniform(0.2, 1.0)
            time.sleep(delay)
            continue

        if status_code >= 400:
            raise ClaudeAPIError(
                f"Claude HTTP {status_code} (key_source={key_source}, model={active_model}): {err_body[:500]}",
                status_code=status_code,
            )

        return raw_text, usage, active_model, latency

    raise ClaudeAPIError(f"Claude request exhausted retries: {last_err}")
