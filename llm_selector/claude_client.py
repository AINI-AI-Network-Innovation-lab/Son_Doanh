"""Anthropic Claude API client for Privacy-Safe Client-Signal -> 12-Algorithm (`T1..T6`) FL Selection.

Features:
  - Safe credential resolution (`resolve_claude_api_key`, `has_claude_api_key`) across:
      1. Explicit Python argument (for unit tests)
      2. `ANTHROPIC_API_KEY` / `CLAUDE_API_KEY` environment variables
      3. Google Colab Secrets (`google.colab.userdata.get('ANTHROPIC_API_KEY')` / `'CLAUDE_API_KEY'`)
      4. Local `.env` files (`<repo>/.env`, `./.env`, `~/.env`)
    Never logs or prints secret values.
  - Native Anthropic Messages REST API (`POST https://api.anthropic.com/v1/messages`,
    `anthropic-version: 2023-06-01`) via pre-installed `httpx` (zero extra SDK dependencies).
  - Grammar-constrained Structured Output via `tools` + `tool_choice={"type": "tool", "name": "select_fl_algorithm"}`
    (with automatic text-JSON fallback when extended thinking is enabled).
  - Automatic **Anthropic Prompt Caching** (`cache_control: {"type": "ephemeral"}` on the System Prompt)
    cutting input token cost by up to 90% and latency by up to 85% across multi-query evaluations.
  - Automatic `/v1/models` active-Sonnet fallback if a model alias returns HTTP 404, exponential backoff
    on HTTP `429` / `529` (`overloaded_error`) / `5xx`, and SHA-256 disk caching for zero-cost resume on Colab.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import random
import time
from typing import Any

import httpx

from llm_selector.algo_catalog import ALL12_CATALOG, REPO_ROOT, AlgoEntry
from llm_selector.prompt_builder import (
    build_client_signals_prompt_bundle,
    build_zero_leakage_prompt_bundle,
    parse_and_validate_llm_choice,
    select_reference_examples,
    select_reference_examples_with_meta,
)

DEFAULT_CLAUDE_MODEL = "claude-sonnet-5.5"
PREFERRED_CLAUDE_FALLBACKS = ("claude-sonnet-5.5", "claude-opus-5.5", "claude-sonnet-5")
ANTHROPIC_API_BASE_URL = "https://api.anthropic.com/v1"
ANTHROPIC_API_VERSION = "2023-06-01"
DEFAULT_CLAUDE_CACHE_PATH = REPO_ROOT / "results" / "claude_api_cache.jsonl"
TOOL_NAME_SELECT_ALGO = "select_fl_algorithm"


def _read_base_url_from_dotenv() -> str | None:
    for p in (REPO_ROOT / ".env", pathlib.Path.cwd() / ".env"):
        if not p.is_file():
            continue
        try:
            lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        for raw_line in lines:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            k, v = line.split("=", 1)
            k = k.strip()
            if k in ("ANTHROPIC_BASE_URL", "CLAUDE_BASE_URL", "API_BASE_URL"):
                val = v.strip().strip('"').strip("'")
                if val:
                    return val
    return None


def normalize_anthropic_base_url(base_url: str | None = None) -> str:
    """Resolve and normalize Anthropic-compatible base URL (supports env & `.env`)."""
    raw = str(
        base_url
        or os.environ.get("ANTHROPIC_BASE_URL")
        or os.environ.get("CLAUDE_BASE_URL")
        or os.environ.get("API_BASE_URL")
        or _read_base_url_from_dotenv()
        or ANTHROPIC_API_BASE_URL
    ).strip().rstrip("/")
    if not raw.endswith("/v1"):
        raw = f"{raw}/v1"
    return raw


class ClaudeAPIError(RuntimeError):
    """Raised when the Anthropic Claude API returns an unrecoverable HTTP or schema error."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def compute_request_cache_key(
    *,
    model: str,
    system_prompt: str,
    context_json_str: str,
    temperature: float,
    include_predicted_scores: bool,
    thinking_budget: int | None = None,
) -> str:
    """Compute deterministic SHA-256 key over model, generation config, system prompt, and query context."""
    canonical = json.dumps(
        {
            "model": str(model).strip(),
            "temperature": round(float(temperature), 4),
            "include_predicted_scores": bool(include_predicted_scores),
            "thinking_budget": thinking_budget,
            "system_prompt": system_prompt,
            "context_json_str": context_json_str,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ClaudeResponseCache:
    """Append-only JSONL disk cache mapping `cache_key` -> validated Claude choice & usage metadata."""

    def __init__(self, cache_path: str | pathlib.Path | None = DEFAULT_CLAUDE_CACHE_PATH) -> None:
        self.path = pathlib.Path(cache_path) if cache_path is not None else None
        self._records: dict[str, dict[str, Any]] = {}
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if self.path is None or not self.path.is_file():
            return
        for line in self.path.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            ck = obj.get("cache_key")
            if isinstance(ck, str) and ck:
                self._records[ck] = obj

    def get(self, cache_key: str) -> dict[str, Any] | None:
        self._ensure_loaded()
        return self._records.get(cache_key)

    def put(self, cache_key: str, entry: dict[str, Any]) -> None:
        self._ensure_loaded()
        record = {"cache_key": cache_key, **entry}
        self._records[cache_key] = record
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")


_PLACEHOLDER_KEYS = {"my_api_key", "your_api_key", "your_api_key_here", "replace_me"}
_API_KEY_ENV_NAMES = ("API_KEY", "ANTHROPIC_API_KEY", "CLAUDE_API_KEY")


def _is_valid_key_value(val: str | None) -> bool:
    if not isinstance(val, str):
        return False
    s = val.strip()
    return bool(s) and s.lower() not in _PLACEHOLDER_KEYS


def _read_claude_key_from_dotenv(dotenv_path: pathlib.Path) -> tuple[str | None, str | None]:
    """Parse `API_KEY`, `ANTHROPIC_API_KEY`, or `CLAUDE_API_KEY` from `.env` without echoing contents."""
    if not dotenv_path.is_file():
        return None, None
    try:
        lines = dotenv_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return None, None

    found: dict[str, str] = {}
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        if k not in _API_KEY_ENV_NAMES:
            continue
        val = v.strip()
        if len(val) >= 2 and ((val[0] == val[-1] == '"') or (val[0] == val[-1] == "'")):
            val = val[1:-1].strip()
        if _is_valid_key_value(val):
            found[k] = val

    for key_name in _API_KEY_ENV_NAMES:
        if key_name in found:
            return found[key_name], f"dotenv:{dotenv_path.name}:{key_name}"
    return None, None


def _read_claude_key_from_colab_userdata() -> tuple[str | None, str | None]:
    """Read `API_KEY`, `ANTHROPIC_API_KEY`, or `CLAUDE_API_KEY` from Google Colab Secrets."""
    try:
        from google.colab import userdata  # type: ignore[import-not-found]
    except Exception:
        return None, None

    for key_name in _API_KEY_ENV_NAMES:
        try:
            val = userdata.get(key_name)
        except Exception:
            val = None
        if _is_valid_key_value(val):
            return str(val).strip(), f"colab_userdata:{key_name}"
    return None, None


def resolve_claude_api_key(api_key: str | None = None) -> tuple[str, str]:
    """Resolve `(secret_key, source_label)` safely without printing or logging the key."""
    if _is_valid_key_value(api_key):
        return str(api_key).strip(), "explicit_arg"

    for env_name in _API_KEY_ENV_NAMES:
        val = os.environ.get(env_name, "").strip()
        if _is_valid_key_value(val):
            return val, f"env:{env_name}"

    colab_val, colab_src = _read_claude_key_from_colab_userdata()
    if colab_val and colab_src:
        return colab_val, colab_src

    dotenv_candidates: list[pathlib.Path] = []
    for p in (REPO_ROOT / ".env", pathlib.Path.cwd() / ".env", pathlib.Path.home() / ".env"):
        resolved = p.resolve()
        if resolved not in dotenv_candidates:
            dotenv_candidates.append(resolved)

    for dotenv_path in dotenv_candidates:
        val, src = _read_claude_key_from_dotenv(dotenv_path)
        if val and src:
            return val, src

    raise ClaudeAPIError(
        "Missing API_KEY (or ANTHROPIC_API_KEY / CLAUDE_API_KEY). "
        "Put API_KEY=<your_real_key> in the repository .env file, or set it in Colab/Kaggle Secrets."
    )


def has_claude_api_key(api_key: str | None = None) -> tuple[bool, str]:
    """Return `(is_present, source_label)` without exposing any part of the key."""
    try:
        _, src = resolve_claude_api_key(api_key=api_key)
        return True, src
    except ClaudeAPIError:
        return False, "missing"


def build_claude_selection_tool(
    num_algos: int = 12,
    include_predicted_scores: bool = False,
) -> dict[str, Any]:
    """Return Anthropic `tools` schema enforcing `selected_algo_id` (`1..12`) and `selected_algo_name`."""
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
            "description": f"Estimated mean validation accuracy for each candidate algorithm 1..{int(num_algos)}.",
        }
        required.append("predicted_scores")

    return {
        "name": TOOL_NAME_SELECT_ALGO,
        "description": (
            "Record the single optimal FL server aggregation algorithm selected from the privacy-safe "
            "client data signals X_signals and X_summary."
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
    """Construct `POST /v1/messages` request payload with ephemeral System Prompt caching and Tool Use."""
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
            start = txt.find("{")
            end = txt.rfind("}")
            if end > start:
                return txt[start : end + 1]
    if text_blocks:
        return text_blocks[-1]

    raise ClaudeAPIError(
        f"Claude response contained neither '{TOOL_NAME_SELECT_ALGO}' tool_use nor JSON text: "
        f"{json.dumps(content, ensure_ascii=False)[:400]}"
    )


def parse_claude_sse_stream(lines_iter: Any) -> tuple[str, dict[str, int]]:
    """Parse Anthropic `/v1/messages` SSE (`text/event-stream`) chunks into `(choice_json_str, usage_dict)`."""
    in_tok = 0
    out_tok = 0
    cache_create = 0
    cache_read = 0

    tool_blocks: list[dict[str, Any]] = []
    text_blocks: list[str] = []
    active_block_type: str | None = None
    active_tool_name: str | None = None
    active_tool_initial_input: dict[str, Any] | None = None
    active_json_parts: list[str] = []
    active_text_parts: list[str] = []

    def _flush_active_block() -> None:
        nonlocal active_block_type, active_tool_name, active_tool_initial_input, active_json_parts, active_text_parts
        if active_block_type == "tool_use":
            joined = "".join(active_json_parts).strip()
            parsed_in: dict[str, Any] | None = None
            if joined:
                try:
                    obj = json.loads(joined)
                    if isinstance(obj, dict):
                        parsed_in = obj
                except json.JSONDecodeError:
                    parsed_in = None
            if parsed_in is None and isinstance(active_tool_initial_input, dict) and active_tool_initial_input:
                parsed_in = active_tool_initial_input
            if parsed_in is not None:
                tool_blocks.append({"name": active_tool_name, "input": parsed_in})
        elif active_block_type == "text":
            txt = "".join(active_text_parts).strip()
            if txt:
                text_blocks.append(txt)
        active_block_type = None
        active_tool_name = None
        active_tool_initial_input = None
        active_json_parts = []
        active_text_parts = []

    for raw_line in lines_iter:
        if isinstance(raw_line, bytes):
            line = raw_line.decode("utf-8", errors="ignore").strip()
        else:
            line = str(raw_line).strip()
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
            msg_usage = (evt.get("message") or {}).get("usage") or {}
            in_tok = int(msg_usage.get("input_tokens", in_tok))
            out_tok = int(msg_usage.get("output_tokens", out_tok))
            cache_create = int(msg_usage.get("cache_creation_input_tokens", cache_create))
            cache_read = int(msg_usage.get("cache_read_input_tokens", cache_read))
        elif etype == "content_block_start":
            _flush_active_block()
            cb = evt.get("content_block") or {}
            cb_type = cb.get("type")
            if cb_type == "tool_use":
                active_block_type = "tool_use"
                active_tool_name = str(cb.get("name", ""))
                init_in = cb.get("input")
                active_tool_initial_input = init_in if isinstance(init_in, dict) and init_in else None
            elif cb_type == "text":
                active_block_type = "text"
                init_txt = cb.get("text")
                if isinstance(init_txt, str) and init_txt:
                    active_text_parts.append(init_txt)
        elif etype == "content_block_delta":
            delta = evt.get("delta") or {}
            dtype = delta.get("type")
            if dtype == "input_json_delta" and active_block_type == "tool_use":
                pj = delta.get("partial_json")
                if isinstance(pj, str):
                    active_json_parts.append(pj)
            elif dtype == "text_delta" and active_block_type == "text":
                td = delta.get("text")
                if isinstance(td, str):
                    active_text_parts.append(td)
        elif etype == "content_block_stop":
            _flush_active_block()
        elif etype == "message_delta":
            d_usage = evt.get("usage") or {}
            if "output_tokens" in d_usage:
                out_tok = int(d_usage["output_tokens"])

    _flush_active_block()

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


class ClaudeAlgoSelector:
    """Anthropic Claude API client that selects the best of 12 (`T1..T6`) FL algorithms from `X_signals`."""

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
        self._auto_resolved_model: bool = False

    def _pace_if_needed(self) -> None:
        if self.min_interval_sec <= 0.0 or self._last_network_call_ts <= 0.0:
            return
        elapsed = time.perf_counter() - self._last_network_call_ts
        wait_for = self.min_interval_sec - elapsed
        if wait_for > 0.0:
            time.sleep(wait_for)

    def _discover_active_claude_model(
        self,
        client: httpx.Client,
        headers: dict[str, str],
        *,
        exclude: set[str] | None = None,
    ) -> str | None:
        """Query `GET /v1/models` and select by strict preference: sonnet-5.5 -> opus-5.5 -> sonnet-5."""
        excluded = {m.lower() for m in (exclude or set())}
        try:
            resp = client.get(f"{self.base_url}/models", headers=headers)
            if resp.status_code in (401, 403) and "x-api-key" in headers:
                bearer_headers = {**headers, "authorization": f"Bearer {headers['x-api-key']}"}
                resp = client.get(f"{self.base_url}/models", headers=bearer_headers)
            if resp.status_code == 200:
                items = resp.json().get("data") or []
                model_ids = [
                    str(m.get("id", ""))
                    for m in items
                    if isinstance(m, dict) and m.get("id") and str(m.get("id", "")).lower() not in excluded
                ]
                by_lower = {mid.lower(): mid for mid in model_ids}
                for exact_pref in PREFERRED_CLAUDE_FALLBACKS:
                    if exact_pref.lower() in by_lower:
                        return by_lower[exact_pref.lower()]
                for preferred_sub in ("sonnet-5.5", "opus-5.5", "sonnet-5", "sonnet", "opus", "claude"):
                    matches = [mid for mid in model_ids if preferred_sub in mid.lower()]
                    if matches:
                        return matches[0]
                if model_ids:
                    return model_ids[0]
        except Exception:
            pass
        # Offline / non-200 fallback along static preference chain
        for fallback_m in PREFERRED_CLAUDE_FALLBACKS:
            if fallback_m.lower() not in excluded:
                return fallback_m
        return None

    def select_from_prompt_bundle(
        self,
        bundle: dict[str, Any],
        *,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Call Anthropic Claude API (or disk cache) on a pre-built prompt `bundle` and return validated choice."""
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
                validated = parse_and_validate_llm_choice(
                    json.dumps(cached["choice"], ensure_ascii=False),
                    entries=self.entries,
                    require_predicted_scores=self.include_predicted_scores,
                )
                return {
                    **validated,
                    "model": cached.get("model", self.model),
                    "cached": True,
                    "latency_sec": 0.0,
                    "usage": cached.get("usage", {}),
                    "raw_text": cached.get("raw_text", json.dumps(validated, ensure_ascii=False)),
                }

        resolved_key, key_source = resolve_claude_api_key(self._explicit_api_key)
        url = f"{self.base_url}/messages"
        headers = {
            "content-type": "application/json",
            "x-api-key": resolved_key,
            "anthropic-version": ANTHROPIC_API_VERSION,
        }

        last_err: Exception | None = None
        timeout_cfg = httpx.Timeout(
            connect=min(25.0, self.timeout_sec),
            read=self.timeout_sec,
            write=min(30.0, self.timeout_sec),
            pool=min(25.0, self.timeout_sec),
        )

        if self.model.lower() == "auto" and not self._auto_resolved_model:
            with httpx.Client(timeout=timeout_cfg, transport=self._transport) as disc_client:
                discovered = self._discover_active_claude_model(disc_client, headers)
                if discovered:
                    self.model = discovered
                    self._auto_resolved_model = True

        use_sse = self.stream
        tried_models: set[str] = {self.model}

        for attempt in range(self.max_retries + 1):
            payload = build_claude_messages_payload(
                system_prompt=sys_prompt,
                context_json_str=ctx_str,
                model=self.model,
                temperature=self.temperature,
                num_algos=len(self.entries),
                include_predicted_scores=self.include_predicted_scores,
                thinking_budget=self.thinking_budget,
                enable_prompt_caching=self.enable_prompt_caching,
            )
            if use_sse:
                payload["stream"] = True

            self._pace_if_needed()
            t0 = time.perf_counter()
            attempt_headers = {**headers, "connection": "close"} if attempt > 0 else dict(headers)

            # Open a fresh HTTP client per attempt so stalled proxy / Cloudflare TCP sockets are never reused
            try:
                with httpx.Client(timeout=timeout_cfg, transport=self._transport) as client:
                    if use_sse:
                        req_headers = {**attempt_headers, "accept": "text/event-stream"}
                        with client.stream("POST", url, headers=req_headers, json=payload) as resp:
                            self._last_network_call_ts = time.perf_counter()
                            status_code = resp.status_code
                            resp_headers = dict(resp.headers)
                            ctype = resp_headers.get("content-type", "").lower()

                            if status_code >= 400:
                                err_body = resp.read().decode("utf-8", errors="ignore")
                                raw_text = ""
                                usage = {}
                            elif "text/event-stream" in ctype:
                                raw_text, usage = parse_claude_sse_stream(resp.iter_lines())
                                err_body = ""
                            else:
                                body_bytes = resp.read()
                                resp_json = json.loads(body_bytes.decode("utf-8"))
                                raw_text = extract_json_from_claude_response(resp_json)
                                usage_raw = resp_json.get("usage") or {}
                                in_tok = int(usage_raw.get("input_tokens", 0))
                                out_tok = int(usage_raw.get("output_tokens", 0))
                                cc = int(usage_raw.get("cache_creation_input_tokens", 0))
                                cr = int(usage_raw.get("cache_read_input_tokens", 0))
                                usage = {
                                    "prompt_tokens": in_tok + cc + cr,
                                    "input_tokens_uncached": in_tok,
                                    "cache_creation_input_tokens": cc,
                                    "cache_read_input_tokens": cr,
                                    "output_tokens": out_tok,
                                    "total_tokens": in_tok + cc + cr + out_tok,
                                }
                                err_body = ""
                    else:
                        resp = client.post(url, headers=attempt_headers, json=payload)
                        self._last_network_call_ts = time.perf_counter()
                        status_code = resp.status_code
                        resp_headers = dict(resp.headers)
                        if status_code >= 400:
                            err_body = resp.text
                            raw_text = ""
                            usage = {}
                        else:
                            resp_json = resp.json()
                            raw_text = extract_json_from_claude_response(resp_json)
                            usage_raw = resp_json.get("usage") or {}
                            in_tok = int(usage_raw.get("input_tokens", 0))
                            out_tok = int(usage_raw.get("output_tokens", 0))
                            cc = int(usage_raw.get("cache_creation_input_tokens", 0))
                            cr = int(usage_raw.get("cache_read_input_tokens", 0))
                            usage = {
                                "prompt_tokens": in_tok + cc + cr,
                                "input_tokens_uncached": in_tok,
                                "cache_creation_input_tokens": cc,
                                "cache_read_input_tokens": cr,
                                "output_tokens": out_tok,
                                "total_tokens": in_tok + cc + cr + out_tok,
                            }
                            err_body = ""
            except (httpx.TimeoutException, httpx.TransportError, ClaudeAPIError) as exc:
                if isinstance(exc, ClaudeAPIError) and "SSE stream" not in str(exc):
                    raise
                last_err = exc
                if attempt >= self.max_retries:
                    raise ClaudeAPIError(
                        f"Claude network request failed after {attempt + 1} attempts: {exc}"
                    ) from exc
                delay = min(35.0, self.retry_base_delay_sec * (2**attempt)) + random.uniform(0.2, 1.0)
                print(
                    f"    [ClaudeAPI] Network/Stream timeout on attempt {attempt + 1}/{self.max_retries + 1} "
                    f"({type(exc).__name__}); opening fresh connection in {delay:.1f}s...",
                    flush=True,
                )
                time.sleep(delay)
                continue

            latency = round(time.perf_counter() - t0, 4)

            if status_code in (403, 404):
                with httpx.Client(timeout=timeout_cfg, transport=self._transport) as disc_client:
                    discovered = self._discover_active_claude_model(
                        disc_client, headers, exclude=tried_models
                    )
                if discovered and discovered not in tried_models:
                    print(
                        f"[ClaudeAPI] Model '{self.model}' returned {status_code}; switching automatically to fallback model '{discovered}'.",
                        flush=True,
                    )
                    self.model = discovered
                    tried_models.add(discovered)
                    continue

            if status_code in (408, 429, 500, 502, 503, 504, 520, 522, 524, 529):
                last_err = ClaudeAPIError(
                    f"Claude HTTP {status_code}: {err_body[:300]}",
                    status_code=status_code,
                )
                if attempt >= self.max_retries:
                    raise last_err
                retry_after = resp_headers.get("retry-after") or resp_headers.get("Retry-After")
                if retry_after and retry_after.replace(".", "", 1).isdigit():
                    delay = max(float(retry_after), self.retry_base_delay_sec)
                else:
                    delay = min(40.0, self.retry_base_delay_sec * (2**attempt)) + random.uniform(0.2, 1.0)
                print(
                    f"    [ClaudeAPI] HTTP {status_code} on attempt {attempt + 1}/{self.max_retries + 1}; "
                    f"retrying in {delay:.1f}s...",
                    flush=True,
                )
                time.sleep(delay)
                continue

            if status_code >= 400:
                raise ClaudeAPIError(
                    f"Claude HTTP {status_code} (key_source={key_source}, model={self.model}): "
                    f"{err_body[:500]}",
                    status_code=status_code,
                )

            try:
                validated = parse_and_validate_llm_choice(
                    raw_text,
                    entries=self.entries,
                    require_predicted_scores=self.include_predicted_scores,
                )
            except (ValueError, KeyError, json.JSONDecodeError) as parse_exc:
                last_err = parse_exc
                if attempt >= self.max_retries:
                    raise ClaudeAPIError(
                        f"Claude output failed 12-algorithm schema validation: {parse_exc} | raw={raw_text[:300]}"
                    ) from parse_exc
                print(
                    f"    [ClaudeAPI] Schema parse retry {attempt + 1}/{self.max_retries + 1}: {parse_exc}",
                    flush=True,
                )
                time.sleep(self.retry_base_delay_sec)
                continue

            if self.use_cache:
                effective_cache_key = compute_request_cache_key(
                    model=f"claude:{self.model}",
                    system_prompt=sys_prompt,
                    context_json_str=ctx_str,
                    temperature=self.temperature,
                    include_predicted_scores=self.include_predicted_scores,
                    thinking_budget=self.thinking_budget,
                )
                cache_record: dict[str, Any] = {
                    "model": self.model,
                    "choice": validated,
                    "raw_text": raw_text,
                    "usage": usage,
                    "created_at": round(time.time(), 3),
                }
                if metadata:
                    cache_record["metadata"] = metadata
                self.cache.put(effective_cache_key, cache_record)

            return {
                **validated,
                "model": self.model,
                "cached": False,
                "latency_sec": latency,
                "usage": usage,
                "raw_text": raw_text,
            }

        raise ClaudeAPIError(f"Claude request exhausted retries: {last_err}")

    def select_algorithm(
        self,
        *,
        reference_examples: list[dict[str, Any]],
        query_X: list[list[float]],
        signal_names: list[str],
        query_X_summary: dict[str, dict[str, float]] | None = None,
        retrieval_mode: str = "knn",
        top_k_examples: int = 60,
        signal_repr: str = "summary",
        exclude_sample_key: str | None = None,
        exclude_combo_id: int | None = None,
        exclude_partition_transform: tuple[str, str] | None = None,
        exclude_partition_name: str | None = None,
        exclude_transform_name: str | None = None,
        zero_leakage_prompt: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Filter reference examples (zero data leakage), build prompt bundle, and invoke Claude."""
        if zero_leakage_prompt:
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
                verify_zero_leakage=True,
            )
            res = self.select_from_prompt_bundle(bundle, metadata=metadata)
            res["num_reference_examples"] = len(selected_refs)
            res["retrieval_mode"] = retrieval_mode
            res["retrieval_meta"] = retrieval_meta
            return res

        selected_refs = select_reference_examples(
            reference_examples,
            query_X=query_X,
            signal_names=signal_names,
            query_X_summary=query_X_summary,
            retrieval_mode=retrieval_mode,
            top_k=top_k_examples,
            exclude_sample_key=exclude_sample_key,
            exclude_combo_id=exclude_combo_id,
            exclude_partition_transform=exclude_partition_transform,
        )
        bundle = build_client_signals_prompt_bundle(
            examples_samples=selected_refs,
            query_X=query_X,
            signal_names=signal_names,
            query_X_summary=query_X_summary,
            entries=self.entries,
            signal_repr=signal_repr,
            include_predicted_scores=self.include_predicted_scores,
        )
        res = self.select_from_prompt_bundle(bundle, metadata=metadata)
        res["num_reference_examples"] = len(selected_refs)
        res["retrieval_mode"] = retrieval_mode
        return res
