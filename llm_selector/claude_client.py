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
    parse_and_validate_llm_choice,
    select_reference_examples,
)

DEFAULT_CLAUDE_MODEL = "claude-sonnet-4-6"
ANTHROPIC_API_BASE_URL = "https://api.anthropic.com/v1"
ANTHROPIC_API_VERSION = "2023-06-01"
DEFAULT_CLAUDE_CACHE_PATH = REPO_ROOT / "experiments" / "result" / "claude_api_cache.jsonl"
TOOL_NAME_SELECT_ALGO = "select_fl_algorithm"


def normalize_anthropic_base_url(base_url: str | None = None) -> str:
    """Resolve and normalize Anthropic-compatible base URL (supports `ANTHROPIC_BASE_URL` env)."""
    raw = str(
        base_url
        or os.environ.get("ANTHROPIC_BASE_URL")
        or os.environ.get("CLAUDE_BASE_URL")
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


def _read_claude_key_from_dotenv(dotenv_path: pathlib.Path) -> tuple[str | None, str | None]:
    """Parse `ANTHROPIC_API_KEY` or `CLAUDE_API_KEY` from `.env` without echoing contents."""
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
        if k not in ("ANTHROPIC_API_KEY", "CLAUDE_API_KEY"):
            continue
        val = v.strip()
        if len(val) >= 2 and ((val[0] == val[-1] == '"') or (val[0] == val[-1] == "'")):
            val = val[1:-1].strip()
        if val:
            found[k] = val

    for key_name in ("ANTHROPIC_API_KEY", "CLAUDE_API_KEY"):
        if key_name in found:
            return found[key_name], f"dotenv:{dotenv_path.name}:{key_name}"
    return None, None


def _read_claude_key_from_colab_userdata() -> tuple[str | None, str | None]:
    """Read `ANTHROPIC_API_KEY` or `CLAUDE_API_KEY` from Google Colab Secrets."""
    try:
        from google.colab import userdata  # type: ignore[import-not-found]
    except Exception:
        return None, None

    for key_name in ("ANTHROPIC_API_KEY", "CLAUDE_API_KEY"):
        try:
            val = userdata.get(key_name)
        except Exception:
            val = None
        if isinstance(val, str) and val.strip():
            return val.strip(), f"colab_userdata:{key_name}"
    return None, None


def resolve_claude_api_key(api_key: str | None = None) -> tuple[str, str]:
    """Resolve `(secret_key, source_label)` safely without printing or logging the key."""
    if isinstance(api_key, str) and api_key.strip():
        return api_key.strip(), "explicit_arg"

    for env_name in ("ANTHROPIC_API_KEY", "CLAUDE_API_KEY"):
        val = os.environ.get(env_name, "").strip()
        if val:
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
        "Missing ANTHROPIC_API_KEY (or CLAUDE_API_KEY). "
        "On Google Colab: add ANTHROPIC_API_KEY in the left sidebar Secrets (key icon) and enable notebook access, "
        "or enter it via getpass.getpass(). "
        "Locally: save ANTHROPIC_API_KEY=... in the repository .env file."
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
        use_cache: bool = True,
        cache_path: str | pathlib.Path | None = DEFAULT_CLAUDE_CACHE_PATH,
        max_retries: int = 5,
        retry_base_delay_sec: float = 2.0,
        min_interval_sec: float = 0.0,
        timeout_sec: float = 120.0,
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
        self.use_cache = bool(use_cache)
        self.cache = ClaudeResponseCache(cache_path if use_cache else None)
        self.max_retries = max(0, int(max_retries))
        self.retry_base_delay_sec = max(0.05, float(retry_base_delay_sec))
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        self.timeout_sec = max(5.0, float(timeout_sec))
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

    def _discover_active_claude_model(self, client: httpx.Client, headers: dict[str, str]) -> str | None:
        """Query `GET /v1/models` to auto-select an allowed Sonnet/Claude model on 403/404 or `model='auto'`."""
        try:
            resp = client.get(f"{self.base_url}/models", headers=headers)
            if resp.status_code in (401, 403) and "x-api-key" in headers:
                bearer_headers = {**headers, "authorization": f"Bearer {headers['x-api-key']}"}
                resp = client.get(f"{self.base_url}/models", headers=bearer_headers)
            if resp.status_code != 200:
                return None
            items = resp.json().get("data") or []
            model_ids = [str(m.get("id", "")) for m in items if isinstance(m, dict) and m.get("id")]
            for preferred_sub in ("sonnet", "opus", "haiku", "claude"):
                matches = [mid for mid in model_ids if preferred_sub in mid.lower()]
                if matches:
                    return matches[0]
            if model_ids:
                return model_ids[0]
        except Exception:
            return None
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
        with httpx.Client(timeout=self.timeout_sec, transport=self._transport) as client:
            if self.model.lower() == "auto" and not self._auto_resolved_model:
                discovered = self._discover_active_claude_model(client, headers)
                if discovered:
                    self.model = discovered
                    self._auto_resolved_model = True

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
                self._pace_if_needed()
                t0 = time.perf_counter()
                try:
                    resp = client.post(url, headers=headers, json=payload)
                    self._last_network_call_ts = time.perf_counter()
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    last_err = exc
                    if attempt >= self.max_retries:
                        raise ClaudeAPIError(
                            f"Claude network request failed after {attempt + 1} attempts: {exc}"
                        ) from exc
                    delay = self.retry_base_delay_sec * (2**attempt) + random.uniform(0.0, 0.25)
                    time.sleep(delay)
                    continue

                latency = round(time.perf_counter() - t0, 4)

                if resp.status_code in (403, 404) and not self._auto_resolved_model:
                    self._auto_resolved_model = True
                    discovered = self._discover_active_claude_model(client, headers)
                    if discovered and discovered != self.model:
                        print(
                            f"[ClaudeAPI] Model '{self.model}' returned {resp.status_code}; switching automatically to allowed model '{discovered}'."
                        )
                        self.model = discovered
                        continue

                if resp.status_code in (429, 500, 502, 503, 504, 529):
                    last_err = ClaudeAPIError(
                        f"Claude HTTP {resp.status_code}: {resp.text[:300]}",
                        status_code=resp.status_code,
                    )
                    if attempt >= self.max_retries:
                        raise last_err
                    retry_after = resp.headers.get("retry-after") or resp.headers.get("Retry-After")
                    if retry_after and retry_after.replace(".", "", 1).isdigit():
                        delay = max(float(retry_after), self.retry_base_delay_sec)
                    else:
                        delay = self.retry_base_delay_sec * (2**attempt) + random.uniform(0.0, 0.5)
                    time.sleep(delay)
                    continue

                if resp.status_code >= 400:
                    raise ClaudeAPIError(
                        f"Claude HTTP {resp.status_code} (key_source={key_source}, model={self.model}): "
                        f"{resp.text[:500]}",
                        status_code=resp.status_code,
                    )

                resp_json = resp.json()
                raw_text = extract_json_from_claude_response(resp_json)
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
                    time.sleep(self.retry_base_delay_sec)
                    continue

                usage_raw = resp_json.get("usage") or {}
                in_tok = int(usage_raw.get("input_tokens", 0))
                out_tok = int(usage_raw.get("output_tokens", 0))
                cache_create = int(usage_raw.get("cache_creation_input_tokens", 0))
                cache_read = int(usage_raw.get("cache_read_input_tokens", 0))
                usage = {
                    "prompt_tokens": in_tok + cache_create + cache_read,
                    "input_tokens_uncached": in_tok,
                    "cache_creation_input_tokens": cache_create,
                    "cache_read_input_tokens": cache_read,
                    "output_tokens": out_tok,
                    "total_tokens": in_tok + cache_create + cache_read + out_tok,
                }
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
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Filter reference examples (zero data leakage), build prompt bundle, and invoke Claude."""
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
