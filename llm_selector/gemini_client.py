"""Google Gemini API client for Privacy-Safe Client-Signal -> 12-Algorithm (`T1..T6`) FL Selection.

Features:
  - Safe credential resolution (`resolve_gemini_api_key`, `has_gemini_api_key`) across:
      1. Explicit Python argument (for testing)
      2. `GEMINI_API_KEY` / `GOOGLE_API_KEY` environment variables
      3. Google Colab Secrets (`google.colab.userdata.get('GEMINI_API_KEY')`)
      4. Local `.env` files (`<repo>/.env`, `./.env`, `~/.env`)
    Never logs or prints secret values.
  - Native Gemini `v1beta` REST Structured JSON Outputs (`responseMimeType="application/json"` +
    `responseSchema`) via pre-installed `httpx` (zero extra dependencies; works out-of-the-box on
    both local `.venv` and Google Colab).
  - Handles Gemini 2.5 thinking parts cleanly (`part.get("thought")`), optional `thinking_budget`,
    strict post-validation against `ALL12_CATALOG` (`1..12`), SHA-256 disk caching for zero-cost
    resume on Colab, and exponential backoff on HTTP 429 / 5xx rate-limit responses.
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

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_API_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_CACHE_PATH = REPO_ROOT / "experiments" / "result" / "gemini_api_cache.jsonl"


class GeminiAPIError(RuntimeError):
    """Raised when the Gemini API returns an unrecoverable HTTP or schema error."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _read_key_from_dotenv(dotenv_path: pathlib.Path) -> tuple[str | None, str | None]:
    """Parse `GEMINI_API_KEY` or `GOOGLE_API_KEY` from a `.env` file without echoing contents."""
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
        if k not in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
            continue
        val = v.strip()
        if len(val) >= 2 and ((val[0] == val[-1] == '"') or (val[0] == val[-1] == "'")):
            val = val[1:-1].strip()
        if val:
            found[k] = val

    for key_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        if key_name in found:
            return found[key_name], f"dotenv:{dotenv_path.name}:{key_name}"
    return None, None


def _read_key_from_colab_userdata() -> tuple[str | None, str | None]:
    """Read `GEMINI_API_KEY` or `GOOGLE_API_KEY` from Google Colab Secrets if running on Colab."""
    try:
        from google.colab import userdata  # type: ignore[import-not-found]
    except Exception:
        return None, None

    for key_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        try:
            val = userdata.get(key_name)
        except Exception:
            val = None
        if isinstance(val, str) and val.strip():
            return val.strip(), f"colab_userdata:{key_name}"
    return None, None


def resolve_gemini_api_key(api_key: str | None = None) -> tuple[str, str]:
    """Resolve `(secret_key, source_label)` safely without printing or logging the key."""
    if isinstance(api_key, str) and api_key.strip():
        return api_key.strip(), "explicit_arg"

    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.environ.get(env_name, "").strip()
        if val:
            return val, f"env:{env_name}"

    colab_val, colab_src = _read_key_from_colab_userdata()
    if colab_val and colab_src:
        return colab_val, colab_src

    dotenv_candidates: list[pathlib.Path] = []
    for p in (REPO_ROOT / ".env", pathlib.Path.cwd() / ".env", pathlib.Path.home() / ".env"):
        resolved = p.resolve()
        if resolved not in dotenv_candidates:
            dotenv_candidates.append(resolved)

    for dotenv_path in dotenv_candidates:
        val, src = _read_key_from_dotenv(dotenv_path)
        if val and src:
            return val, src

    raise GeminiAPIError(
        "Missing GEMINI_API_KEY (or GOOGLE_API_KEY). "
        "On Google Colab: add GEMINI_API_KEY in the left sidebar Secrets (key icon) and enable notebook access, "
        "or set os.environ['GEMINI_API_KEY'] via getpass.getpass(). "
        "Locally: save GEMINI_API_KEY=... in the repository .env file."
    )


def has_gemini_api_key(api_key: str | None = None) -> tuple[bool, str]:
    """Return `(is_present, source_label)` without exposing any part of the key."""
    try:
        _, src = resolve_gemini_api_key(api_key=api_key)
        return True, src
    except GeminiAPIError:
        return False, "missing"


def normalize_gemini_model_name(model: str) -> str:
    """Strip optional `models/` prefix so both `gemini-2.5-flash` and `models/gemini-2.5-flash` work."""
    cleaned = str(model or DEFAULT_GEMINI_MODEL).strip()
    if cleaned.startswith("models/"):
        return cleaned[len("models/") :]
    return cleaned


def build_gemini_response_schema(include_predicted_scores: bool = False) -> dict[str, Any]:
    """Return Gemini `v1beta` `responseSchema` enforcing `selected_algo_id` and `selected_algo_name`."""
    props: dict[str, Any] = {
        "selected_algo_id": {
            "type": "INTEGER",
            "description": "1-based index of the chosen FL aggregation algorithm in [1, 12].",
        },
        "selected_algo_name": {
            "type": "STRING",
            "description": "Exact canonical algorithm name matching selected_algo_id in algo_index_map.",
        },
    }
    required = ["selected_algo_id", "selected_algo_name"]
    if include_predicted_scores:
        props["predicted_scores"] = {
            "type": "ARRAY",
            "items": {"type": "NUMBER"},
            "description": "Estimated mean validation accuracy for each candidate algorithm 1..12.",
        }
        required.append("predicted_scores")
    return {
        "type": "OBJECT",
        "properties": props,
        "required": required,
    }


def build_gemini_generate_payload(
    system_prompt: str,
    context_json_str: str,
    *,
    temperature: float = 0.0,
    include_predicted_scores: bool = False,
    thinking_budget: int | None = None,
    max_output_tokens: int | None = 4096,
) -> dict[str, Any]:
    """Construct the exact `generateContent` JSON body for Gemini REST `v1beta`."""
    gen_cfg: dict[str, Any] = {
        "temperature": float(temperature),
        "responseMimeType": "application/json",
        "responseSchema": build_gemini_response_schema(
            include_predicted_scores=include_predicted_scores
        ),
    }
    if max_output_tokens is not None and int(max_output_tokens) > 0:
        gen_cfg["maxOutputTokens"] = int(max_output_tokens)
    if thinking_budget is not None:
        gen_cfg["thinkingConfig"] = {"thinkingBudget": int(thinking_budget)}

    return {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": context_json_str}]}],
        "generationConfig": gen_cfg,
    }


def extract_text_from_gemini_response(resp_json: dict[str, Any]) -> str:
    """Extract non-thought output JSON text from Gemini `generateContent` response."""
    candidates = resp_json.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        block_reason = resp_json.get("promptFeedback", {}).get("blockReason")
        raise GeminiAPIError(
            f"Gemini response returned no candidates (blockReason={block_reason}): "
            f"{json.dumps(resp_json, ensure_ascii=False)[:400]}"
        )

    first = candidates[0]
    content = first.get("content") or {}
    parts = content.get("parts") or []
    non_thought_texts: list[str] = []
    all_texts: list[str] = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        txt = part.get("text")
        if isinstance(txt, str) and txt.strip():
            all_texts.append(txt.strip())
            if not bool(part.get("thought", False)):
                non_thought_texts.append(txt.strip())

    pool = non_thought_texts if non_thought_texts else all_texts
    if not pool:
        finish_reason = first.get("finishReason", "UNKNOWN")
        raise GeminiAPIError(
            f"Gemini candidate contained no text parts (finishReason={finish_reason})."
        )

    # Prefer the last part that looks like a JSON object if multiple text parts exist
    for candidate_txt in reversed(pool):
        if "{" in candidate_txt and "}" in candidate_txt:
            return candidate_txt
    return pool[-1]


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
            "model": normalize_gemini_model_name(model),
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


class GeminiResponseCache:
    """Append-only JSONL disk cache mapping `cache_key` -> validated Gemini choice & usage metadata."""

    def __init__(self, cache_path: str | pathlib.Path | None = DEFAULT_CACHE_PATH) -> None:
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


class GeminiAlgoSelector:
    """High-level Gemini API client that selects the best of 12 (`T1..T6`) FL algorithms from `X_signals`."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_GEMINI_MODEL,
        api_key: str | None = None,
        entries: list[AlgoEntry] | None = None,
        temperature: float = 0.0,
        thinking_budget: int | None = None,
        include_predicted_scores: bool = False,
        use_cache: bool = True,
        cache_path: str | pathlib.Path | None = DEFAULT_CACHE_PATH,
        max_retries: int = 5,
        retry_base_delay_sec: float = 2.0,
        min_interval_sec: float = 0.0,
        timeout_sec: float = 120.0,
        base_url: str = GEMINI_API_BASE_URL,
        http_transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = normalize_gemini_model_name(model)
        self._explicit_api_key = api_key
        self.entries = list(entries) if entries is not None else list(ALL12_CATALOG)
        self.temperature = float(temperature)
        self.thinking_budget = thinking_budget
        self.include_predicted_scores = bool(include_predicted_scores)
        self.use_cache = bool(use_cache)
        self.cache = GeminiResponseCache(cache_path if use_cache else None)
        self.max_retries = max(0, int(max_retries))
        self.retry_base_delay_sec = max(0.05, float(retry_base_delay_sec))
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        self.timeout_sec = max(5.0, float(timeout_sec))
        self.base_url = str(base_url).rstrip("/")
        self._transport = http_transport
        self._last_network_call_ts: float = 0.0

    def _pace_if_needed(self) -> None:
        if self.min_interval_sec <= 0.0 or self._last_network_call_ts <= 0.0:
            return
        elapsed = time.perf_counter() - self._last_network_call_ts
        wait_for = self.min_interval_sec - elapsed
        if wait_for > 0.0:
            time.sleep(wait_for)

    def select_from_prompt_bundle(
        self,
        bundle: dict[str, Any],
        *,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Call Gemini API (or disk cache) on a pre-built prompt `bundle` and return validated choice."""
        sys_prompt = str(bundle["system_prompt"])
        ctx_str = str(bundle["context_json_str"])

        cache_key = compute_request_cache_key(
            model=self.model,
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
                    "model": self.model,
                    "cached": True,
                    "latency_sec": 0.0,
                    "usage": cached.get("usage", {}),
                    "raw_text": cached.get("raw_text", json.dumps(validated, ensure_ascii=False)),
                }

        resolved_key, key_source = resolve_gemini_api_key(self._explicit_api_key)
        url = f"{self.base_url}/models/{self.model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": resolved_key,
        }

        payload = build_gemini_generate_payload(
            system_prompt=sys_prompt,
            context_json_str=ctx_str,
            temperature=self.temperature,
            include_predicted_scores=self.include_predicted_scores,
            thinking_budget=self.thinking_budget,
        )

        last_err: Exception | None = None
        active_payload = payload

        with httpx.Client(timeout=self.timeout_sec, transport=self._transport) as client:
            for attempt in range(self.max_retries + 1):
                self._pace_if_needed()
                t0 = time.perf_counter()
                try:
                    resp = client.post(url, headers=headers, json=active_payload)
                    self._last_network_call_ts = time.perf_counter()
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    last_err = exc
                    if attempt >= self.max_retries:
                        raise GeminiAPIError(
                            f"Gemini network request failed after {attempt + 1} attempts: {exc}"
                        ) from exc
                    delay = self.retry_base_delay_sec * (2**attempt) + random.uniform(0.0, 0.25)
                    time.sleep(delay)
                    continue

                latency = round(time.perf_counter() - t0, 4)

                # Fallback automatically if a non-2.5 Gemini model rejects `thinkingConfig` with HTTP 400
                if (
                    resp.status_code == 400
                    and "thinkingConfig" in active_payload.get("generationConfig", {})
                    and "thinking" in resp.text.lower()
                ):
                    active_payload = json.loads(json.dumps(active_payload))
                    active_payload["generationConfig"].pop("thinkingConfig", None)
                    continue

                if resp.status_code in (429, 500, 502, 503, 504):
                    err_snippet = resp.text[:300]
                    last_err = GeminiAPIError(
                        f"Gemini HTTP {resp.status_code}: {err_snippet}",
                        status_code=resp.status_code,
                    )
                    if attempt >= self.max_retries:
                        raise last_err
                    retry_after = resp.headers.get("Retry-After")
                    if retry_after and retry_after.isdigit():
                        delay = max(float(retry_after), self.retry_base_delay_sec)
                    else:
                        delay = self.retry_base_delay_sec * (2**attempt) + random.uniform(0.0, 0.5)
                    time.sleep(delay)
                    continue

                if resp.status_code >= 400:
                    raise GeminiAPIError(
                        f"Gemini HTTP {resp.status_code} (key_source={key_source}): {resp.text[:500]}",
                        status_code=resp.status_code,
                    )

                resp_json = resp.json()
                raw_text = extract_text_from_gemini_response(resp_json)
                try:
                    validated = parse_and_validate_llm_choice(
                        raw_text,
                        entries=self.entries,
                        require_predicted_scores=self.include_predicted_scores,
                    )
                except (ValueError, KeyError, json.JSONDecodeError) as parse_exc:
                    last_err = parse_exc
                    if attempt >= self.max_retries:
                        raise GeminiAPIError(
                            f"Gemini output failed 12-algorithm schema validation: {parse_exc} | raw={raw_text[:300]}"
                        ) from parse_exc
                    time.sleep(self.retry_base_delay_sec)
                    continue

                usage_raw = resp_json.get("usageMetadata") or {}
                usage = {
                    "prompt_tokens": int(usage_raw.get("promptTokenCount", 0)),
                    "output_tokens": int(usage_raw.get("candidatesTokenCount", 0)),
                    "thought_tokens": int(usage_raw.get("thoughtsTokenCount", 0)),
                    "total_tokens": int(usage_raw.get("totalTokenCount", 0)),
                }
                if self.use_cache:
                    cache_record: dict[str, Any] = {
                        "model": self.model,
                        "choice": validated,
                        "raw_text": raw_text,
                        "usage": usage,
                        "created_at": round(time.time(), 3),
                    }
                    if metadata:
                        cache_record["metadata"] = metadata
                    self.cache.put(cache_key, cache_record)

                return {
                    **validated,
                    "model": self.model,
                    "cached": False,
                    "latency_sec": latency,
                    "usage": usage,
                    "raw_text": raw_text,
                }

        raise GeminiAPIError(f"Gemini request exhausted retries: {last_err}")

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
        """Filter reference examples (zero data leakage), build prompt bundle, and invoke Gemini."""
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
