"""Claude API configuration, credential resolution, base URL normalization, and disk response cache."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
from dataclasses import dataclass
from typing import Any

from llm_selector.algo_catalog import REPO_ROOT

DEFAULT_CLAUDE_MODEL = "claude-sonnet-5.5"
PREFERRED_CLAUDE_FALLBACKS = ("claude-sonnet-5.5", "claude-opus-5.5", "claude-sonnet-5")
ANTHROPIC_API_BASE_URL = "https://api.anthropic.com/v1"
ANTHROPIC_API_VERSION = "2023-06-01"
DEFAULT_CLAUDE_CACHE_PATH = REPO_ROOT / "results" / "claude_api_cache.jsonl"
TOOL_NAME_SELECT_ALGO = "select_fl_algorithm"

_PLACEHOLDER_KEYS = {"my_api_key", "your_api_key", "your_api_key_here", "replace_me"}
_API_KEY_ENV_NAMES = ("API_KEY", "ANTHROPIC_API_KEY", "CLAUDE_API_KEY")


class ClaudeAPIError(RuntimeError):
    """Raised when the Anthropic Claude API returns an unrecoverable HTTP or schema error."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass
class ClaudeConfig:
    """Configuration container for Anthropic Claude API requests."""

    model: str = DEFAULT_CLAUDE_MODEL
    api_key: str | None = None
    temperature: float = 0.0
    thinking_budget: int | None = None
    include_predicted_scores: bool = False
    enable_prompt_caching: bool = True
    stream: bool = True
    use_cache: bool = True
    cache_path: str | pathlib.Path | None = DEFAULT_CLAUDE_CACHE_PATH
    max_retries: int = 5
    retry_base_delay_sec: float = 2.5
    min_interval_sec: float = 0.0
    timeout_sec: float = 90.0
    base_url: str | None = None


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
            if k.strip() in ("ANTHROPIC_BASE_URL", "CLAUDE_BASE_URL", "API_BASE_URL"):
                val = v.strip().strip('"').strip("'")
                if val:
                    return val
    return None


def normalize_anthropic_base_url(base_url: str | None = None) -> str:
    """Resolve and normalize Anthropic-compatible base URL across args, env, and `.env`."""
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


def _is_valid_key_value(val: str | None) -> bool:
    if not isinstance(val, str):
        return False
    s = val.strip()
    return bool(s) and s.lower() not in _PLACEHOLDER_KEYS


def _read_claude_key_from_dotenv(dotenv_path: pathlib.Path) -> tuple[str | None, str | None]:
    if not dotenv_path.is_file():
        return None, None
    try:
        lines = dotenv_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return None, None

    found: dict[str, str] = {}
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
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
    """Resolve `(secret_key, source_label)` safely without logging the secret."""
    if _is_valid_key_value(api_key):
        return str(api_key).strip(), "explicit_arg"

    for env_name in _API_KEY_ENV_NAMES:
        val = os.environ.get(env_name, "").strip()
        if _is_valid_key_value(val):
            return val, f"env:{env_name}"

    colab_val, colab_src = _read_claude_key_from_colab_userdata()
    if colab_val and colab_src:
        return colab_val, colab_src

    seen: set[pathlib.Path] = set()
    for p in (REPO_ROOT / ".env", pathlib.Path.cwd() / ".env", pathlib.Path.home() / ".env"):
        resolved = p.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        val, src = _read_claude_key_from_dotenv(resolved)
        if val and src:
            return val, src

    raise ClaudeAPIError(
        "Missing API_KEY (or ANTHROPIC_API_KEY / CLAUDE_API_KEY). "
        "Add API_KEY=<your_key> to .env or set it in environment / Colab Secrets."
    )


def has_claude_api_key(api_key: str | None = None) -> tuple[bool, str]:
    """Return `(is_present, source_label)` without exposing any key characters."""
    try:
        _, src = resolve_claude_api_key(api_key=api_key)
        return True, src
    except ClaudeAPIError:
        return False, "missing"


def compute_request_cache_key(
    *,
    model: str,
    system_prompt: str,
    context_json_str: str,
    temperature: float,
    include_predicted_scores: bool,
    thinking_budget: int | None = None,
) -> str:
    """Compute deterministic SHA-256 cache key over model, config, system prompt, and query context."""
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
    """Append-only JSONL disk cache mapping `cache_key` -> validated selection & usage metadata."""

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
