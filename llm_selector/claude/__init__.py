"""Modular Claude API client subpackage (`config`, `request`, `parser`)."""

from llm_selector.claude.config import (
    ANTHROPIC_API_BASE_URL,
    ANTHROPIC_API_VERSION,
    DEFAULT_CLAUDE_CACHE_PATH,
    DEFAULT_CLAUDE_MODEL,
    PREFERRED_CLAUDE_FALLBACKS,
    TOOL_NAME_SELECT_ALGO,
    ClaudeAPIError,
    ClaudeConfig,
    ClaudeResponseCache,
    compute_request_cache_key,
    has_claude_api_key,
    normalize_anthropic_base_url,
    resolve_claude_api_key,
)
from llm_selector.claude.parser import (
    SelectionResult,
    build_selection_result,
    extract_json_from_claude_response,
    extract_usage_dict,
    parse_claude_sse_stream,
)
from llm_selector.claude.request import (
    build_claude_messages_payload,
    build_claude_selection_tool,
    discover_active_claude_model,
    dispatch_claude_request,
)

__all__ = [
    "ANTHROPIC_API_BASE_URL",
    "ANTHROPIC_API_VERSION",
    "DEFAULT_CLAUDE_CACHE_PATH",
    "DEFAULT_CLAUDE_MODEL",
    "PREFERRED_CLAUDE_FALLBACKS",
    "TOOL_NAME_SELECT_ALGO",
    "ClaudeAPIError",
    "ClaudeConfig",
    "ClaudeResponseCache",
    "SelectionResult",
    "build_claude_messages_payload",
    "build_claude_selection_tool",
    "build_selection_result",
    "compute_request_cache_key",
    "discover_active_claude_model",
    "dispatch_claude_request",
    "extract_json_from_claude_response",
    "extract_usage_dict",
    "has_claude_api_key",
    "normalize_anthropic_base_url",
    "parse_claude_sse_stream",
    "resolve_claude_api_key",
]
