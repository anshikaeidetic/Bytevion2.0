"""Provider-specific token counting.

The 22 engine modules use `(len(text) + 3) // 4` as a rough estimate. That's
fine for cost dashboards but ~30 percent wrong for window-overflow decisions.
This module dispatches to the real tokenizer per model when available, falls
back to the heuristic when not.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

_TIKTOKEN_ENCODERS: dict[str, Any] = {}
_TIKTOKEN_IMPORT_FAILED = False


def _approx_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


def _message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text") or item.get("input_text") or ""
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    if content is None:
        return ""
    return str(content)


def _flat_text(messages: Iterable[dict[str, Any]]) -> str:
    parts: list[str] = []
    for message in messages:
        role = str(message.get("role") or "")
        text = _message_text(message)
        parts.append(f"{role}\n{text}")
    return "\n\n".join(parts)


def _tiktoken_for(model_ref: str) -> Any | None:
    global _TIKTOKEN_IMPORT_FAILED
    if _TIKTOKEN_IMPORT_FAILED:
        return None
    cached = _TIKTOKEN_ENCODERS.get(model_ref)
    if cached is not None:
        return cached
    try:
        import tiktoken
    except ImportError:
        _TIKTOKEN_IMPORT_FAILED = True
        return None
    try:
        encoder = tiktoken.encoding_for_model(model_ref)
    except Exception:
        encoder = tiktoken.get_encoding("cl100k_base")
    _TIKTOKEN_ENCODERS[model_ref] = encoder
    return encoder


def count_tokens(
    messages: Iterable[dict[str, Any]],
    *,
    model_ref: str = "",
    adapter_profile: str = "",
) -> int:
    """Count input tokens for a message list. Uses tiktoken for OpenAI-family
    models when available; falls back to the project's approx-tokens heuristic."""
    messages_list = list(messages)
    lowered = model_ref.lower()
    profile = adapter_profile.lower()
    if "gpt" in lowered or lowered.startswith(("o1", "o3", "o4")) or profile == "byte_compatible" or profile == "byte_reasoning":
        encoder = _tiktoken_for(model_ref or "gpt-4")
        if encoder is not None:
            try:
                total = 0
                # Per OpenAI's "How to count tokens" doc: ~4 tokens overhead per message
                # for chat-completions framing (role + name + content separators).
                for msg in messages_list:
                    total += 4
                    total += len(encoder.encode(_message_text(msg)))
                total += 2  # priming for the assistant turn
                return total
            except Exception:
                pass
    return _approx_tokens(_flat_text(messages_list))


def count_text_tokens(text: str, *, model_ref: str = "", adapter_profile: str = "") -> int:
    """Token count for a raw string (no per-message chat framing) — for compression budgeting.
    Uses tiktoken for OpenAI-family models when available, else the approx heuristic; mirrors
    count_tokens' backend selection so the two agree on a given model."""
    if not text:
        return 0
    lowered = model_ref.lower()
    profile = adapter_profile.lower()
    if "gpt" in lowered or lowered.startswith(("o1", "o3", "o4")) or profile in {"byte_compatible", "byte_reasoning"}:
        encoder = _tiktoken_for(model_ref or "gpt-4")
        if encoder is not None:
            try:
                return len(encoder.encode(text))
            except Exception:
                pass
    return _approx_tokens(text)


# Conservative published context-window sizes for common models. Update as new
# models ship. Used for pre-call overflow detection; trimming kicks in well
# before the hard ceiling (see `effective_window`).
_MODEL_WINDOWS: dict[str, int] = {
    "gpt-3.5-turbo": 16_385,
    "gpt-4": 8_192,
    "gpt-4-turbo": 128_000,
    "gpt-4o": 128_000,
    "gpt-4o-mini": 128_000,
    "gpt-4.1": 1_000_000,
    "gpt-5": 400_000,
    "o1": 200_000,
    "o3": 200_000,
    "o4": 200_000,
    "claude-3-5-sonnet": 200_000,
    "claude-3-5-haiku": 200_000,
    "claude-3-opus": 200_000,
    "claude-3-sonnet": 200_000,
    "claude-3-haiku": 200_000,
    "claude-4": 200_000,
    "claude-4.5": 200_000,
    "claude-4.7": 200_000,
    "gemini-1.5-pro": 2_000_000,
    "gemini-1.5-flash": 1_000_000,
    "gemini-2.5-pro": 2_000_000,
    "gemini-2.5-flash": 1_000_000,
    "deepseek": 64_000,
}


def model_window(model_ref: str) -> int:
    """Return the published input-context window in tokens. Returns 8192 as a
    conservative default when the model isn't recognized."""
    lowered = (model_ref or "").lower()
    for prefix, window in _MODEL_WINDOWS.items():
        if prefix in lowered:
            return window
    return 8_192


def effective_window(model_ref: str, *, max_tokens_reserved: int = 1024) -> int:
    """Window minus output-token reservation. The caller's `max_tokens` should
    fit; if `max_tokens` is unknown, the 1024-token default leaves headroom."""
    return max(1, model_window(model_ref) - max_tokens_reserved)


__all__ = [
    "count_tokens",
    "effective_window",
    "model_window",
]
