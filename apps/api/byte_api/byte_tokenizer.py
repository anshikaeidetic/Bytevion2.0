"""Provider-specific token counting.

The 22 engine modules use `(len(text) + 3) // 4` as a rough estimate. That's
fine for cost dashboards but ~30 percent wrong for window-overflow decisions.
This module dispatches to the real tokenizer per model when available, falls
back to the heuristic when not.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from byte_api.byte_utils import approx_tokens

_TIKTOKEN_ENCODERS: dict[str, Any] = {}
_TIKTOKEN_IMPORT_FAILED = False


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
    # max(1, ...) keeps the historical floor: an empty message stack still
    # estimates at least one token (approx_tokens returns 0 for empty input).
    return max(1, approx_tokens(_flat_text(messages_list)))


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
    return approx_tokens(text)


# Conservative published context-window sizes for common models. Used for
# pre-call overflow detection; trimming kicks in well before the hard ceiling
# (see `effective_window`).
#
# SINGLE SOURCE OF TRUTH: `provider_capabilities` (ProviderCapability.max_context_tokens)
# is the canonical context-window record. This table is a lookup-only mirror kept
# in sync with it, and exists because `model_window` is called with just a model
# ref (no adapter_profile), whereas several capability entries are profile-gated
# and so unreachable from here. When a window changes, update `provider_capabilities`
# first, then reconcile the matching key below.
#
# Every key here resolves to the same window `provider_capabilities` reports for
# that model, with three deliberately finer-grained entries that the coarse
# capability fragments cannot express on their own (kept here so overflow budgeting
# stays accurate):
#   * "gpt-4"         -> 8_192   (the bare gpt-4; capabilities has no bare-gpt-4
#                                 fragment so it would fall through to permissive)
#   * "gpt-3.5-turbo" -> 16_385  (exact published 16k window; capabilities rounds
#                                 the "gpt-3.5" fragment to 16_000)
#   * "*-pro" gemini  -> 2_000_000 (Pro variants are 2M; the "gemini-1.5"/"gemini-2.5"
#                                 capability fragments report the 1M Flash window and
#                                 cannot split pro vs flash)
_MODEL_WINDOWS: dict[str, int] = {
    "gpt-3.5-turbo": 16_385,
    "gpt-4": 8_192,
    "gpt-4-turbo": 128_000,
    "gpt-4o": 128_000,
    "gpt-4o-mini": 128_000,
    "gpt-4.1": 1_000_000,
    "gpt-5": 1_000_000,  # canonical per provider_capabilities (was 400_000 — drifted)
    "o1": 200_000,
    "o3": 200_000,
    "o4": 200_000,
    "claude-3-5-sonnet": 200_000,
    "claude-3-5-haiku": 200_000,
    "claude-3-opus": 200_000,
    "claude-3-sonnet": 200_000,
    "claude-3-haiku": 200_000,
    # claude-4 family: keys mirror provider_capabilities' fragments
    # (claude-{opus,sonnet,haiku}-4) so real refs like "claude-opus-4-20250514"
    # match. The earlier bare "claude-4*" keys matched no real ref and silently
    # fell through to the 8_192 default — a 24x window under-budget.
    "claude-opus-4": 200_000,
    "claude-sonnet-4": 200_000,
    "claude-haiku-4": 200_000,
    # The codebase also uses the "claude-4.x-opus" naming (e.g. claude-4.7-opus, including the
    # bedrock "anthropic.claude-4.7-opus" form); keep a claude-4 fallback so that style resolves to
    # 200k too instead of dropping to the 8192 default. Listed after the specific claude-{opus,
    # sonnet,haiku}-4 keys so real Anthropic ids still match those first.
    "claude-4": 200_000,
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
