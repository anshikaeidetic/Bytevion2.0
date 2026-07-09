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
        try:
            encoder = tiktoken.get_encoding("cl100k_base")
        except Exception:
            _TIKTOKEN_IMPORT_FAILED = True
            return None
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
    # cl100k counts only OpenAI families. The byte_compatible profile hosts deepseek/qwen/
    # kimi/glm too, and cl100k inflates their counts - which used to trim transcripts early.
    if "gpt" in lowered or lowered.startswith(("o1", "o3", "o4")):
        encoder = _tiktoken_for(model_ref or "gpt-4")
        if encoder is not None:
            try:
                return len(encoder.encode(text))
            except Exception:
                pass
    return _approx_tokens(text)


# Conservative published context-window sizes for common models. Update as new
# models ship. Used for pre-call overflow detection; trimming kicks in well
# before the hard ceiling (see `effective_window`). This table is the single
# source of truth for context windows: provider_capabilities overrides its
# static `max_context_tokens` from here and the pricing catalog derives its
# `context_window` from here, so the three surfaces can no longer drift apart.
_MODEL_WINDOWS: dict[str, int] = {
    "gpt-3.5-turbo": 16_385,
    "gpt-4": 8_192,
    "gpt-4-turbo": 128_000,
    "gpt-4-vision": 128_000,
    "gpt-4o": 128_000,
    "gpt-4o-mini": 128_000,
    "gpt-4.1": 1_000_000,
    "gpt-5": 400_000,
    "o1": 200_000,
    "o1-mini": 128_000,
    "o1-preview": 128_000,
    "o3": 200_000,
    "o4": 200_000,
    "claude": 200_000,
    "claude-3-5-sonnet": 200_000,
    "claude-3-5-haiku": 200_000,
    "claude-3-opus": 200_000,
    "claude-3-sonnet": 200_000,
    "claude-3-haiku": 200_000,
    "claude-4": 200_000,
    "claude-4.5": 200_000,
    "claude-4.7": 200_000,
    "gemini-1.0": 32_000,
    "gemini-1.5": 1_000_000,
    "gemini-1.5-pro": 2_000_000,
    "gemini-1.5-flash": 1_000_000,
    "gemini-2.0": 1_000_000,
    "gemini-2.5-pro": 2_000_000,
    "gemini-2.5-flash": 1_000_000,
    "grok": 131_072,
    "pixtral": 131_072,
    "mistral": 32_000,
    "mistral-small-3": 128_000,
    "mistral-medium-3": 128_000,
    "command": 4_096,
    "command-r": 128_000,
    "llama-3": 8_000,
    "llama3": 8_000,
    "llama-3.2": 128_000,
    "llama3.2": 128_000,
    "llama-4": 128_000,
    "llama4": 128_000,
    "kimi-vl": 128_000,
    "kimi-k2.5": 262_144,
    "kimi-k2.6": 262_144,
    "kimi-k2": 131_072,
    "moonshot": 200_000,
    # DeepSeek v3.1+ runs a 128K window; the old 64_000 entry trimmed coding-harness
    # transcripts at HALF the real window (windows verified 2026-06 against the live catalog).
    "deepseek": 131_072,
    "deepseek-chat": 131_072,
    "deepseek-reasoner": 131_072,
    "gemini-3": 1_000_000,
    "grok-4": 256_000,
    "glm-5": 200_000,
    "glm-4.7": 200_000,
    "glm": 128_000,
    "minimax-m3": 512_000,
    "minimax": 196_608,
    "nova-2": 1_000_000,
    "nova": 300_000,
    "qwen3.7": 262_144,
    "qwen3.5": 262_144,
    "qwen": 131_072,
}


def known_model_window(model_ref: str) -> int | None:
    """The published input-context window when a known family fragment matches, else None.

    The LONGEST matching fragment wins, so a specific variant always beats its family
    prefix — insertion-order matching used to let the bare "gpt-4" entry shadow
    "gpt-4o"/"gpt-4.1"/"gpt-4-turbo" down to 8,192 tokens."""
    lowered = (model_ref or "").lower()
    best_len = -1
    best_window: int | None = None
    for fragment, window in _MODEL_WINDOWS.items():
        if fragment in lowered and len(fragment) > best_len:
            best_len = len(fragment)
            best_window = window
    return best_window


def model_window(model_ref: str) -> int:
    """Return the published input-context window in tokens. Returns 8192 as a
    conservative default when the model isn't recognized."""
    window = known_model_window(model_ref)
    return window if window is not None else 8_192


def effective_window(model_ref: str, *, max_tokens_reserved: int = 1024) -> int:
    """Window minus output-token reservation. The caller's `max_tokens` should
    fit; if `max_tokens` is unknown, the 1024-token default leaves headroom."""
    return max(1, model_window(model_ref) - max_tokens_reserved)


# Published MAXIMUM output (completion) token caps per model family. These are the hard ceilings
# the provider enforces on a single response; a `max_tokens` above the cap is rejected (or silently
# clamped) by the provider, so Byte clamps the outbound value down to the cap as a safety floor. This
# is the model's OUTPUT cap (distinct from the input-context window in `_MODEL_WINDOWS` above): e.g.
# gpt-4o has a 128k input window but a 16,384-token max output. Families without a documented, stable
# output cap (and any model we cannot positively identify) return None -> no clamp (today's behaviour).
# Order matters: longer, more specific prefixes (e.g. "gpt-4o-mini") are checked before their shorter
# parents (e.g. "gpt-4o") so the most specific family wins.
_MODEL_OUTPUT_CAPS: tuple[tuple[str, int], ...] = (
    ("gpt-4o-mini", 16_384),
    ("gpt-4o", 16_384),
    ("gpt-4.1", 32_768),
    ("gpt-4-turbo", 4_096),
    ("gpt-4", 8_192),
    ("gpt-3.5", 4_096),
    ("gpt-5", 128_000),
    ("o1", 100_000),
    ("o3", 100_000),
    ("o4", 100_000),
    # Anthropic Claude families: the 3.x line caps at 8,192 output tokens; the 4.x line at 64,000.
    ("claude-3-5-sonnet", 8_192),
    ("claude-3-5-haiku", 8_192),
    ("claude-3-opus", 4_096),
    ("claude-3-sonnet", 4_096),
    ("claude-3-haiku", 4_096),
    ("claude-4.7", 64_000),
    ("claude-4.5", 64_000),
    ("claude-4", 64_000),
    # Gemini families: 2.5 and 1.5 lines both cap a single response at 8,192 output tokens.
    ("gemini-2.5", 8_192),
    ("gemini-1.5", 8_192),
)


def model_output_cap(model_ref: str) -> int | None:
    """Return the published MAXIMUM output (completion) token cap for the model, or None when the
    model has no documented/stable output cap (then the caller applies no clamp -- never-worse).

    This is the per-response output ceiling the provider enforces, NOT the input-context window
    (`model_window`). The longest matching family prefix wins so a specific variant (gpt-4o-mini)
    is not shadowed by its parent (gpt-4o)."""
    lowered = (model_ref or "").lower()
    for prefix, cap in _MODEL_OUTPUT_CAPS:
        if prefix in lowered:
            return cap
    return None


__all__ = [
    "count_tokens",
    "effective_window",
    "known_model_window",
    "model_output_cap",
    "model_window",
]
