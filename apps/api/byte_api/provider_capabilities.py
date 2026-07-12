from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any
from urllib.parse import urlsplit

from .byte_tokenizer import known_model_window
from .byte_utils import approx_tokens
from .schemas import ChatRequest

# ---------------------------------------------------------------------------
# Capability record
# ---------------------------------------------------------------------------

@dataclass(slots=True, frozen=True)
class ProviderCapability:
    vision: bool
    reasoning: bool
    prompt_caching: bool
    max_context_tokens: int


# Permissive default for unknown providers/models; never filter unknowns out.
_PERMISSIVE = ProviderCapability(
    vision=True,
    reasoning=True,
    prompt_caching=False,
    max_context_tokens=2_000_000,
)


# ---------------------------------------------------------------------------
# Per-model static table (adapter_profile, model_substring) -> overrides
# Only entries that differ meaningfully from permissive are listed.
# ---------------------------------------------------------------------------

# Entries: (lowered_fragment_in_model_ref, adapter_profile_or_None, capability)
# Matched in order; first hit wins.  None adapter_profile means any profile.
# NOTE on max_context_tokens: the values here are fallback documentation only;
# byte_tokenizer._MODEL_WINDOWS is the authoritative window table, and
# capabilities_for() overrides this field from it whenever the model family is
# known there, so the two tables cannot drift apart (they previously disagreed
# on gpt-3.5 16,000 vs 16,385 and gemini-1.5-pro 1M vs 2M).
_KNOWN: list[tuple[str, str | None, ProviderCapability]] = [
    # --- OpenAI / compatible -------------------------------------------------
    # o-series reasoning models: no vision (except o4-mini which has vision),
    # do support caching via prompt_cache_key.
    ("o3-mini",  None, ProviderCapability(vision=False, reasoning=True,  prompt_caching=True,  max_context_tokens=200_000)),
    ("o3",       None, ProviderCapability(vision=False, reasoning=True,  prompt_caching=True,  max_context_tokens=200_000)),
    ("o1-mini",  None, ProviderCapability(vision=False, reasoning=True,  prompt_caching=True,  max_context_tokens=128_000)),
    ("o1-preview", None, ProviderCapability(vision=False, reasoning=True, prompt_caching=True, max_context_tokens=128_000)),
    ("o1",       None, ProviderCapability(vision=False, reasoning=True,  prompt_caching=True,  max_context_tokens=200_000)),
    # o4 has vision
    ("o4",       None, ProviderCapability(vision=True,  reasoning=True,  prompt_caching=True,  max_context_tokens=200_000)),
    # gpt-4o family
    ("gpt-4o",   None, ProviderCapability(vision=True,  reasoning=False, prompt_caching=True,  max_context_tokens=128_000)),
    # gpt-4.1 (extended context)
    ("gpt-4.1",  None, ProviderCapability(vision=True,  reasoning=False, prompt_caching=True,  max_context_tokens=1_000_000)),
    # gpt-4-turbo / gpt-4-vision
    ("gpt-4-turbo",  None, ProviderCapability(vision=True,  reasoning=False, prompt_caching=False, max_context_tokens=128_000)),
    ("gpt-4-vision", None, ProviderCapability(vision=True,  reasoning=False, prompt_caching=False, max_context_tokens=128_000)),
    # gpt-3.5: no vision
    ("gpt-3.5",  None, ProviderCapability(vision=False, reasoning=False, prompt_caching=True,  max_context_tokens=16_000)),
    # gpt-5
    ("gpt-5",    None, ProviderCapability(vision=True,  reasoning=True,  prompt_caching=True,  max_context_tokens=1_000_000)),

    # --- Anthropic messages profile ------------------------------------------
    # claude-3.7 sonnet (extended thinking)
    ("claude-3-7",    "byte_messages", ProviderCapability(vision=True,  reasoning=True,  prompt_caching=True,  max_context_tokens=200_000)),
    ("claude-3.7",    "byte_messages", ProviderCapability(vision=True,  reasoning=True,  prompt_caching=True,  max_context_tokens=200_000)),
    # claude-4 family
    ("claude-opus-4", "byte_messages", ProviderCapability(vision=True,  reasoning=True,  prompt_caching=True,  max_context_tokens=200_000)),
    ("claude-sonnet-4","byte_messages",ProviderCapability(vision=True,  reasoning=True,  prompt_caching=True,  max_context_tokens=200_000)),
    ("claude-haiku-4", "byte_messages",ProviderCapability(vision=True,  reasoning=False, prompt_caching=True,  max_context_tokens=200_000)),
    # claude-3.5
    ("claude-3-5",    "byte_messages", ProviderCapability(vision=True,  reasoning=False, prompt_caching=True,  max_context_tokens=200_000)),
    ("claude-3.5",    "byte_messages", ProviderCapability(vision=True,  reasoning=False, prompt_caching=True,  max_context_tokens=200_000)),
    # claude-3 (original: haiku/sonnet/opus)
    ("claude-3",      "byte_messages", ProviderCapability(vision=True,  reasoning=False, prompt_caching=True,  max_context_tokens=200_000)),

    # --- Google generative profile -------------------------------------------
    ("gemini-2.5",    "byte_generative", ProviderCapability(vision=True,  reasoning=True,  prompt_caching=True,  max_context_tokens=1_000_000)),
    ("gemini-2.0",    "byte_generative", ProviderCapability(vision=True,  reasoning=False, prompt_caching=True,  max_context_tokens=1_000_000)),
    ("gemini-1.5",    "byte_generative", ProviderCapability(vision=True,  reasoning=False, prompt_caching=True,  max_context_tokens=1_000_000)),
    ("gemini-1.0",    "byte_generative", ProviderCapability(vision=True,  reasoning=False, prompt_caching=False, max_context_tokens=32_000)),

    # --- xAI grok ------------------------------------------------------------
    ("grok",     None, ProviderCapability(vision=True,  reasoning=False, prompt_caching=True,  max_context_tokens=131_072)),

    # --- Mistral -------------------------------------------------------------
    ("pixtral",       None, ProviderCapability(vision=True,  reasoning=False, prompt_caching=True,  max_context_tokens=131_072)),
    ("mistral-small-3", None, ProviderCapability(vision=True, reasoning=False, prompt_caching=True,  max_context_tokens=128_000)),
    ("mistral-medium-3", None, ProviderCapability(vision=True, reasoning=False, prompt_caching=True,  max_context_tokens=128_000)),
    ("mistral",       None, ProviderCapability(vision=False, reasoning=False, prompt_caching=True,  max_context_tokens=32_000)),

    # --- Cohere --------------------------------------------------------------
    ("command-r",     None, ProviderCapability(vision=False, reasoning=False, prompt_caching=False, max_context_tokens=128_000)),
    ("command",       None, ProviderCapability(vision=False, reasoning=False, prompt_caching=False, max_context_tokens=4_096)),

    # --- Groq-hosted llama ---------------------------------------------------
    ("llama-4",       None, ProviderCapability(vision=True,  reasoning=False, prompt_caching=False, max_context_tokens=128_000)),
    ("llama4",        None, ProviderCapability(vision=True,  reasoning=False, prompt_caching=False, max_context_tokens=128_000)),
    ("llama-3.2",     None, ProviderCapability(vision=True,  reasoning=False, prompt_caching=False, max_context_tokens=128_000)),
    ("llama3.2",      None, ProviderCapability(vision=True,  reasoning=False, prompt_caching=False, max_context_tokens=128_000)),
    ("llama-3",       None, ProviderCapability(vision=False, reasoning=False, prompt_caching=False, max_context_tokens=8_000)),
    ("llama3",        None, ProviderCapability(vision=False, reasoning=False, prompt_caching=False, max_context_tokens=8_000)),

    # --- Moonshot / Kimi -----------------------------------------------------
    ("kimi-vl",       None, ProviderCapability(vision=True,  reasoning=False, prompt_caching=False, max_context_tokens=128_000)),
    ("moonshot",      None, ProviderCapability(vision=False, reasoning=False, prompt_caching=True,  max_context_tokens=200_000)),

    # --- DeepSeek reasoning --------------------------------------------------
    # v3.1+ publishes a 128K window; byte_tokenizer is the authority and overrides anyway.
    ("deepseek-r",    "byte_reasoning", ProviderCapability(vision=False, reasoning=True,  prompt_caching=True,  max_context_tokens=131_072)),
    ("deepseek-v",    None,             ProviderCapability(vision=False, reasoning=False, prompt_caching=True,  max_context_tokens=131_072)),
    ("deepseek",      None,             ProviderCapability(vision=False, reasoning=False, prompt_caching=True,  max_context_tokens=131_072)),
]


# ---------------------------------------------------------------------------
# Provider cached-input price ratios
# ---------------------------------------------------------------------------

# What the provider charges for a CACHED input token, as a fraction of its regular
# input price. Fragment-matched against the model ref, longest fragment wins; models
# not listed fall back to BYTE_PROVIDER_CACHED_INPUT_PRICE_RATIO. Rates verified
# 2026-06 against public provider pricing (cached input / regular input):
# OpenAI gpt-5.x 10% / 4.1+o3/o4 25% / 4o+o1 50%; Anthropic 10%; Gemini 2.5+/3.x 10%
# (2.0 25%); DeepSeek v3.2-era 10%; xAI grok-3/4 25%, 4.2x 10%, 4.3 16%; Kimi k2 25%,
# k2.5/k2.6 ~16.7%; GLM 4.x 18.3% / 5 20%; MiniMax M2.x 10% / M3 20%; Nova 25%;
# Qwen 3.5+/3.7-Max 10%; Groq-hosted oss + llama hosts 50%.
_CACHED_INPUT_PRICE_RATIOS: dict[str, float] = {
    "gpt-5": 0.10,
    "gpt-4.1": 0.25,
    "gpt-4o": 0.50,
    "o1": 0.50,
    "o3": 0.25,
    "o4": 0.25,
    "codex": 0.25,
    "gpt-oss": 0.50,
    "claude": 0.10,
    "gemini-2.0": 0.25,
    "gemini": 0.10,
    "deepseek": 0.10,
    "grok-4.3": 0.16,
    "grok-4.2": 0.10,
    "grok": 0.25,
    "kimi-latest": 0.075,
    "kimi-k2.5": 0.167,
    "kimi-k2.6": 0.169,
    "kimi-k2-turbo": 0.13,
    "kimi": 0.25,
    "moonshot": 0.25,
    "glm-5": 0.20,
    "glm": 0.183,
    "minimax-m3": 0.20,
    "minimax": 0.10,
    "nova": 0.25,
    "qwen": 0.10,
    "llama": 0.50,
}


def cached_input_price_ratio(model_ref: str, adapter_profile: str | None = None, *, fallback: float = 0.5) -> float:
    """The provider's cached-input price as a fraction of its regular input price.

    Longest matching fragment wins so "gpt-4o" beats "o4" for gpt-4o refs; equal-length
    ties keep table order. Unknown models (and self-hosted refs the table cannot price)
    return ``fallback`` (the env-configured flat ratio)."""
    lowered = str(model_ref or "").lower()
    best: tuple[int, float] | None = None
    for fragment, ratio in _CACHED_INPUT_PRICE_RATIOS.items():
        if fragment in lowered and (best is None or len(fragment) > best[0]):
            best = (len(fragment), ratio)
    if best is None:
        return max(0.0, min(1.0, float(fallback)))
    return best[1]


def prompt_cache_control(
    adapter_profile: str | None,
    model_ref: str,
    endpoint_url: str,
) -> str:
    profile = str(adapter_profile or "").strip().lower()
    if profile == "byte_messages":
        return "messages"
    if profile in {"byte_generative", "byte_vertex"}:
        return "gemini"
    if profile == "byte_bedrock":
        return "bedrock"
    host = str(urlsplit(endpoint_url).hostname or "").lower()
    model = str(model_ref or "").lower()
    if host == "api.x.ai":
        return "header" if model else "none"
    key_control_hosts = {"api.openai.com", "api.mistral.ai"}
    if profile == "byte_azure" and host:
        return "key" if model else "none"
    if host in key_control_hosts:
        return "key" if model else "none"
    return "none"


def capabilities_for(adapter_profile: str | None, model_ref: str) -> ProviderCapability:
    """Return capability record for the given (adapter_profile, model_ref) pair.

    Unknown models fall back to the permissive default so they are never filtered out.
    Callers should treat the result as advisory; the only hard rule is:
    if a field is False the feature is definitively absent.
    """
    lowered = str(model_ref or "").lower()
    norm_profile = str(adapter_profile or "").strip().lower() or None
    for fragment, profile_match, cap in _KNOWN:
        if fragment not in lowered:
            continue
        if profile_match is not None and norm_profile != profile_match:
            continue
        return _with_authoritative_window(cap, model_ref)
    # Unknown models stay permissive so they are never incorrectly filtered.
    return _with_authoritative_window(_PERMISSIVE, model_ref)


def _with_authoritative_window(cap: ProviderCapability, model_ref: str) -> ProviderCapability:
    """Override the static max_context_tokens with the byte_tokenizer window.

    byte_tokenizer._MODEL_WINDOWS is the single source of truth for context windows;
    the static value in _KNOWN/_PERMISSIVE applies only when the family is unknown
    there (so unknown models keep the permissive 2M and are never filtered out)."""
    window = known_model_window(model_ref)
    if window is None or window == cap.max_context_tokens:
        return cap
    return replace(cap, max_context_tokens=window)


# ---------------------------------------------------------------------------
# Request inspection helpers
# ---------------------------------------------------------------------------

def requires_vision(request: ChatRequest) -> bool:
    """True when the request carries inline images that require vision support."""
    # Images arrive via two paths:
    # 1. Parsed from multimodal content parts (stashed on _byte_images by ByteMessage).
    # 2. Already staged in metadata["byte_vision_images"] by _apply_inline_vision.
    for msg in request.messages:
        if getattr(msg, "_byte_images", None):
            return True
    staged = list((request.metadata or {}).get("byte_vision_images") or [])
    return bool(staged)


def estimated_prompt_tokens(request: ChatRequest) -> int:
    """Rough token count for the request prompt (messages + tools + rag chunks)."""
    messages = [msg.model_dump() for msg in request.messages]
    msg_tokens = sum(
        approx_tokens(str(item.get("content") or "")) for item in messages
    )
    tool_tokens = (
        approx_tokens(__import__("json").dumps(request.tools, ensure_ascii=False, default=str))
        if request.tools
        else 0
    )
    meta = request.metadata or {}
    rag_chunks = meta.get("rag_chunks") or []
    rag_tokens = sum(approx_tokens(str(c.get("text") or "")) for c in rag_chunks if isinstance(c, dict))
    return max(0, msg_tokens + tool_tokens + rag_tokens)


# ---------------------------------------------------------------------------
# Candidate filtering
# ---------------------------------------------------------------------------

# Model-id markers for upstreams that only serve a non-chat endpoint (audio, embeddings, image,
# moderation, realtime). Chat surfaces reject these before provider transport. Conservative: an id
# that matches no marker is treated as chat-capable.
_NON_CHAT_MODEL_MARKERS = (
    "whisper", "tts", "text-to-speech", "transcrib", "realtime", "speech-",
    "embed", "moderation", "dall-e", "dalle", "gpt-image", "image-generation",
    "stable-diffusion", "sdxl", "flux-", "imagen", "sora", "rerank", "voyage",
)


def is_non_chat_model(model_ref: str) -> bool:
    """True when the model id clearly belongs to a non-chat endpoint.

    An id that matches no marker is kept as chat-capable.
    """
    ref = (model_ref or "").lower()
    return any(marker in ref for marker in _NON_CHAT_MODEL_MARKERS)


def filter_candidates_by_capability(
    candidates: list[dict[str, Any]],
    request: ChatRequest,
) -> list[dict[str, Any]]:
    """Drop candidates that are definitively incapable of serving *request*.

    Rules (conservative — unknown → capable):
    - vision: if request carries images, drop candidates whose known capability
      says vision=False.
    - context window: if estimated prompt tokens exceed a candidate's known
      max_context_tokens, drop it.

    If filtering would leave the list empty, return the original unfiltered list
    so the caller always has at least one option.
    """
    needs_vision = requires_vision(request)
    prompt_tokens = estimated_prompt_tokens(request) if candidates else 0

    filtered: list[dict[str, Any]] = []
    for candidate in candidates:
        model_ref = str(candidate.get("model_ref") or "")
        adapter_profile = str(candidate.get("adapter_profile") or "") or None
        if is_non_chat_model(model_ref):
            continue
        cap = capabilities_for(adapter_profile, model_ref)
        if needs_vision and not cap.vision:
            continue
        if prompt_tokens > 0 and cap.max_context_tokens < prompt_tokens:
            continue
        filtered.append(candidate)

    return filtered if filtered else candidates
