from __future__ import annotations

from byte_api.provider_capabilities import (
    capabilities_for,
    filter_candidates_by_capability,
    is_non_chat_model,
    prompt_cache_control,
    requires_vision,
)
from byte_api.schemas import ChatRequest


def _chat_request() -> ChatRequest:
    return ChatRequest(model="auto", messages=[{"role": "user", "content": "hello"}])


def test_non_chat_model_ids_are_detected() -> None:
    for ref in ("gpt-realtime-whisper", "whisper-1", "tts-1", "text-embedding-3-large",
                "dall-e-3", "gpt-image-1", "omni-moderation-latest"):
        assert is_non_chat_model(ref), ref
    for ref in ("gpt-4o", "gpt-4o-mini", "o3", "o3-mini", "claude-sonnet-4-6", "gemini-2.5-pro"):
        assert not is_non_chat_model(ref), ref


def test_auto_pool_drops_non_chat_models() -> None:
    # issue #4: a chat request must never be routed to a non-chat model (404).
    candidates = [
        {"model_ref": "gpt-4o", "adapter_profile": "byte_compatible"},
        {"model_ref": "gpt-realtime-whisper", "adapter_profile": "byte_compatible"},
        {"model_ref": "gpt-4o-mini", "adapter_profile": "byte_compatible"},
    ]
    kept = {c["model_ref"] for c in filter_candidates_by_capability(candidates, _chat_request())}
    assert "gpt-realtime-whisper" not in kept
    assert kept == {"gpt-4o", "gpt-4o-mini"}


def test_all_non_chat_pool_falls_back_to_original() -> None:
    # If every candidate is non-chat (config error), keep the list rather than returning nothing,
    # so the upstream error surfaces instead of an empty selection.
    candidates = [{"model_ref": "whisper-1", "adapter_profile": "byte_compatible"}]
    assert filter_candidates_by_capability(candidates, _chat_request()) == candidates


def test_capabilities_window_overridden_by_tokenizer_authority() -> None:
    # byte_tokenizer._MODEL_WINDOWS is the single source of truth for context windows;
    # the static table previously drifted (gpt-3.5 16,000 vs 16,385, gemini-1.5-pro 1M vs 2M).
    from byte_api.provider_capabilities import capabilities_for

    assert capabilities_for(None, "gpt-3.5-turbo").max_context_tokens == 16_385
    assert capabilities_for("byte_generative", "gemini-1.5-pro-002").max_context_tokens == 2_000_000
    assert capabilities_for(None, "deepseek-chat").max_context_tokens == 131_072
    # Unknown families keep the permissive ceiling so they are never filtered out.
    assert capabilities_for(None, "totally-unknown-model").max_context_tokens == 2_000_000


def test_prompt_cache_controls_are_limited_to_supported_native_dialects() -> None:
    assert prompt_cache_control(
        "byte_messages", "claude-sonnet-4-6", "https://api.anthropic.com"
    ) == "messages"
    for endpoint in ("https://api.openai.com/v1", "https://api.mistral.ai/v1"):
        assert prompt_cache_control("byte_compatible", "model", endpoint) == "key"
    assert (
        prompt_cache_control("byte_compatible", "grok-4.5", "https://api.x.ai/v1")
        == "header"
    )
    assert (
        prompt_cache_control(
            "byte_compatible", "deepseek-chat", "https://api.deepseek.com/v1"
        )
        == "none"
    )


def test_native_cache_controls_cover_bedrock_azure_and_empty_models() -> None:
    assert prompt_cache_control("byte_bedrock", "nova-pro", "") == "bedrock"
    assert (
        prompt_cache_control(
            "byte_azure", "deployment-a", "https://example.openai.azure.com"
        )
        == "key"
    )
    assert (
        prompt_cache_control("byte_azure", "", "https://example.openai.azure.com")
        == "none"
    )


def test_profile_mismatch_falls_through_without_claiming_capabilities() -> None:
    capability = capabilities_for("byte_compatible", "claude-sonnet-4")
    assert capability.prompt_caching is False
    assert capability.max_context_tokens == 200_000


def test_vision_and_context_filters_keep_only_compatible_candidates() -> None:
    request = _chat_request()
    object.__setattr__(request.messages[0], "_byte_images", ["image"])
    assert requires_vision(request) is True
    candidates = [
        {"model_ref": "o3-mini", "adapter_profile": "byte_compatible"},
        {"model_ref": "gpt-4o", "adapter_profile": "byte_compatible"},
    ]
    assert filter_candidates_by_capability(candidates, request) == [candidates[1]]

    long_request = ChatRequest(
        model="auto",
        messages=[{"role": "user", "content": "x" * 40_000}],
    )
    context_candidates = [
        {"model_ref": "command", "adapter_profile": "byte_cohere"},
        {"model_ref": "unknown-large", "adapter_profile": "byte_compatible"},
    ]
    assert filter_candidates_by_capability(context_candidates, long_request) == [
        context_candidates[1]
    ]
