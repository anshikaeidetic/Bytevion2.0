from __future__ import annotations

from byte_api.provider_capabilities import filter_candidates_by_capability, is_non_chat_model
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
