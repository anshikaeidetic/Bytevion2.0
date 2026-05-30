from __future__ import annotations

import asyncio
from typing import Any

from byte_api import byte_skeleton as bs


# ---------------------------------------------------------------------------
# Fake completion result + completion function (no real provider calls).
# ---------------------------------------------------------------------------
class FakeResult:
    def __init__(self, content: str, usage: dict[str, Any] | None = None) -> None:
        self.content = content
        self.usage = usage if usage is not None else {}


def _complete_fn(content: str, usage: dict[str, Any] | None = None):
    captured: dict[str, Any] = {}

    async def _fn(payload: dict[str, Any], timeout: float) -> FakeResult:
        captured["payload"] = payload
        captured["timeout"] = timeout
        return FakeResult(content, usage)

    _fn.captured = captured  # type: ignore[attr-defined]
    return _fn


def _sequenced_fn(results: list[FakeResult]):
    """Return a fresh FakeResult per call, in order. Raises if exhausted."""
    calls: list[dict[str, Any]] = []

    async def _fn(payload: dict[str, Any], timeout: float) -> FakeResult:
        calls.append({"payload": payload, "timeout": timeout})
        return results[len(calls) - 1]

    _fn.calls = calls  # type: ignore[attr-defined]
    return _fn


def _raising_fn(exc: Exception):
    async def _fn(payload: dict[str, Any], timeout: float) -> FakeResult:
        raise exc

    return _fn


# ---------------------------------------------------------------------------
# SkeletonPolicy.for_request
# ---------------------------------------------------------------------------
def test_policy_streaming_disabled() -> None:
    policy = bs.SkeletonPolicy.for_request(
        intent_class="full_generation", preset="balanced", is_stream=True, prompt_tokens=500, estimated_output=2000
    )
    assert policy.enabled is False
    assert policy.reason == "streaming"


def test_policy_reliability_first_disabled() -> None:
    policy = bs.SkeletonPolicy.for_request(
        intent_class="full_generation", preset="reliability_first", is_stream=False, prompt_tokens=500, estimated_output=2000
    )
    assert policy.enabled is False
    assert policy.reason == "reliability_first"


def test_policy_intent_not_eligible() -> None:
    policy = bs.SkeletonPolicy.for_request(
        intent_class="chat", preset="balanced", is_stream=False, prompt_tokens=500, estimated_output=2000
    )
    assert policy.enabled is False
    assert policy.reason == "intent_chat"


def test_policy_output_too_short() -> None:
    policy = bs.SkeletonPolicy.for_request(
        intent_class="analysis", preset="balanced", is_stream=False, prompt_tokens=500, estimated_output=999
    )
    assert policy.enabled is False
    assert policy.reason == "output_too_short"


def test_policy_enabled() -> None:
    policy = bs.SkeletonPolicy.for_request(
        intent_class="full_generation", preset="balanced", is_stream=False, prompt_tokens=500, estimated_output=1500
    )
    assert policy.enabled is True
    assert policy.reason == ""
    assert policy.as_dict() == {"enabled": True, "reason": ""}


def test_policy_as_dict_disabled() -> None:
    policy = bs.SkeletonPolicy(False, "streaming")
    assert policy.as_dict() == {"enabled": False, "reason": "streaming"}


# ---------------------------------------------------------------------------
# _parse_skeleton
# ---------------------------------------------------------------------------
def test_parse_skeleton_strips_numbering_and_caps() -> None:
    text = "1. Intro\n2) Body\n3. Conclusion\n"
    assert bs._parse_skeleton(text) == ["Intro", "Body", "Conclusion"]


def test_parse_skeleton_drops_blank_and_overlong_lines() -> None:
    long_line = "x" * 250
    text = f"1. Keep\n\n   \n2. {long_line}"
    # Blank lines and lines >= 200 chars after cleaning are dropped.
    assert bs._parse_skeleton(text) == ["Keep"]


def test_parse_skeleton_empty_returns_empty() -> None:
    assert bs._parse_skeleton("   \n  \n") == []


def test_parse_skeleton_caps_at_twelve() -> None:
    text = "\n".join(f"{i}. Section {i}" for i in range(1, 20))
    parsed = bs._parse_skeleton(text)
    assert len(parsed) == 12
    assert parsed[0] == "Section 1"


# ---------------------------------------------------------------------------
# _section_prompt
# ---------------------------------------------------------------------------
def test_section_prompt_contains_index_and_original() -> None:
    prompt = bs._section_prompt("What is X?", "Overview", 0, 3)
    assert "Write section 1/3" in prompt
    assert "Overview" in prompt
    assert "What is X?" in prompt
    assert "Do not include the section heading." in prompt


# ---------------------------------------------------------------------------
# generate_skeleton
# ---------------------------------------------------------------------------
def test_generate_skeleton_builds_payload_and_parses() -> None:
    fn = _complete_fn("1. Alpha\n2. Beta")
    base_messages = [{"role": "user", "content": "hi"}]
    payload = {"model": "m", "temperature": 0.9, "max_tokens": 4000}
    sections = asyncio.run(bs.generate_skeleton("orig prompt", base_messages, payload, fn, timeout=12.0))
    assert sections == ["Alpha", "Beta"]
    captured = fn.captured  # type: ignore[attr-defined]
    assert captured["timeout"] == 12.0
    sent = captured["payload"]
    # Skeleton payload overrides max_tokens/temperature/stream and appends the skeleton prompt.
    assert sent["max_tokens"] == 256
    assert sent["temperature"] == 0.3
    assert sent["stream"] is False
    assert sent["messages"][-1]["content"] == bs._SKELETON_PROMPT
    assert sent["messages"][0] == {"role": "user", "content": "hi"}


# ---------------------------------------------------------------------------
# generate_sections
# ---------------------------------------------------------------------------
def test_generate_sections_all_complete() -> None:
    results = [
        FakeResult("content one", {"prompt_tokens": 10, "completion_tokens": 20}),
        FakeResult("content two", {"input_tokens": 5, "output_tokens": 7}),
    ]
    fn = _sequenced_fn(results)
    out = asyncio.run(
        bs.generate_sections("orig", ["Sec A", "Sec B"], {"model": "m"}, fn, max_tokens_per_section=600, timeout=20.0)
    )
    assert len(out) == 2
    headings = {row[0] for row in out}
    assert headings == {"Sec A", "Sec B"}
    # Each section payload carries the per-section prompt and the overridden max_tokens.
    for call in fn.calls:  # type: ignore[attr-defined]
        assert call["payload"]["max_tokens"] == 600
        assert call["payload"]["stream"] is False
        assert call["timeout"] == 20.0


def test_generate_sections_partial_failure_returns_empty() -> None:
    # One section raises -> gather returns an exception -> completed != requested -> [].
    calls = {"n": 0}

    async def _fn(payload: dict[str, Any], timeout: float) -> FakeResult:
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("boom")
        return FakeResult("ok", {"prompt_tokens": 1, "completion_tokens": 1})

    out = asyncio.run(bs.generate_sections("orig", ["A", "B", "C"], {"model": "m"}, _fn))
    assert out == []


def test_generate_sections_empty_section_list() -> None:
    out = asyncio.run(bs.generate_sections("orig", [], {"model": "m"}, _raising_fn(RuntimeError("never"))))
    assert out == []


# ---------------------------------------------------------------------------
# assemble_response
# ---------------------------------------------------------------------------
def test_assemble_response_merges_headings_and_usage() -> None:
    sections = [
        ("Heading A", "  body a  ", {"prompt_tokens": 10, "completion_tokens": 20}),
        ("Heading B", "body b", {"input_tokens": 3, "output_tokens": 4}),
    ]
    text, usage = bs.assemble_response(sections)
    assert "## Heading A" in text
    assert "body a" in text
    assert "## Heading B" in text
    assert text.index("Heading A") < text.index("Heading B")
    assert usage["prompt_tokens"] == 13
    assert usage["completion_tokens"] == 24
    assert usage["tokens_in"] == 13
    assert usage["tokens_out"] == 24
    assert usage["finish_reason"] == "stop"


def test_assemble_response_empty() -> None:
    text, usage = bs.assemble_response([])
    assert text == ""
    assert usage["prompt_tokens"] == 0
    assert usage["completion_tokens"] == 0


# ---------------------------------------------------------------------------
# estimated_output_tokens
# ---------------------------------------------------------------------------
def test_estimated_output_full_generation_default() -> None:
    # prompt_tokens * 1.5 clamped into [800, 4096]; preset != max_savings keeps base.
    assert bs.estimated_output_tokens("full_generation", 1000, "balanced") == 1500


def test_estimated_output_full_generation_max_savings_scaled() -> None:
    assert bs.estimated_output_tokens("full_generation", 1000, "max_savings") == int(1500 * 0.6)


def test_estimated_output_full_generation_floor() -> None:
    assert bs.estimated_output_tokens("full_generation", 100, "balanced") == 800


def test_estimated_output_full_generation_ceiling() -> None:
    assert bs.estimated_output_tokens("full_generation", 10_000, "balanced") == 4096


def test_estimated_output_analysis() -> None:
    assert bs.estimated_output_tokens("analysis", 1000, "balanced") == 800
    assert bs.estimated_output_tokens("analysis", 100, "balanced") == 600


def test_estimated_output_other_intent() -> None:
    assert bs.estimated_output_tokens("chat", 1000, "balanced") == 500
    assert bs.estimated_output_tokens("chat", 100, "balanced") == 200
    assert bs.estimated_output_tokens("chat", 10_000, "balanced") == 1024
