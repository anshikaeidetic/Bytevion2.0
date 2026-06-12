"""Fixes surfaced by the live value audit: thinking-history restoration for reasoning
providers, and the semantic-cache tail-agreement serve gate."""

from __future__ import annotations

from byte_api.native_adapters import _chat_payload
from byte_semantic_cache.engine import (
    _tail_agreement,
    lookup_semantic_response,
    record_semantic_response,
)


def _agentic_messages() -> list[dict]:
    return [
        {"role": "user", "content": "Investigate the failure."},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "run_tests", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "exit code 1"},
    ]


def test_reasoning_history_restored_for_thinking_provider() -> None:
    body = _chat_payload({"model_ref": "deepseek-v4-flash", "endpoint_url": "https://api.deepseek.com/v1", "messages": _agentic_messages()})
    assistant = [m for m in body["messages"] if m.get("role") == "assistant"]
    assert assistant and all("reasoning_content" in m for m in assistant)


def test_reasoning_history_passthrough_when_client_sent_it() -> None:
    messages = _agentic_messages()
    messages[1]["reasoning_content"] = "prior thought"
    body = _chat_payload({"model_ref": "deepseek-v4-flash", "endpoint_url": "https://api.deepseek.com/v1", "messages": messages})
    assistant = [m for m in body["messages"] if m.get("role") == "assistant"]
    assert assistant[0]["reasoning_content"] == "prior thought"


def test_reasoning_history_untouched_for_other_providers() -> None:
    body = _chat_payload({"model_ref": "gpt-5.1", "endpoint_url": "https://api.openai.com/v1", "messages": _agentic_messages()})
    assistant = [m for m in body["messages"] if m.get("role") == "assistant"]
    assert assistant and all("reasoning_content" not in m for m in assistant)


def test_tail_agreement_separates_shared_prefix_questions() -> None:
    prefix = " ".join(f"record {i}: status=ok amount={i}" for i in range(300))
    a = prefix + " Question: which record has status FAILED, and what is its amount?"
    b = prefix + " Question: what is the amount of record 250? Number only."
    assert _tail_agreement(a, b) < 0.5
    assert _tail_agreement(a, a) == 1.0


def test_semantic_cache_refuses_shared_prefix_different_question() -> None:
    prefix = " ".join(f"row {i}: value={i * 3} state=ok" for i in range(300))
    stored = prefix + " Question: which row failed and why? Explain."
    query = prefix + " Question: what is the value of row 250? Number only."
    record_semantic_response(org_id=991, alias="tail-gate", prompt=stored, content="row 900 failed", prompt_tokens=900, completion_tokens=12)
    assert lookup_semantic_response(org_id=991, alias="tail-gate", prompt=stored) is not None
    assert lookup_semantic_response(org_id=991, alias="tail-gate", prompt=query) is None


def test_semantic_cache_still_serves_paraphrased_question() -> None:
    stored = "Summarize in one sentence why content-addressed caching avoids recomputation of identical work units."
    query = "Summarize in one sentence why content-addressed caching avoids recomputation of identical work items."
    record_semantic_response(org_id=992, alias="tail-gate", prompt=stored, content="because identical inputs hash identically", prompt_tokens=30, completion_tokens=10)
    assert lookup_semantic_response(org_id=992, alias="tail-gate", prompt=query) is not None
