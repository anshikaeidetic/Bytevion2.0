"""Byte Reliability Engine wiring: an agentic transcript that overflows the model window is
fitted to size (sink + recent + salient kept, crushed middle dropped) so the provider never
sees an over-window request; healthy requests and the org opt-out pass through verbatim."""

from __future__ import annotations

from byte_api import services
from byte_api.byte_tokenizer import count_tokens, effective_window

_ADAPTER = "byte_compatible"


def _agentic_overflow_payload(model_ref: str) -> tuple[dict, list[dict]]:
    window = effective_window(model_ref, max_tokens_reserved=0)
    big = "data row with assorted tokens " * 600
    messages: list[dict] = [{"role": "system", "content": "You are a coding agent."}]
    turn = 1
    # Build the overflow on the SAME counting basis the preflight uses (the payload's
    # byte_compatible adapter -> tiktoken), or the synthetic transcript that overflows the
    # heuristic estimator can still sit under the tiktoken budget the engine actually checks.
    while count_tokens(messages, model_ref=model_ref, adapter_profile=_ADAPTER) < window + 20_000:
        messages.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"c{turn}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]})
        messages.append({"role": "tool", "tool_call_id": f"c{turn}", "content": big})
        turn += 1
    messages.append({"role": "user", "content": "Final: which row failed? Answer exactly."})
    payload = {"model_ref": model_ref, "adapter_profile": "byte_compatible", "max_tokens": 1024, "messages": messages, "tools": [{"type": "function", "function": {"name": "read_file", "parameters": {}}}]}
    return payload, messages


def test_overflow_agentic_transcript_is_fitted() -> None:
    model_ref = "deepseek-v4-flash"
    payload, messages = _agentic_overflow_payload(model_ref)
    opt: dict = {"reliability_engine": True}
    before = count_tokens(messages, model_ref=model_ref, adapter_profile=_ADAPTER)
    fitted = services._apply_reliability_preflight(payload, messages, opt)
    # The fit must be WRITTEN BACK to the dispatch payload, not just returned — otherwise the
    # provider still receives the full transcript (the live-traffic regression).
    assert payload["messages"] is fitted
    assert count_tokens(payload["messages"], model_ref=model_ref, adapter_profile=_ADAPTER) <= count_tokens(messages, model_ref=model_ref, adapter_profile=_ADAPTER)
    budget = effective_window(model_ref, max_tokens_reserved=max(payload["max_tokens"], 1024) + services._WINDOW_HEADROOM_TOKENS)
    after = count_tokens(fitted, model_ref=model_ref, adapter_profile=_ADAPTER)
    metrics = opt["reliability_metrics"]
    assert metrics["status"] == "overflow_prevented"
    assert before > budget
    assert after <= budget
    assert len(fitted) < len(messages)
    # The opening (sink), the final user ask, and the system prompt survive.
    assert fitted[0] == messages[0]
    assert fitted[-1] == messages[-1]
    # Honest prevented figure = the tokens actually removed to fit, not the whole request.
    assert metrics["prevented_cost_tokens"] == before - after


def test_healthy_request_passes_through() -> None:
    model_ref = "deepseek-v4-flash"
    messages = [
        {"role": "system", "content": "agent"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "small result"},
        {"role": "user", "content": "answer"},
    ]
    opt: dict = {"reliability_engine": True}
    payload = {"model_ref": model_ref, "max_tokens": 256, "messages": messages, "tools": [{"type": "function", "function": {"name": "read_file", "parameters": {}}}]}
    out = services._apply_reliability_preflight(payload, messages, opt)
    assert out == messages
    assert opt["reliability_metrics"]["status"] == "no_overflow"


def test_org_opt_out_passes_through_even_on_overflow() -> None:
    model_ref = "deepseek-v4-flash"
    payload, messages = _agentic_overflow_payload(model_ref)
    opt: dict = {"reliability_engine": False}
    out = services._apply_reliability_preflight(payload, messages, opt)
    assert out == messages
    assert opt["reliability_metrics"]["status"] == "inactive"


def test_non_agentic_is_left_to_window_budget() -> None:
    model_ref = "deepseek-v4-flash"
    messages = [{"role": "user", "content": "plain chat, no tools"}]
    opt: dict = {"reliability_engine": True}
    out = services._apply_reliability_preflight({"model_ref": model_ref, "max_tokens": 256, "messages": messages}, messages, opt)
    assert out == messages
    assert opt["reliability_metrics"]["status"] == "inactive"
