from __future__ import annotations

from byte_token_economics.engine import (
    TokenEconomicsResult,
    compute_token_economics,
    inject_prediction,
    inject_prefill,
    token_economics_metrics,
)


def _messages(user_text: str) -> list[dict]:
    return [{"role": "user", "content": user_text}]


def _messages_with_system(system_text: str, user_text: str) -> list[dict]:
    return [
        {"role": "system", "content": system_text},
        {"role": "user", "content": user_text},
    ]


def _messages_with_history(turns: int) -> list[dict]:
    msgs: list[dict] = [{"role": "system", "content": "You are helpful."}]
    for i in range(turns):
        msgs.append({"role": "user", "content": f"Question {i}"})
        msgs.append({"role": "assistant", "content": f"def function_{i}():\n    return {i}\n" * 20})
    msgs.append({"role": "user", "content": "Fix the last function"})
    return msgs


def test_unsupported_when_no_capability() -> None:
    result = compute_token_economics(
        _messages("Hello"),
        capability={},
    )
    assert result.status == "unsupported"
    assert result.strategy == "none"


def test_prefill_for_anthropic_json() -> None:
    result = compute_token_economics(
        _messages("Return the result as JSON"),
        capability={"family": "messages", "supports_prediction": False},
        intent_class="short_answer",
    )
    assert result.status == "prefill_ready"
    assert result.strategy == "assistant_prefill"
    assert result.prefill_tokens > 0


def test_prefill_for_code_request() -> None:
    result = compute_token_economics(
        _messages("Write a Python function to sort a list"),
        capability={"family": "messages"},
        intent_class="code_edit",
    )
    assert result.status == "prefill_ready"
    assert result.strategy == "assistant_prefill"


def test_prediction_for_openai_with_history() -> None:
    msgs = _messages_with_history(3)
    result = compute_token_economics(
        msgs,
        capability={"family": "compatible", "supports_prediction": True},
        intent_class="code_edit",
    )
    assert result.status == "prediction_ready"
    assert result.strategy == "prediction_injection"
    assert result.predicted_tokens > 0


def test_prediction_no_source_without_history() -> None:
    result = compute_token_economics(
        _messages("Fix this bug"),
        capability={"family": "compatible", "supports_prediction": True},
        intent_class="code_edit",
    )
    assert result.status == "no_prediction_source"
    assert result.strategy == "none"


def test_protected_full_generation() -> None:
    result = compute_token_economics(
        _messages("Generate a complete file"),
        capability={"family": "messages"},
        intent_class="full_generation",
        preset="balanced",
    )
    assert result.status == "protected"


def test_full_generation_allowed_with_max_savings() -> None:
    result = compute_token_economics(
        _messages("Return JSON: {\"key\": \"value\"}"),
        capability={"family": "messages"},
        intent_class="full_generation",
        preset="max_savings",
    )
    assert result.status in ("prefill_ready", "no_eligible_format")


def test_inject_prefill_appends_assistant() -> None:
    msgs = _messages("Return JSON data")
    result = TokenEconomicsResult(
        status="prefill_ready",
        strategy="assistant_prefill",
        prefill_tokens=1,
        predicted_tokens=0,
        estimated_input_cost_ratio=0.2,
        estimated_output_cost_ratio=1.0,
        estimated_savings_pct=0.0,
    )
    injected = inject_prefill(msgs, result, "json")
    assert len(injected) == len(msgs) + 1
    assert injected[-1]["role"] == "assistant"
    assert injected[-1]["content"] == "{"


def test_inject_prefill_code_fence() -> None:
    msgs = _messages("Write a Python function")
    result = TokenEconomicsResult(
        status="prefill_ready",
        strategy="assistant_prefill",
        prefill_tokens=2,
        predicted_tokens=0,
        estimated_input_cost_ratio=0.2,
        estimated_output_cost_ratio=1.0,
        estimated_savings_pct=0.0,
    )
    injected = inject_prefill(msgs, result, "code")
    assert injected[-1]["role"] == "assistant"
    assert "```" in injected[-1]["content"]


def test_inject_prefill_noop_when_not_ready() -> None:
    msgs = _messages("Hello")
    result = TokenEconomicsResult(
        status="unsupported",
        strategy="none",
        prefill_tokens=0,
        predicted_tokens=0,
        estimated_input_cost_ratio=1.0,
        estimated_output_cost_ratio=1.0,
        estimated_savings_pct=0.0,
    )
    injected = inject_prefill(msgs, result, "json")
    assert injected == msgs


def test_inject_prediction_adds_payload() -> None:
    msgs = _messages_with_history(2)
    result = TokenEconomicsResult(
        status="prediction_ready",
        strategy="prediction_injection",
        prefill_tokens=0,
        predicted_tokens=100,
        estimated_input_cost_ratio=1.0,
        estimated_output_cost_ratio=0.0625,
        estimated_savings_pct=0.0,
    )
    payload = {"model_ref": "gpt-4.1", "messages": msgs}
    updated = inject_prediction(payload, result, msgs, "code_edit")
    assert "prediction" in updated
    assert updated["prediction"]["type"] == "content"


def test_inject_prediction_noop_when_not_ready() -> None:
    msgs = _messages("Hello")
    result = TokenEconomicsResult(
        status="unsupported",
        strategy="none",
        prefill_tokens=0,
        predicted_tokens=0,
        estimated_input_cost_ratio=1.0,
        estimated_output_cost_ratio=1.0,
        estimated_savings_pct=0.0,
    )
    payload = {"model_ref": "gpt-4.1", "messages": msgs}
    updated = inject_prediction(payload, result, msgs, "code_edit")
    assert "prediction" not in updated


def test_metrics_structure() -> None:
    result = TokenEconomicsResult(
        status="prefill_ready",
        strategy="assistant_prefill",
        prefill_tokens=5,
        predicted_tokens=0,
        estimated_input_cost_ratio=0.2,
        estimated_output_cost_ratio=1.0,
        estimated_savings_pct=0.0,
    )
    metrics = token_economics_metrics(result)
    assert metrics["status"] == "prefill_ready"
    assert metrics["strategy"] == "assistant_prefill"
    assert metrics["prefill_tokens"] == 5
    assert "estimated_input_cost_ratio" in metrics


def test_json_detection_in_system_prompt() -> None:
    msgs = _messages_with_system("Always respond with JSON", "What is 2+2?")
    result = compute_token_economics(
        msgs,
        capability={"family": "messages"},
        intent_class="short_answer",
    )
    assert result.status == "prefill_ready"


def test_response_format_flag_triggers_json() -> None:
    result = compute_token_economics(
        _messages("List items"),
        capability={"family": "messages"},
        intent_class="explanation",
        has_response_format=True,
    )
    assert result.status == "prefill_ready"
    assert result.strategy == "assistant_prefill"


def test_text_format_no_eligible() -> None:
    result = compute_token_economics(
        _messages("Tell me a story about a cat"),
        capability={"family": "messages"},
        intent_class="conversation",
    )
    assert result.status == "no_eligible_format"


def test_prediction_uses_largest_code_block() -> None:
    msgs = [
        {"role": "user", "content": "Fix this"},
        {"role": "assistant", "content": "```python\ndef old():\n    pass\n```\n\nSmall note.\n```python\ndef bigger_function():\n    x = 1\n    y = 2\n    return x + y\n```"},
        {"role": "user", "content": "Now update it"},
    ]
    result = compute_token_economics(
        msgs,
        capability={"family": "compatible", "supports_prediction": True},
        intent_class="code_edit",
    )
    assert result.status == "prediction_ready"
    assert result.predicted_tokens > 0


def test_prefill_cost_ratio() -> None:
    result = compute_token_economics(
        _messages("Return JSON"),
        capability={"family": "messages"},
        intent_class="short_answer",
    )
    assert result.estimated_input_cost_ratio < 1.0


def test_prediction_cost_ratio() -> None:
    msgs = _messages_with_history(2)
    result = compute_token_economics(
        msgs,
        capability={"family": "compatible", "supports_prediction": True},
        intent_class="code_edit",
    )
    if result.status == "prediction_ready":
        assert result.estimated_output_cost_ratio < 1.0


def test_prediction_skipped_when_response_format_present() -> None:
    # issue #5: OpenAI rejects prediction + response_format together, so skip prediction.
    result = compute_token_economics(
        _messages_with_history(3),
        capability={"family": "compatible", "supports_prediction": True},
        intent_class="code_edit",
        has_response_format=True,
    )
    assert result.status == "response_format_conflict"
    assert result.strategy == "none"
    assert result.predicted_tokens == 0


def test_inject_prediction_noop_when_payload_has_response_format() -> None:
    # issue #5: never inject prediction into a payload that already carries response_format.
    msgs = _messages_with_history(2)
    result = TokenEconomicsResult(
        status="prediction_ready",
        strategy="prediction_injection",
        prefill_tokens=0,
        predicted_tokens=100,
        estimated_input_cost_ratio=1.0,
        estimated_output_cost_ratio=0.0625,
        estimated_savings_pct=0.0,
    )
    payload = {"model_ref": "gpt-4.1", "messages": msgs, "response_format": {"type": "json_object"}}
    updated = inject_prediction(payload, result, msgs, "code_edit")
    assert "prediction" not in updated
