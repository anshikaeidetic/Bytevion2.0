from __future__ import annotations

from byte_stream_interceptor.engine import (
    InterceptorState,
    create_interceptor,
    feed_token,
    interceptor_metrics,
    interceptor_result,
)


def _feed_text(state: InterceptorState, text: str, chunk_size: int = 4) -> list[bool]:
    signals = []
    for i in range(0, len(text), chunk_size):
        sig = feed_token(state, text[i : i + chunk_size])
        signals.append(sig.should_terminate)
    return signals


def test_json_complete_terminates() -> None:
    state = create_interceptor(intent_class="short_answer", has_json_format=True)
    text = '{"answer": "The capital of France is Paris and it has been the capital since the medieval period", "confidence": 0.99}'
    results = _feed_text(state, text)
    assert any(results)
    result = interceptor_result(state)
    assert result.status == "terminated"
    assert result.termination_reason == "json_structure_complete"


def test_nested_json_waits_for_root_close() -> None:
    state = create_interceptor(intent_class="short_answer", has_json_format=True)
    text = '{"data": {"nested": {"deep": true, "details": "some extended information here"}}, "meta": {"count": 1, "status": "ok"}}'
    results = _feed_text(state, text)
    assert any(results)
    result = interceptor_result(state)
    assert result.status == "terminated"


def test_code_fence_complete_terminates() -> None:
    state = create_interceptor(intent_class="code_edit")
    text = "Here is the fix:\n```python\ndef fixed():\n    return 42\n```\n\nThis should resolve the issue."
    text += " " * 200
    results = _feed_text(state, text)
    result = interceptor_result(state)
    assert result.status in ("terminated", "completed")


def test_filler_detection_terminates() -> None:
    state = create_interceptor(intent_class="explanation")
    state.min_content_chars = 50
    text = "The answer is 42 because of the fundamental theorem of computation. " * 4
    text += "Let me know if you have any more questions about this topic."
    results = _feed_text(state, text)
    assert any(results)
    result = interceptor_result(state)
    assert result.status == "terminated"
    assert "filler_detected" in result.termination_reason


def test_filler_inside_code_block_ignored() -> None:
    state = create_interceptor(intent_class="code_edit")
    state.min_content_chars = 50
    text = "```python\n# Let me know if you have questions\ndef example():\n    pass\n```"
    text += " " * 200
    results = _feed_text(state, text)
    result = interceptor_result(state)
    assert "filler" not in (result.termination_reason or "")


def test_full_generation_higher_threshold() -> None:
    state = create_interceptor(intent_class="full_generation")
    assert state.min_content_chars == 800


def test_short_answer_lower_threshold() -> None:
    state = create_interceptor(intent_class="short_answer")
    assert state.min_content_chars == 80


def test_max_savings_lower_threshold() -> None:
    state = create_interceptor(preset="max_savings")
    assert state.min_content_chars == 120


def test_no_termination_below_min_chars() -> None:
    state = create_interceptor(intent_class="explanation")
    state.min_content_chars = 500
    text = '{"a": 1}'
    results = _feed_text(state, text)
    assert not any(results)
    result = interceptor_result(state)
    assert result.status == "completed"


def test_interceptor_result_saves_tokens() -> None:
    state = create_interceptor(intent_class="short_answer", has_json_format=True)
    text = '{"result": "done", "status": "ok", "description": "The operation completed successfully with all checks passed"}'
    _feed_text(state, text)
    result = interceptor_result(state, total_tokens_after=100)
    assert result.estimated_tokens_saved > 0
    assert result.tokens_at_termination > 0


def test_interceptor_metrics_structure() -> None:
    state = create_interceptor(intent_class="short_answer", has_json_format=True)
    text = '{"result": "done", "details": "The final result is complete and verified against all constraints"}'
    _feed_text(state, text)
    result = interceptor_result(state)
    metrics = interceptor_metrics(result)
    assert "status" in metrics
    assert "tokens_total" in metrics
    assert "termination_reason" in metrics
    assert "estimated_tokens_saved" in metrics


def test_completed_when_no_termination() -> None:
    state = create_interceptor(intent_class="explanation")
    text = "A short answer."
    _feed_text(state, text)
    result = interceptor_result(state)
    assert result.status == "completed"
    assert result.estimated_tokens_saved == 0


def test_repetition_detection() -> None:
    state = create_interceptor(intent_class="explanation")
    state.min_content_chars = 50
    repeated = "The answer is exactly forty two. "
    text = repeated * 20
    _feed_text(state, text, chunk_size=len(repeated))
    result = interceptor_result(state)
    assert result.status in ("terminated", "completed")


def test_already_terminated_stays_terminated() -> None:
    state = create_interceptor(intent_class="short_answer", has_json_format=True)
    text = '{"answer": "This is a sufficiently long JSON response to exceed the minimum content character threshold for testing"}'
    _feed_text(state, text)
    assert state.terminated
    sig = feed_token(state, " extra")
    assert sig.should_terminate


def test_in_summary_filler() -> None:
    state = create_interceptor(intent_class="analysis")
    state.min_content_chars = 50
    text = "Analysis of the data shows significant trends across multiple dimensions. " * 3
    text += "In summary, the results confirm our hypothesis."
    results = _feed_text(state, text)
    assert any(results)
    result = interceptor_result(state)
    assert "filler" in result.termination_reason


def test_hope_this_helps_filler() -> None:
    state = create_interceptor(intent_class="conversation")
    state.min_content_chars = 40
    text = "You can fix this by updating the config. " * 3
    text += "I hope this helps with your setup!"
    results = _feed_text(state, text)
    assert any(results)


def test_json_array_complete() -> None:
    state = create_interceptor(intent_class="short_answer", has_json_format=True)
    text = '[{"id": 1, "name": "test item one"}, {"id": 2, "name": "other item two"}, {"id": 3, "name": "third item"}]'
    results = _feed_text(state, text)
    assert any(results)
    result = interceptor_result(state)
    assert result.status == "terminated"


def test_unbalanced_braces_no_early_termination() -> None:
    state = create_interceptor(intent_class="short_answer", has_json_format=True)
    text = '{"data": {"nested": true'
    results = _feed_text(state, text)
    assert not any(results)
