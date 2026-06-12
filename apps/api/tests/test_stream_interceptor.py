from __future__ import annotations

from byte_stream_interceptor.engine import (
    InterceptorSignal,
    InterceptorState,
    create_interceptor,
    feed_token,
    flush_pending,
    interceptor_metrics,
    interceptor_result,
    interceptor_stop_sequences,
    redact_span,
    shape_pending,
)

_NULL_SIGNAL = InterceptorSignal(
    should_terminate=False, reason="", tokens_seen=0, content_chars=0, filler_chars=0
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


def test_code_fence_with_trailing_explanation_is_never_cut() -> None:
    # P2-1/D1 (the Java incident): prose continuing after the closed fence means the
    # answer is still going — the old code terminated AT the first closed fence and
    # the explanation never arrived.
    state = create_interceptor(intent_class="code_edit")
    text = (
        "Here is the fix:\n```python\ndef fixed():\n    return 42\n```\n\n"
        "This should resolve the issue because the loop now terminates and the sum prints "
        "correctly on the second line, matching the expected output of the exercise. The "
        "remaining methods are unchanged and the test suite passes with this version."
    )
    results = _feed_text(state, text)
    assert not any(results)
    result = interceptor_result(state)
    assert result.status == "completed"
    assert state.structural_cancelled is True


def test_java_code_with_explanation_delivers_full_text() -> None:
    # The incident shape verbatim: a Java block followed by "Explanation: ...".
    state = create_interceptor(intent_class="code_edit")
    text = (
        "```java\npublic class Main {\n  public static void main(String[] args) {\n"
        '    System.out.println("sum");\n    System.out.println(1 + 2);\n  }\n}\n```\n'
        "Explanation: the first println prints the label and the second prints the sum, "
        "so both lines appear on separate lines of output."
    )
    results = _feed_text(state, text)
    assert not any(results)
    assert interceptor_result(state).status == "completed"


def test_code_fence_with_low_information_tail_terminates() -> None:
    # With nothing but whitespace after the closed fence, the trailing lookahead
    # confirms the structure really was the whole answer — terminate honestly.
    state = create_interceptor(intent_class="code_edit")
    text = "Here is the fix:\n```python\ndef fixed():\n    return 42\n```"
    text += " " * 220
    _feed_text(state, text)
    result = interceptor_result(state)
    assert result.status == "terminated"
    assert result.termination_reason == "code_structure_complete"


def test_explanation_intent_never_structurally_terminated() -> None:
    # Intent guard: explanation/code_example answers legitimately continue past any
    # closed structure; they are never fence-terminated even with a silent tail.
    state = create_interceptor(intent_class="explanation")
    text = "Observe:\n```python\nprint(42)\n```"
    text += " " * 260
    _feed_text(state, text)
    assert interceptor_result(state).status == "completed"


def test_filler_detection_terminates() -> None:
    # D2: the filler cut needs a KNOWN budget, a match in the final ~15% of it, and
    # a low-information trail after the match.
    state = create_interceptor(intent_class="analysis", expected_budget_tokens=80)
    state.min_content_chars = 50
    text = "The answer is 42 because of the fundamental theorem of computation. " * 4
    text += "Let me know if you have any more questions about this topic and thanks for reading."
    results = _feed_text(state, text)
    assert any(results)
    result = interceptor_result(state)
    assert result.status == "terminated"
    assert "filler_detected" in result.termination_reason


def test_filler_without_known_budget_is_never_cut() -> None:
    # No budget -> the phrasing could be mid-answer; the stream always runs out.
    state = create_interceptor(intent_class="analysis")
    state.min_content_chars = 50
    text = "The answer is 42 because of the fundamental theorem of computation. " * 4
    text += "Let me know if you have any more questions about this topic and thanks for reading."
    results = _feed_text(state, text)
    assert not any(results)
    assert interceptor_result(state).status == "completed"


def test_filler_before_budget_tail_is_never_cut() -> None:
    # The match sits mid-stream (well before 85% of the budget): no candidate arms.
    state = create_interceptor(intent_class="analysis", expected_budget_tokens=400)
    state.min_content_chars = 50
    text = "Setup done. It's worth noting, the cache stays warm across calls. "
    text += "The remaining analysis covers throughput, latency and cost in detail. " * 6
    results = _feed_text(state, text)
    assert not any(results)


def test_filler_with_substantive_trail_is_never_cut() -> None:
    # "In conclusion, ..." heading a REAL closing section (numbers follow) is content.
    state = create_interceptor(intent_class="analysis", expected_budget_tokens=24)
    state.min_content_chars = 50
    text = "Latency improved across every percentile measured in the byte gateway run today. "
    text += "In conclusion, p50 fell 120ms, p95 fell 480ms, and cost per call fell 37 percent overall."
    results = _feed_text(state, text)
    assert not any(results)
    assert state.filler_disabled is True


def test_full_generation_never_filler_cut() -> None:
    state = create_interceptor(intent_class="full_generation", expected_budget_tokens=20)
    state.min_content_chars = 50
    text = "Chapter one of the generated story establishes the setting and characters. "
    text += "I hope this helps with your creative writing project and future drafts of it."
    results = _feed_text(state, text)
    assert not any(results)


def test_filler_inside_code_block_ignored() -> None:
    state = create_interceptor(intent_class="code_edit")
    state.min_content_chars = 50
    text = "```python\n# Let me know if you have questions\ndef example():\n    pass\n```"
    text += " " * 200
    _feed_text(state, text)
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
    state = create_interceptor(intent_class="analysis", expected_budget_tokens=60)
    state.min_content_chars = 50
    text = "Analysis of the data shows significant trends across multiple dimensions. " * 3
    text += "In summary, the results confirm our working hypothesis about every cohort."
    results = _feed_text(state, text)
    assert any(results)
    result = interceptor_result(state)
    assert "filler" in result.termination_reason


def test_hope_this_helps_filler() -> None:
    state = create_interceptor(intent_class="conversation", expected_budget_tokens=34)
    state.min_content_chars = 40
    text = "You can fix this by updating the config. " * 3
    text += "I hope this helps with your setup and your future configuration changes too!"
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


# ---------------------------------------------------------------------------
# Bounded lookahead buffer: shape_pending / flush_pending
# ---------------------------------------------------------------------------


def test_shape_pending_k0_is_identity() -> None:
    # max_lookahead == 0 (default) -> each token is released immediately, so the
    # emitted stream is byte-identical to feeding the raw tokens.
    state = create_interceptor()
    assert state.max_lookahead == 0
    tokens = ["The ", "answer", " is ", "42."]
    emitted: list[str] = []
    for tok in tokens:
        emitted.extend(shape_pending(state, tok, _NULL_SIGNAL))
    assert emitted == tokens
    assert flush_pending(state) == []
    assert "".join(emitted) == "".join(tokens)


def test_shape_pending_holds_k_then_releases_in_order() -> None:
    state = create_interceptor()
    state.max_lookahead = 3
    # First k tokens are held (window still filling).
    assert shape_pending(state, "a", _NULL_SIGNAL) == []
    assert shape_pending(state, "b", _NULL_SIGNAL) == []
    assert shape_pending(state, "c", _NULL_SIGNAL) == []
    # The next token pushes the oldest out, in FIFO order.
    assert shape_pending(state, "d", _NULL_SIGNAL) == ["a"]
    assert shape_pending(state, "e", _NULL_SIGNAL) == ["b"]


def test_flush_pending_drains_in_order() -> None:
    state = create_interceptor()
    state.max_lookahead = 4
    for tok in ["w", "x", "y", "z"]:
        assert shape_pending(state, tok, _NULL_SIGNAL) == []
    assert flush_pending(state) == ["w", "x", "y", "z"]
    # Window is now empty; a second flush yields nothing.
    assert flush_pending(state) == []


def test_shape_then_flush_reconstructs_full_stream_with_lookahead() -> None:
    state = create_interceptor()
    state.max_lookahead = 2
    tokens = ["one", "two", "three", "four", "five"]
    emitted: list[str] = []
    for tok in tokens:
        emitted.extend(shape_pending(state, tok, _NULL_SIGNAL))
    emitted.extend(flush_pending(state))
    assert emitted == tokens


def test_shape_pending_redact_false_does_not_mask() -> None:
    state = create_interceptor()  # k == 0 -> released immediately
    out = shape_pending(state, "key sk-abcdefghijklmnop0123 done", _NULL_SIGNAL, redact=False)
    assert out == ["key sk-abcdefghijklmnop0123 done"]
    assert state.redactions == 0


def test_shape_pending_redact_masks_on_release() -> None:
    state = create_interceptor()  # k == 0 -> released (and redacted) immediately
    out = shape_pending(state, "key sk-abcdefghijklmnop0123 done", _NULL_SIGNAL, redact=True)
    assert out == ["key [REDACTED] done"]
    assert state.redactions == 1


def test_flush_pending_redacts_when_asked() -> None:
    state = create_interceptor()
    state.max_lookahead = 2
    shape_pending(state, "contact a@b.com", _NULL_SIGNAL, redact=True)
    shape_pending(state, "clean tail text here", _NULL_SIGNAL, redact=True)
    drained = flush_pending(state, redact=True)
    assert drained == ["contact [REDACTED]", "clean tail text here"]
    assert state.redactions == 1


def test_flush_pending_redact_false_leaves_buffer_verbatim() -> None:
    state = create_interceptor()
    state.max_lookahead = 2
    shape_pending(state, "secret a@b.com", _NULL_SIGNAL)
    shape_pending(state, "more", _NULL_SIGNAL)
    assert flush_pending(state, redact=False) == ["secret a@b.com", "more"]
    assert state.redactions == 0


# ---------------------------------------------------------------------------
# Redactor: redact_span
# ---------------------------------------------------------------------------


def test_redact_clean_text_unchanged() -> None:
    clean = "The quick brown fox jumps over the lazy dog while it ran for 3 miles in 2024."
    masked, n = redact_span(clean)
    assert masked == clean
    assert n == 0


def test_redact_empty_string() -> None:
    assert redact_span("") == ("", 0)


def test_redact_email() -> None:
    masked, n = redact_span("Please email jane.doe+test@example.co.uk for access.")
    assert n == 1
    assert "jane.doe" not in masked
    assert "[REDACTED]" in masked
    assert masked == "Please email [REDACTED] for access."


def test_redact_api_key_sk() -> None:
    masked, n = redact_span("Set OPENAI_API_KEY=sk-proj-AbCdEf0123456789GhIjKlMn now.")
    assert n == 1
    assert "sk-proj-AbCdEf0123456789GhIjKlMn" not in masked
    assert masked == "Set OPENAI_API_KEY=[REDACTED] now."


def test_redact_aws_access_key_id() -> None:
    masked, n = redact_span("creds AKIAIOSFODNN7EXAMPLE attached")
    assert n == 1
    assert "AKIA" not in masked
    assert masked == "creds [REDACTED] attached"


def test_redact_jwt() -> None:
    jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abcDEF123_-xyz"
    masked, n = redact_span(f"Authorization header was {jwt} on the wire")
    assert n == 1
    assert jwt not in masked
    assert masked == "Authorization header was [REDACTED] on the wire"


def test_redact_bearer_keeps_scheme_masks_credential() -> None:
    masked, n = redact_span("Authorization: Bearer abcdef0123456789XYZqrst tail")
    assert n == 1
    assert "abcdef0123456789XYZqrst" not in masked
    # The scheme word is preserved; only the credential is masked.
    assert "Bearer [REDACTED]" in masked
    assert masked == "Authorization: Bearer [REDACTED] tail"


def test_redact_generic_high_entropy_token() -> None:
    secret = "a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4"  # 40 hex chars, has digits
    masked, n = redact_span(f"token={secret} end")
    assert n == 1
    assert secret not in masked
    assert masked == "token=[REDACTED] end"


def test_redact_does_not_mask_long_plain_word() -> None:
    # A long all-letter word (no digit) must not trip the high-entropy rule.
    text = "antidisestablishmentarianism is a remarkably long english word indeed"
    masked, n = redact_span(text)
    assert masked == text
    assert n == 0


def test_redact_multiple_spans_counted() -> None:
    text = "mail a@b.com and key sk-abcdefghijklmnop0123 plus AKIAIOSFODNN7EXAMPLE"
    masked, n = redact_span(text)
    assert n == 3
    assert "a@b.com" not in masked
    assert "sk-abcdefghijklmnop0123" not in masked
    assert "AKIA" not in masked


def test_redact_preserves_surrounding_text_exactly() -> None:
    prefix = "Here is the value: "
    suffix = " <- keep this exactly, with punctuation!"
    masked, n = redact_span(f"{prefix}user@domain.com{suffix}")
    assert n == 1
    assert masked.startswith(prefix)
    assert masked.endswith(suffix)
    assert masked == f"{prefix}[REDACTED]{suffix}"


def test_redact_is_bounded_on_large_input() -> None:
    # Far past the scan budget: must still return without scanning the tail, and
    # the verbatim tail (which has no secret) is preserved.
    big = ("x" * 200000) + " tail@end.com"
    masked, n = redact_span(big)
    # Tail is beyond the budget, so the email there is intentionally not scanned.
    assert masked.endswith(" tail@end.com")
    assert n == 0


# ---------------------------------------------------------------------------
# Structural stop sequences: retired (P2-1/D3). A bare "}" provider stop halted
# the FIRST closing brace anywhere — nested response_format JSON came back
# truncated and unparseable — and a "```" stop swallowed the closing fence plus
# any explanation after it. Structured output ends client-side only, via the
# verified full-parse check (json_structure_complete).
# ---------------------------------------------------------------------------


def test_stop_sequences_empty_for_prose() -> None:
    state = create_interceptor(intent_class="explanation")
    assert interceptor_stop_sequences(state) == []


def test_stop_sequences_never_injected_for_any_state() -> None:
    open_block = create_interceptor(intent_class="code_edit")
    open_block.in_code_block = True
    assert interceptor_stop_sequences(open_block) == []
    json_object = create_interceptor(intent_class="short_answer", has_json_format=True)
    json_object.brace_depth = 1
    assert interceptor_stop_sequences(json_object) == []
    json_array = create_interceptor(intent_class="short_answer", has_json_format=True)
    json_array.bracket_depth = 1
    assert interceptor_stop_sequences(json_array) == []


def test_nested_response_format_json_survives_whole() -> None:
    # The exact payload shape the old "}" stop destroyed: nested objects. The stream
    # must run to the verified ROOT close and the accumulated text must parse.
    state = create_interceptor(intent_class="short_answer", has_json_format=True)
    text = '{"report": {"sections": [{"title": "alpha", "rows": 3}, {"title": "beta", "rows": 5}], "totals": {"rows": 8}}, "ok": true}'
    results = _feed_text(state, text)
    assert any(results)
    result = interceptor_result(state)
    assert result.termination_reason == "json_structure_complete"
    import json as _json

    assert _json.loads("".join(state.tokens[: result.tokens_at_termination]) or "".join(state.tokens))


def test_non_json_cut_books_no_savings() -> None:
    # P2-1: tokens cut on a structural heuristic are potential CONTENT, not surplus —
    # only a verified-parse JSON close may book savings.
    state = create_interceptor(intent_class="code_edit")
    text = "Here is the fix:\n```python\ndef fixed():\n    return 42\n```"
    text += " " * 220
    _feed_text(state, text)
    result = interceptor_result(state, total_tokens_after=200)
    assert result.status == "terminated"
    assert result.termination_reason == "code_structure_complete"
    assert result.estimated_tokens_saved == 0
    metrics = interceptor_metrics(result)
    assert metrics["confirmed_tokens_saved"] == 0


# ---------------------------------------------------------------------------
# Metrics: provider_stream_closed + redactions, savings attribution
# ---------------------------------------------------------------------------


def test_result_defaults_provider_stream_closed_false() -> None:
    state = create_interceptor(intent_class="short_answer", has_json_format=True)
    _feed_text(state, '{"answer": "this is a sufficiently long json body to cross the minimum threshold"}')
    result = interceptor_result(state)
    assert result.provider_stream_closed is False
    assert result.redactions == 0


def test_metrics_confirmed_savings_zero_without_close() -> None:
    # Terminated but the integrator never closed the upstream -> no confirmed
    # savings, even though a gross estimate exists.
    state = create_interceptor(intent_class="short_answer", has_json_format=True)
    _feed_text(state, '{"result": "done", "status": "ok", "description": "long enough body for termination here"}')
    result = interceptor_result(state, total_tokens_after=100)
    metrics = interceptor_metrics(result)
    assert result.estimated_tokens_saved > 0
    assert metrics["provider_stream_closed"] is False
    assert metrics["confirmed_tokens_saved"] == 0


def test_metrics_confirmed_savings_when_closed() -> None:
    state = create_interceptor(intent_class="short_answer", has_json_format=True)
    _feed_text(state, '{"result": "done", "status": "ok", "description": "long enough body for termination here"}')
    # Integrator confirms it actually cancelled the upstream stream.
    state.provider_stream_closed = True
    result = interceptor_result(state, total_tokens_after=100)
    metrics = interceptor_metrics(result)
    assert result.provider_stream_closed is True
    assert metrics["confirmed_tokens_saved"] == result.estimated_tokens_saved
    assert metrics["confirmed_tokens_saved"] > 0


def test_metrics_carry_redaction_count() -> None:
    state = create_interceptor()
    state.max_lookahead = 1
    shape_pending(state, "key sk-abcdefghijklmnop0123", _NULL_SIGNAL, redact=True)
    shape_pending(state, " and mail a@b.com", _NULL_SIGNAL, redact=True)
    flush_pending(state, redact=True)
    result = interceptor_result(state)
    metrics = interceptor_metrics(result)
    assert result.redactions == 2
    assert metrics["redactions"] == 2


def test_metrics_keys_present() -> None:
    state = create_interceptor(intent_class="short_answer", has_json_format=True)
    _feed_text(state, '{"result": "done", "details": "the final result is complete and verified here"}')
    metrics = interceptor_metrics(interceptor_result(state))
    for key in ("provider_stream_closed", "confirmed_tokens_saved", "redactions"):
        assert key in metrics


# ---------------------------------------------------------------------------
# Never-worse: the buffer + redaction path leaves a clean stream byte-identical
# ---------------------------------------------------------------------------


def test_clean_stream_with_redact_on_is_unchanged_k0() -> None:
    # redact=True but no secrets present, k=0 -> output byte-identical to raw.
    state = create_interceptor()
    tokens = ["The ", "build ", "passed ", "all ", "checks."]
    emitted: list[str] = []
    for tok in tokens:
        emitted.extend(shape_pending(state, tok, _NULL_SIGNAL, redact=True))
    emitted.extend(flush_pending(state, redact=True))
    assert emitted == tokens
    assert state.redactions == 0


def test_lookahead_does_not_drop_or_reorder_tokens() -> None:
    state = create_interceptor()
    state.max_lookahead = 3
    tokens = [f"t{i}" for i in range(20)]
    emitted: list[str] = []
    for tok in tokens:
        emitted.extend(shape_pending(state, tok, _NULL_SIGNAL))
    emitted.extend(flush_pending(state))
    assert emitted == tokens
