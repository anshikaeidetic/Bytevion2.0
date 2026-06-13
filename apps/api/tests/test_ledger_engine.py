"""byte_ledger engine purity tests: order-independent fingerprints, claim extraction, store/freshness/provenance gates."""

from __future__ import annotations

from byte_ledger import (
    LedgerEntry,
    WorkClaim,
    entry_is_fresh,
    extract_work,
    ledger_key,
    serve_provenance,
    should_store,
    work_fingerprint,
)

_MODEL = "vendor/model-x"


def test_fingerprint_is_order_independent() -> None:
    a = work_fingerprint(task_intent="summarize", inputs=["alpha", "beta", "gamma"], model_ref=_MODEL)
    b = work_fingerprint(task_intent="summarize", inputs=["gamma", "alpha", "beta"], model_ref=_MODEL)
    assert a == b
    assert a != ""
    assert len(a) == 32


def test_fingerprint_changes_with_model() -> None:
    base = work_fingerprint(task_intent="summarize", inputs=["alpha"], model_ref=_MODEL)
    other = work_fingerprint(task_intent="summarize", inputs=["alpha"], model_ref="vendor/model-y")
    assert base != other
    assert base != "" and other != ""


def test_fingerprint_normalizes_whitespace_and_case() -> None:
    a = work_fingerprint(task_intent="  Summarize   The   File ", inputs=["Alpha   Beta"], model_ref=_MODEL)
    b = work_fingerprint(task_intent="summarize the file", inputs=["alpha beta"], model_ref=_MODEL)
    assert a == b


def test_fingerprint_empty_intent_or_inputs_not_servable() -> None:
    assert work_fingerprint(task_intent="", inputs=["alpha"], model_ref=_MODEL) == ""
    assert work_fingerprint(task_intent="   ", inputs=["alpha"], model_ref=_MODEL) == ""
    assert work_fingerprint(task_intent="summarize", inputs=[], model_ref=_MODEL) == ""
    assert work_fingerprint(task_intent="summarize", inputs=["", "   "], model_ref=_MODEL) == ""


def test_fingerprint_field_separation_blocks_collision() -> None:
    a = work_fingerprint(task_intent="ab", inputs=["c"], model_ref=_MODEL)
    b = work_fingerprint(task_intent="a", inputs=["bc"], model_ref=_MODEL)
    assert a != b


def test_extract_work_pulls_intent_and_tool_inputs() -> None:
    messages = [
        {"role": "system", "content": "agent"},
        {"role": "user", "content": "old question"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c"}]},
        {"role": "tool", "tool_call_id": "c", "content": "file one body"},
        {"role": "tool", "tool_call_id": "d", "content": "file two body"},
        {"role": "user", "content": "Latest Question"},
    ]
    claim = extract_work(messages)
    assert claim.intent == "latest question"
    assert claim.inputs == ("file one body", "file two body")
    assert claim.servable is True


def test_extract_work_coerces_block_content() -> None:
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "do the thing"}]},
        {"role": "tool", "tool_call_id": "c", "content": [{"type": "text", "text": "tool block"}]},
    ]
    claim = extract_work(messages)
    assert claim.intent == "do the thing"
    assert claim.inputs == ("tool block",)
    assert claim.servable is True


def test_extract_work_not_servable_without_tools_or_intent() -> None:
    no_tools = extract_work([{"role": "user", "content": "hi"}])
    assert no_tools.servable is False
    assert no_tools.inputs == ()
    no_user = extract_work([{"role": "tool", "tool_call_id": "c", "content": "data"}])
    assert no_user.servable is False
    assert no_user.intent == ""
    assert extract_work([]).servable is False
    assert extract_work("not a list").servable is False


def test_ledger_key_matches_fingerprint_and_guards_unservable() -> None:
    messages = [
        {"role": "user", "content": "summarize"},
        {"role": "tool", "tool_call_id": "c", "content": "alpha"},
    ]
    claim = extract_work(messages)
    direct = work_fingerprint(task_intent="summarize", inputs=["alpha"], model_ref=_MODEL)
    assert ledger_key(claim, _MODEL) == direct
    assert ledger_key(WorkClaim(intent="", inputs=(), servable=False), _MODEL) == ""


def test_should_store_only_verified_clean_nonempty() -> None:
    assert should_store(completion_tokens=10, verified=True, finish_reason="stop") is True
    assert should_store(completion_tokens=10, verified=True, finish_reason="end_turn") is True
    assert should_store(completion_tokens=10, verified=True, finish_reason="") is True
    assert should_store(completion_tokens=10, verified=False, finish_reason="stop") is False
    assert should_store(completion_tokens=0, verified=True, finish_reason="stop") is False
    assert should_store(completion_tokens=10, verified=True, finish_reason="length") is False
    assert should_store(completion_tokens=10, verified=True, finish_reason="tool_calls") is False


def test_entry_freshness_ttl_and_never_expire() -> None:
    assert entry_is_fresh(stored_at_epoch=100.0, now_epoch=150.0, ttl_seconds=100.0) is True
    assert entry_is_fresh(stored_at_epoch=100.0, now_epoch=250.0, ttl_seconds=100.0) is False
    assert entry_is_fresh(stored_at_epoch=100.0, now_epoch=100.0, ttl_seconds=100.0) is True
    assert entry_is_fresh(stored_at_epoch=100.0, now_epoch=1.0e12, ttl_seconds=0.0) is True
    assert entry_is_fresh(stored_at_epoch=100.0, now_epoch=1.0e12, ttl_seconds=-5.0) is True


def test_serve_provenance_always_populated() -> None:
    block = serve_provenance(fingerprint="abcdef0123456789abcdef", stored_at_epoch=123.0, hits=4)
    assert block["source"] == "byte_ledger"
    assert block["fingerprint_head"] == "abcdef012345"
    assert block["stored_at_epoch"] == 123.0
    assert block["prior_hits"] == 4
    assert block["age_bucket"] in {"fresh", "under_1h", "under_1d", "over_1d"}
    empty = serve_provenance(fingerprint="", stored_at_epoch=0.0, hits=0)
    assert empty["fingerprint_head"] == ""
    assert empty["prior_hits"] == 0
    assert set(empty) == {"source", "fingerprint_head", "stored_at_epoch", "age_bucket", "prior_hits"}


def test_ledger_entry_is_frozen_shape() -> None:
    entry = LedgerEntry(fingerprint="fp", content="result", completion_tokens=12, stored_at_epoch=9.0, hits=1)
    assert entry.content == "result"
    assert entry.completion_tokens == 12
    import dataclasses

    assert dataclasses.is_dataclass(entry)
    try:
        entry.hits = 2  # type: ignore[misc]
    except dataclasses.FrozenInstanceError:
        pass
    else:
        raise AssertionError("LedgerEntry must be frozen")


def test_determinism_repeated_calls() -> None:
    args = {"task_intent": "Build  Report", "inputs": ["B", "a", "c"], "model_ref": _MODEL}
    first = work_fingerprint(**args)
    for _ in range(5):
        assert work_fingerprint(**args) == first
