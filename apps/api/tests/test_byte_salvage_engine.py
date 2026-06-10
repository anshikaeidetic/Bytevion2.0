"""byte_salvage engine purity tests: parser, deterministic apply, EV math, budgets, policy."""

from __future__ import annotations

import json

from byte_salvage import (
    SalvageOp,
    SalvagePolicy,
    SalvageStats,
    apply_salvage_ops,
    build_salvage_messages,
    parse_salvage_response,
    patch_token_budget,
    salvage_call_max_tokens,
    salvage_expected_value,
    should_attempt_salvage,
)
from byte_salvage.engine import VERDICT_INVALID, VERDICT_PATCH, VERDICT_REWRITE, VERDICT_VALID

# --------------------------------------------------------------------------- parser

def test_parse_valid_verdict() -> None:
    out = parse_salvage_response("BYTE-SALVAGE: VALID")
    assert out.verdict == VERDICT_VALID
    assert out.ops == ()


def test_parse_valid_verdict_tolerates_case_and_whitespace() -> None:
    assert parse_salvage_response("  byte-salvage:   valid  ").verdict == VERDICT_VALID


def test_parse_patch_with_replace_blocks() -> None:
    text = (
        "BYTE-SALVAGE: PATCH\n"
        "<<<<<<< FIND\n"
        "the answer is 41\n"
        "=======\n"
        "the answer is 42\n"
        ">>>>>>> END"
    )
    out = parse_salvage_response(text)
    assert out.verdict == VERDICT_PATCH
    assert len(out.ops) == 1
    assert out.ops[0].search == "the answer is 41"
    assert out.ops[0].replace == "the answer is 42"


def test_parse_patch_with_merge_block() -> None:
    text = 'BYTE-SALVAGE: PATCH\n@@@ MERGE\n{"total": 10, "stale": null}\n@@@ END'
    out = parse_salvage_response(text)
    assert out.verdict == VERDICT_PATCH
    assert out.ops[0].kind == "merge_patch"
    assert out.ops[0].merge_patch == {"total": 10, "stale": None}


def test_parse_rewrite_carries_inline_content() -> None:
    out = parse_salvage_response("BYTE-SALVAGE: REWRITE\nThe corrected full answer.")
    assert out.verdict == VERDICT_REWRITE
    assert out.rewrite_content == "The corrected full answer."


def test_parse_rejects_malformed_responses() -> None:
    assert parse_salvage_response("").verdict == VERDICT_INVALID
    assert parse_salvage_response("Sure! The draft looks fine.").verdict == VERDICT_INVALID
    assert parse_salvage_response("BYTE-SALVAGE: PATCH\nno blocks here").verdict == VERDICT_INVALID
    assert parse_salvage_response("BYTE-SALVAGE: REWRITE\n").verdict == VERDICT_INVALID
    assert parse_salvage_response('BYTE-SALVAGE: PATCH\n@@@ MERGE\nnot json\n@@@ END').verdict == VERDICT_INVALID
    too_many = "BYTE-SALVAGE: PATCH\n" + "".join(
        f"<<<<<<< FIND\nanchor {i}\n=======\nswap {i}\n>>>>>>> END\n" for i in range(9)
    )
    assert parse_salvage_response(too_many).verdict == VERDICT_INVALID


# --------------------------------------------------------------------------- apply

def test_apply_single_replace() -> None:
    out = apply_salvage_ops("the answer is 41 today", (SalvageOp(kind="replace", search="41", replace="42"),))
    assert out == "the answer is 42 today"


def test_apply_sequential_replaces() -> None:
    ops = (
        SalvageOp(kind="replace", search="alpha", replace="beta"),
        SalvageOp(kind="replace", search="beta two", replace="gamma two"),
    )
    assert apply_salvage_ops("alpha two", ops) == "gamma two"


def test_apply_rejects_ambiguous_anchor() -> None:
    assert apply_salvage_ops("dup dup", (SalvageOp(kind="replace", search="dup", replace="x"),)) is None


def test_apply_rejects_missing_anchor() -> None:
    assert apply_salvage_ops("hello", (SalvageOp(kind="replace", search="absent", replace="x"),)) is None


def test_apply_merge_patch_on_json_draft() -> None:
    draft = json.dumps({"name": "byte", "total": 9, "stale": "old"})
    out = apply_salvage_ops(draft, (SalvageOp(kind="merge_patch", merge_patch={"total": 10, "stale": None, "nested": {"a": 1}}),))
    assert out is not None
    parsed = json.loads(out)
    assert parsed == {"name": "byte", "total": 10, "nested": {"a": 1}}


def test_apply_merge_patch_rejects_non_json_draft() -> None:
    assert apply_salvage_ops("plain text", (SalvageOp(kind="merge_patch", merge_patch={"a": 1}),)) is None


def test_apply_never_returns_empty() -> None:
    assert apply_salvage_ops("x", (SalvageOp(kind="replace", search="x", replace=""),)) is None


# --------------------------------------------------------------------------- parse + apply round trip

def test_round_trip_patch() -> None:
    draft = "Step 1: install.\nStep 2: run version 1.2.\nStep 3: verify."
    response = (
        "BYTE-SALVAGE: PATCH\n"
        "<<<<<<< FIND\n"
        "run version 1.2.\n"
        "=======\n"
        "run version 2.0.\n"
        ">>>>>>> END"
    )
    verdict = parse_salvage_response(response)
    patched = apply_salvage_ops(draft, verdict.ops)
    assert patched == "Step 1: install.\nStep 2: run version 2.0.\nStep 3: verify."


# --------------------------------------------------------------------------- budgets + EV

def test_patch_token_budget_clamps() -> None:
    assert patch_token_budget(0) == 96
    assert patch_token_budget(400) == 244
    assert patch_token_budget(100000) == 900


def test_salvage_call_max_tokens_allows_full_rewrite() -> None:
    assert salvage_call_max_tokens(500) >= 500
    assert salvage_call_max_tokens(500, model_output_cap=400) == 400
    assert salvage_call_max_tokens(10) == 256


def test_expected_value_positive_for_typical_price_ratio() -> None:
    ev = salvage_expected_value(
        draft_tokens=500,
        prompt_tokens=300,
        input_price_per_million=3.0,
        output_price_per_million=15.0,
        p_accept=0.6,
        expected_patch_ratio=0.35,
    )
    assert ev["ev_usd"] > 0.0
    assert ev["regen_cost_usd"] > ev["attempt_cost_usd"]


def test_expected_value_negative_when_acceptance_is_hopeless() -> None:
    ev = salvage_expected_value(
        draft_tokens=80,
        prompt_tokens=2000,
        input_price_per_million=3.0,
        output_price_per_million=3.2,
        p_accept=0.05,
        expected_patch_ratio=1.5,
    )
    assert ev["ev_usd"] <= 0.0


# --------------------------------------------------------------------------- stats

def test_stats_observe_and_round_trip() -> None:
    stats = SalvageStats()
    stats.observe(accepted=True, patch_ratio=0.2)
    stats.observe(accepted=False)
    assert stats.attempts == 2
    assert stats.accepts == 1
    assert stats.rejects == 1
    clone = SalvageStats.deserialize(stats.serialize())
    assert clone.attempts == 2
    assert abs(clone.ewma_accept - stats.ewma_accept) < 1e-6


def test_stats_deserialize_garbage_returns_cold_start() -> None:
    stats = SalvageStats.deserialize("not json")
    assert stats.attempts == 0
    assert stats.ewma_accept == 0.60


# --------------------------------------------------------------------------- policy/admission

def test_should_attempt_salvage_admits_typical_gray_zone_hit() -> None:
    ok, reason = should_attempt_salvage(
        policy=SalvagePolicy(mode="active"),
        draft_tokens=400,
        similarity=0.74,
        intent_protected=False,
        has_tools=False,
        semantic_veto=False,
        ev_usd=0.0005,
    )
    assert ok and reason == "admitted"


def test_should_attempt_salvage_skips() -> None:
    base = dict(draft_tokens=400, similarity=0.74, intent_protected=False, has_tools=False, semantic_veto=False, ev_usd=0.0005)
    assert should_attempt_salvage(policy=SalvagePolicy(mode="off"), **base) == (False, "disabled")
    assert should_attempt_salvage(policy=SalvagePolicy(mode="active", org_enabled=False), **base) == (False, "disabled")
    assert should_attempt_salvage(policy=SalvagePolicy(mode="active"), **{**base, "has_tools": True})[1] == "tool_request"
    assert should_attempt_salvage(policy=SalvagePolicy(mode="active"), **{**base, "intent_protected": True})[1] == "protected_intent"
    assert should_attempt_salvage(policy=SalvagePolicy(mode="active"), **{**base, "draft_tokens": 4})[1] == "draft_too_small"
    assert should_attempt_salvage(policy=SalvagePolicy(mode="active"), **{**base, "draft_tokens": 99999})[1] == "draft_too_large"
    assert should_attempt_salvage(policy=SalvagePolicy(mode="active"), **{**base, "similarity": 0.2})[1] == "below_similarity_floor"
    assert should_attempt_salvage(policy=SalvagePolicy(mode="active"), **{**base, "semantic_veto": True})[1] == "semantic_veto"
    assert should_attempt_salvage(policy=SalvagePolicy(mode="active"), **{**base, "ev_usd": -0.1})[1] == "negative_expected_value"
    ok, reason = should_attempt_salvage(policy=SalvagePolicy(mode="active"), **{**base, "similarity": None})
    assert ok and reason == "admitted"


# --------------------------------------------------------------------------- prompt builder

def test_build_salvage_messages_is_deterministic_and_carries_draft() -> None:
    messages = [{"role": "user", "content": "What is the Byte ledger?"}]
    a = build_salvage_messages(messages, "The ledger records signed savings.", json_mode=False)
    b = build_salvage_messages(messages, "The ledger records signed savings.", json_mode=False)
    assert a == b
    assert a[0] == messages[0]
    assert "BYTE-DRAFT-BEGIN" in a[-1]["content"]
    assert "The ledger records signed savings." in a[-1]["content"]
    assert "BYTE-SALVAGE: VALID" in a[-1]["content"]
    assert "MERGE" not in a[-1]["content"]
    j = build_salvage_messages(messages, "{}", json_mode=True)
    assert "MERGE" in j[-1]["content"]
