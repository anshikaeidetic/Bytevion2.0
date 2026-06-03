"""Tests for the four-component MEASUREMENT passes wired into the dominance benchmark.

Both passes are PURE and DETERMINISTIC (no provider call, no DB, no network), so these tests run the
live runner exactly the way the benchmark does. The tool-replay pass exercises the real
``byte_tool_cache`` engine end to end; the structured-JSON pass scores both lanes with the real
``byte_verifier`` schema validator. The gate logic is checked directly against synthetic rollups.
"""

from __future__ import annotations

from byte_api.benchmark_corpus import score_structured_json
from byte_api.dominance_benchmark import (
    STRUCTURED_JSON_FAMILY,
    TOOL_REPLAY_FAMILY,
    _measurement_gate_reasons,
    _run_measurement_passes,
    _run_structured_json_pass,
    _run_tool_replay_pass,
)

_RISKS_SCHEMA = {
    "type": "object",
    "properties": {"summary": {"type": "string"}, "risks": {"type": "array", "items": {"type": "string"}}},
    "required": ["summary", "risks"],
}


def test_tool_replay_pass_has_zero_false_reuse_and_full_hit_rate_over_cacheable() -> None:
    measured = _run_tool_replay_pass(org_id=0)

    # The deterministic replay can never manufacture a false reuse.
    assert measured["false_reuse_rate"] == 0.0
    # Every cacheable fixture is served from cache on the second call.
    assert measured["cacheable_samples"] == 5
    assert measured["hit_rate"] == 1.0
    # 6 fixtures total, 5 cacheable avoid their replay call -> 5/6.
    assert measured["samples"] == 6
    assert measured["avoided_call_rate"] == round(5 / 6, 4)


def test_tool_replay_uncacheable_http_fetch_never_hits() -> None:
    measured = _run_tool_replay_pass(org_id=0)

    by_tool = {row["tool"]: row for row in measured["tools"]}
    http_fetch = by_tool["http.fetch"]
    assert http_fetch["cacheable"] is False
    assert http_fetch["replay_hit"] is False
    assert http_fetch["false_reuse"] is False
    assert http_fetch["avoided_call"] is False
    # Every cacheable fixture, by contrast, hit on replay with zero false reuse.
    for tool, row in by_tool.items():
        if row["cacheable"]:
            assert row["replay_hit"] is True, tool
            assert row["false_reuse"] is False, tool


def test_tool_replay_pass_is_deterministic_across_runs() -> None:
    first = _run_tool_replay_pass(org_id=0)
    second = _run_tool_replay_pass(org_id=0)
    assert first == second
    # And org-scoped state never leaks between orgs (still zero false reuse on a different org).
    other = _run_tool_replay_pass(org_id=42)
    assert other["false_reuse_rate"] == 0.0
    assert other["hit_rate"] == 1.0


def test_structured_json_pass_byte_is_never_below_direct_on_validity() -> None:
    measured = _run_structured_json_pass(org_id=0)

    assert measured["samples"] == 3
    assert measured["byte_valid_json_rate"] == 1.0
    assert measured["byte_schema_compliant_rate"] == 1.0
    # Never-worse: the Byte lane's schema-compliance is at least the direct lane's.
    assert measured["byte_schema_compliant_rate"] >= measured["direct_schema_compliant_rate"]
    for row in measured["fixtures"]:
        assert row["byte_schema_compliant"] is True


def test_score_structured_json_distinguishes_compliant_from_prose() -> None:
    # The real validator: a compliant object passes, prose is not even valid JSON, and a wrong type
    # is valid JSON but not schema-compliant.
    compliant = score_structured_json('{"summary": "x", "risks": ["a"]}', _RISKS_SCHEMA)
    assert compliant["valid_json"] is True and compliant["schema_compliant"] is True

    prose = score_structured_json("Here is a plain-English answer with no JSON at all.", _RISKS_SCHEMA)
    assert prose["valid_json"] is False and prose["schema_compliant"] is False

    fenced = score_structured_json('```json\n{"summary": "x", "risks": []}\n```', _RISKS_SCHEMA)
    assert fenced["valid_json"] is True and fenced["schema_compliant"] is True

    wrong_type = score_structured_json('{"summary": 7, "risks": []}', _RISKS_SCHEMA)
    assert wrong_type["valid_json"] is True and wrong_type["schema_compliant"] is False


def test_measurement_gate_flags_false_reuse() -> None:
    reasons = _measurement_gate_reasons(
        {
            TOOL_REPLAY_FAMILY: {"false_reuse_rate": 0.25},
            STRUCTURED_JSON_FAMILY: {"byte_schema_compliant_rate": 1.0, "direct_schema_compliant_rate": 1.0},
        }
    )
    assert "tool_replay_false_reuse" in reasons
    assert "structured_json_regression" not in reasons


def test_measurement_gate_flags_structured_json_regression_when_byte_below_direct() -> None:
    reasons = _measurement_gate_reasons(
        {
            TOOL_REPLAY_FAMILY: {"false_reuse_rate": 0.0},
            STRUCTURED_JSON_FAMILY: {"byte_schema_compliant_rate": 0.5, "direct_schema_compliant_rate": 1.0},
        }
    )
    assert "structured_json_regression" in reasons
    assert "tool_replay_false_reuse" not in reasons


def test_measurement_gate_clean_on_byte_at_or_above_direct_and_no_false_reuse() -> None:
    # Byte strictly above direct -> clean; Byte equal to direct -> clean.
    assert _measurement_gate_reasons(
        {
            TOOL_REPLAY_FAMILY: {"false_reuse_rate": 0.0},
            STRUCTURED_JSON_FAMILY: {"byte_schema_compliant_rate": 1.0, "direct_schema_compliant_rate": 0.8},
        }
    ) == []
    assert _measurement_gate_reasons(
        {
            TOOL_REPLAY_FAMILY: {"false_reuse_rate": 0.0},
            STRUCTURED_JSON_FAMILY: {"byte_schema_compliant_rate": 1.0, "direct_schema_compliant_rate": 1.0},
        }
    ) == []


def test_live_measurement_passes_are_gate_clean_and_deterministic() -> None:
    measurement = _run_measurement_passes(org_id=0)
    assert set(measurement) == {TOOL_REPLAY_FAMILY, STRUCTURED_JSON_FAMILY}
    # The real, live passes never trip the added gate conditions.
    assert _measurement_gate_reasons(measurement) == []
    # Deterministic: a second run yields byte-identical blocks.
    assert _run_measurement_passes(org_id=0) == measurement
