"""BYTE-3: max_tokens clamped to the model's published output cap.

Covers the per-family `model_output_cap` map (byte_tokenizer) and the
`_clamp_max_tokens_to_model_cap` safety clamp (services): a 32000 request to a
16,384-cap model forwards 16,384 with clamp telemetry; a within-cap value and a
high-output model (gpt-5 / claude-4) are never throttled; an unknown-cap model
and a missing max_tokens are no-ops.
"""

from __future__ import annotations

from typing import Any

import byte_api.services as svc
from byte_api.byte_tokenizer import model_output_cap

# ---------------------------------------------------------------------------
# model_output_cap unit
# ---------------------------------------------------------------------------


def test_model_output_cap_per_family() -> None:
    assert model_output_cap("gpt-4o") == 16_384
    assert model_output_cap("gpt-4o-mini") == 16_384
    assert model_output_cap("gpt-4.1") == 32_768
    assert model_output_cap("gpt-4-turbo") == 4_096
    assert model_output_cap("gpt-4") == 8_192
    assert model_output_cap("gpt-3.5-turbo") == 4_096
    assert model_output_cap("gpt-5") == 128_000
    assert model_output_cap("gpt-5-mini") == 128_000
    assert model_output_cap("o1") == 100_000
    assert model_output_cap("o3-mini") == 100_000
    assert model_output_cap("o4-mini") == 100_000
    assert model_output_cap("claude-3-5-sonnet-latest") == 8_192
    assert model_output_cap("claude-4.5-sonnet") == 64_000
    assert model_output_cap("gemini-2.5-pro") == 8_192
    assert model_output_cap("gemini-1.5-flash") == 8_192


def test_model_output_cap_specific_beats_parent_and_unknown_is_none() -> None:
    # The longer/specific family prefix wins (gpt-4o-mini is not shadowed by gpt-4o); and a model
    # with no documented output cap returns None so the caller applies no clamp (never-worse).
    assert model_output_cap("gpt-4o-mini-2024-07-18") == 16_384
    assert model_output_cap("some-unknown-model") is None
    assert model_output_cap("") is None


# ---------------------------------------------------------------------------
# _clamp_max_tokens_to_model_cap
# ---------------------------------------------------------------------------


def test_clamp_32000_to_16384_for_gpt4o() -> None:
    payload: dict[str, Any] = {"model_ref": "gpt-4o", "max_tokens": 32000}
    optimizations: dict[str, Any] = {}
    metrics = svc._clamp_max_tokens_to_model_cap(payload, optimizations)
    assert payload["max_tokens"] == 16_384
    assert metrics["status"] == "clamped"
    assert metrics["clamped_from"] == 32000
    assert metrics["clamped_to"] == 16_384
    assert metrics["cap"] == 16_384
    assert optimizations["max_tokens_clamp_metrics"] == metrics


def test_clamp_within_cap_is_noop() -> None:
    payload: dict[str, Any] = {"model_ref": "gpt-4o", "max_tokens": 8000}
    optimizations: dict[str, Any] = {}
    metrics = svc._clamp_max_tokens_to_model_cap(payload, optimizations)
    # A value at or below the cap is forwarded untouched.
    assert payload["max_tokens"] == 8000
    assert metrics["status"] == "within_cap"
    assert metrics["clamped_to"] == 8000


def test_clamp_high_output_model_not_throttled() -> None:
    # The 128k-cap gpt-5 and the 64k-cap claude-4 are never throttled by a large request.
    p5: dict[str, Any] = {"model_ref": "gpt-5", "max_tokens": 100_000}
    svc._clamp_max_tokens_to_model_cap(p5, {})
    assert p5["max_tokens"] == 100_000

    pc: dict[str, Any] = {"model_ref": "claude-4.5-sonnet", "max_tokens": 60_000}
    svc._clamp_max_tokens_to_model_cap(pc, {})
    assert pc["max_tokens"] == 60_000


def test_clamp_unknown_cap_and_missing_max_tokens_are_noops() -> None:
    # Unknown model -> no cap -> no clamp.
    p_unknown: dict[str, Any] = {"model_ref": "mystery-model", "max_tokens": 999_999}
    m_unknown = svc._clamp_max_tokens_to_model_cap(p_unknown, {})
    assert p_unknown["max_tokens"] == 999_999
    assert m_unknown["status"] == "no_cap"

    # Known cap but no max_tokens set -> skipped, payload untouched.
    p_none: dict[str, Any] = {"model_ref": "gpt-4o"}
    m_none = svc._clamp_max_tokens_to_model_cap(p_none, {})
    assert "max_tokens" not in p_none
    assert m_none["status"] == "skipped"
    assert m_none["cap"] == 16_384


def test_clamp_optimizations_optional() -> None:
    # The clamp still lowers the payload when no optimizations dict is supplied (the
    # _direct_payload_for_alias call site passes none).
    payload: dict[str, Any] = {"model_ref": "gpt-4.1", "max_tokens": 50_000}
    metrics = svc._clamp_max_tokens_to_model_cap(payload)
    assert payload["max_tokens"] == 32_768
    assert metrics["status"] == "clamped"
