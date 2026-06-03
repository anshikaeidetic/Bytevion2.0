"""Unit coverage for the Byte Orchestration-Brain helpers wired directly into
``services.py`` (the routing-confidence estimate and the health-aware provider
fallback ordering). These guard the never-worse contract: the confidence estimate
is bounded and prompt-only, and the fallback reorder is a pure identity when its
flag is off.
"""
from __future__ import annotations

import asyncio
import os
import types

os.environ.setdefault("BYTE_DB_URL", "sqlite+aiosqlite:///:memory:")

import byte_api.services as svc
from byte_api.services import _byte_health_aware_fallback_order, _byte_routing_confidence


class _FakeResult:
    def __init__(self, content: str, cost: float = 0.0) -> None:
        self.content = content
        self.usage = {"cost_usd": cost}
        self.finish_reason = "stop"
        self.tool_calls = None


def _patch_fanout(monkeypatch, native) -> None:
    monkeypatch.setattr(svc, "native_complete", native)
    monkeypatch.setattr(svc, "_fallback_payload", lambda payload, cfg: {"slug": cfg["slug"]})

    async def _fake_alias(session, alias, org_id, original):
        return types.SimpleNamespace(alias=alias)

    monkeypatch.setattr(svc, "_alias_for_optional_fallback", _fake_alias)


def test_routing_confidence_is_bounded_and_detailed() -> None:
    p, detail = _byte_routing_confidence("what is the capital of france", "qa", "balanced")
    assert 0.02 <= p <= 0.95
    assert detail["risk_state"]
    assert "route_risk_state" in detail and "risk_terms" in detail


def test_routing_confidence_simple_prompt_leans_cheap() -> None:
    p, _ = _byte_routing_confidence("say hello to the team", "qa", "balanced")
    assert p >= 0.5


def test_routing_confidence_high_risk_prompt_defers_to_strong() -> None:
    # verbatim / json / schema / legal + a negation ("do not change") all push P(cheap) down.
    p, detail = _byte_routing_confidence(
        "return the exact verbatim json schema for this legal contract, do not change anything",
        "qa",
        "balanced",
    )
    assert p < 0.5
    assert detail["risk_terms"]  # the quality-route featurizer flagged risk terms


def test_routing_confidence_full_generation_is_low() -> None:
    p, _ = _byte_routing_confidence("write the complete file", "full_generation", "balanced")
    assert p <= 0.2


def test_health_aware_fallback_order_flag_off_is_identity() -> None:
    # Flag defaults off -> the configured order is returned unchanged (never-worse).
    sample = [("profile_a", {"alias": "x"}), ("profile_b", {"alias": "y"})]
    assert _byte_health_aware_fallback_order(sample) == sample


def test_health_aware_fallback_order_single_entry_is_identity() -> None:
    sample = [("profile_a", {"alias": "x"})]
    assert _byte_health_aware_fallback_order(sample) == sample


def test_fallback_fanout_returns_first_nonempty_winner(monkeypatch) -> None:
    async def _native(payload, timeout):
        return _FakeResult("answer-" + payload["slug"])

    _patch_fanout(monkeypatch, _native)
    pair = [(None, {"alias": "a1", "slug": "s1"}), (None, {"alias": "a2", "slug": "s2"})]
    fb = {"attempts": 0, "alias": "", "reason": "", "status": "not_used"}
    res = asyncio.run(
        svc._byte_fallback_fanout(
            None, pair, payload={}, original_alias=types.SimpleNamespace(alias="orig"), org_id=1, fallback=fb, attempt_timeout=lambda: 1.0
        )
    )
    assert res is not None
    content, _telemetry, _err, fb2, selected = res
    assert content.startswith("answer-")
    assert fb2["status"] == "used"
    assert fb2["attempts"] == 2
    assert selected.alias in {"a1", "a2"}


def test_fallback_fanout_all_empty_returns_none(monkeypatch) -> None:
    async def _native(payload, timeout):
        return _FakeResult("")

    _patch_fanout(monkeypatch, _native)
    pair = [(None, {"alias": "a1", "slug": "s1"}), (None, {"alias": "a2", "slug": "s2"})]
    fb = {"attempts": 0, "alias": "", "reason": "", "status": "not_used"}
    res = asyncio.run(
        svc._byte_fallback_fanout(
            None, pair, payload={}, original_alias=types.SimpleNamespace(alias="orig"), org_id=1, fallback=fb, attempt_timeout=lambda: 1.0
        )
    )
    assert res is None
    assert fb["attempts"] == 2
