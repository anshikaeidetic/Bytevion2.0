from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import byte_api.services as services
import pytest
from byte_api.config import get_settings
from byte_api.native_adapters import ByteNativeResult
from byte_api.schemas import ByteMessage, ChatRequest

# A confident, well-formed answer that clears the free verifier; a terse/empty answer
# that fails the deterministic quality gate (empty output -> failed_guard).
GOOD_CONTENT = "The rollback window is thirty minutes and it is applied immediately after the deploy completes."
BAD_CONTENT = ""


def _request() -> ChatRequest:
    return ChatRequest(model="auto", messages=[ByteMessage(role="user", content="What is the rollback window?")])


def _alias(name: str) -> SimpleNamespace:
    return SimpleNamespace(alias=name, endpoint_id=1, org_id=1)


class _FakeSession:
    """Minimal session: only .get(ByteEndpoint, id) is exercised by the cascade once the
    external query/billing helpers are monkeypatched."""

    async def get(self, _model: Any, _ident: Any) -> SimpleNamespace:
        return SimpleNamespace(adapter_profile="byte_compatible")


def _decision() -> SimpleNamespace:
    return SimpleNamespace(profile_slug="auto", selected_lane="")


def _patch_common(monkeypatch: pytest.MonkeyPatch, *, eff_content: str, eff_finish: str = "stop") -> dict[str, int]:
    """Patch the external seams the cascade depends on. native_complete returns the
    canned cheap answer for the efficiency alias and a strong answer for any other."""
    eff = _alias("cheap")
    strong = _alias("strong")
    calls = {"eff": 0, "strong": 0}

    async def fake_pair(_session: Any, _org_id: int, **_kw: Any) -> dict[str, Any]:
        return {"ready": True, "efficiency_alias": eff, "baseline_alias": strong}

    def fake_payload(_request: Any, alias: Any, _endpoint: Any) -> dict[str, Any]:
        return {"model_ref": alias.alias, "adapter_profile": "byte_compatible"}

    async def fake_complete(payload: dict[str, Any], _timeout: float) -> ByteNativeResult:
        if str(payload.get("model_ref")) == "cheap":
            calls["eff"] += 1
            return ByteNativeResult(content=eff_content, usage={"prompt_tokens": 100, "completion_tokens": 40}, finish_reason=eff_finish)
        calls["strong"] += 1
        return ByteNativeResult(content=GOOD_CONTENT, usage={"prompt_tokens": 100, "completion_tokens": 60}, finish_reason="stop")

    async def fake_quote(_session: Any, _tin: int, _tout: int, alias: Any) -> dict[str, Any]:
        return {"cost_usd": 0.10 if alias.alias == "strong" else 0.01}

    async def fake_baseline(**_kw: Any) -> Any:
        return strong

    monkeypatch.setattr(services, "auto_pair_status", fake_pair)
    monkeypatch.setattr(services, "_direct_payload_for_alias", fake_payload)
    monkeypatch.setattr(services, "native_complete", fake_complete)
    monkeypatch.setattr(services, "billing_quote_for_alias", fake_quote)
    monkeypatch.setattr(services, "routing_baseline_alias", fake_baseline)
    return calls


def _run_probe(optimizations: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    result = asyncio.run(
        services._cascade_probe(
            _FakeSession(), request=_request(), alias=_alias("strong"),
            org_id=1, optimizations=optimizations, decision=_decision(),
        )
    )
    return result, optimizations


def test_cascade_probe_cost_mode_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BYTE_ROUTER_CASCADE_MODE", "cost")
    get_settings.cache_clear()
    # A failing cheap probe in cost mode must defer to the strong path (return None) and
    # never set cascade_escalated -- byte-for-byte today's behaviour.
    _patch_common(monkeypatch, eff_content=BAD_CONTENT)
    opt: dict[str, Any] = {"preset": "balanced", "routing_status": "active"}
    result, opt = _run_probe(opt)
    get_settings.cache_clear()
    assert result is None
    assert bool(opt.get("cascade_escalated")) is False
    assert opt.get("cascade_state") == "rejected"


def test_cascade_probe_cost_mode_reject_stashes_probe_spend(monkeypatch: pytest.MonkeyPatch) -> None:
    """E11 regression: a cost-mode REJECT used to discard result.usage entirely — the cheap probe
    ran, the provider billed it, and accounting never saw it (savings overstated by one cheap call
    per reject). The reject site now stashes the probe's tokens plus a quote priced at the PROBE
    alias's rates so the strong call's finalize folds it into byte_extra."""
    monkeypatch.setenv("BYTE_ROUTER_CASCADE_MODE", "cost")
    get_settings.cache_clear()
    _patch_common(monkeypatch, eff_content=BAD_CONTENT)
    opt: dict[str, Any] = {"preset": "balanced", "routing_status": "active"}
    result, opt = _run_probe(opt)
    get_settings.cache_clear()
    assert result is None
    assert opt.get("cascade_state") == "rejected"
    pending = opt.get("cascade_pending_extra")
    assert isinstance(pending, dict), "the rejected probe's spend must be stashed for the strong finalize"
    # The probe's REAL usage (the _patch_common canned counts) priced at the probe alias (cheap=0.01).
    assert int(pending["tokens_in"]) == 100
    assert int(pending["tokens_out"]) == 40
    assert pending["probe_alias"] == "cheap"
    assert float(pending["cost_usd"]) == pytest.approx(0.01)


def test_merge_cascade_probe_extra_cost_folds_exactly_once() -> None:
    # The fold mirrors _merge_salvage_extra_cost: byte_extra_* accumulate, the stash pops so a
    # second call is a no-op (the probe spend books exactly once).
    telemetry: dict[str, Any] = {"completion_tokens": 60, "byte_extra_cost_usd": 0.005, "byte_extra_tokens_in": 7}
    opt: dict[str, Any] = {"cascade_pending_extra": {"tokens_in": 100, "tokens_out": 40, "cost_usd": 0.01, "probe_alias": "cheap"}}
    services._merge_cascade_probe_extra_cost(telemetry, opt)
    assert float(telemetry["byte_extra_cost_usd"]) == pytest.approx(0.015)
    assert int(telemetry["byte_extra_tokens_in"]) == 107
    assert int(telemetry["byte_extra_tokens_out"]) == 40
    assert "cascade_pending_extra" not in opt, "the stash must pop so the fold books exactly once"
    services._merge_cascade_probe_extra_cost(telemetry, opt)
    assert float(telemetry["byte_extra_cost_usd"]) == pytest.approx(0.015)
    assert int(telemetry["byte_extra_tokens_in"]) == 107
    assert int(telemetry["byte_extra_tokens_out"]) == 40


def test_cascade_probe_accuracy_escalates_on_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BYTE_ROUTER_CASCADE_MODE", "accuracy")
    monkeypatch.setenv("BYTE_ROUTER_CASCADE_MAX_ESCALATION_PCT", "1.0")
    get_settings.cache_clear()
    calls = _patch_common(monkeypatch, eff_content=BAD_CONTENT)
    opt: dict[str, Any] = {"preset": "balanced", "routing_status": "active"}
    result, opt = _run_probe(opt)
    get_settings.cache_clear()
    assert result is not None
    content, telemetry, alias = result
    assert alias.alias == "strong"
    assert content == GOOD_CONTENT
    assert bool(opt.get("cascade_escalated")) is True
    assert opt.get("verification_status") == "escalated"
    assert opt.get("routing_status") == "cascade_escalated"
    # The discarded cheap probe cost is carried so accounting stays honest.
    assert float(telemetry.get("byte_extra_cost_usd") or 0.0) > 0.0
    assert calls["eff"] == 1 and calls["strong"] == 1


def test_cascade_probe_accept_sets_cascade_savings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BYTE_ROUTER_CASCADE_MODE", "accuracy")
    get_settings.cache_clear()
    calls = _patch_common(monkeypatch, eff_content=GOOD_CONTENT)
    opt: dict[str, Any] = {"preset": "balanced", "routing_status": "active"}
    result, opt = _run_probe(opt)
    get_settings.cache_clear()
    assert result is not None
    _content, _telemetry, alias = result
    assert alias.alias == "cheap"
    assert bool(opt.get("cascade_escalated")) is False
    assert opt.get("cascade_state") == "accepted"
    # strong (0.10) - cheap (0.01) on the probe token counts.
    assert float(opt.get("cascade_savings_usd") or 0.0) > 0.0
    assert calls["eff"] == 1 and calls["strong"] == 0


def test_cascade_escalation_respects_max_pct_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BYTE_ROUTER_CASCADE_MODE", "accuracy")
    monkeypatch.setenv("BYTE_ROUTER_CASCADE_MAX_ESCALATION_PCT", "1.0")
    get_settings.cache_clear()
    calls = _patch_common(monkeypatch, eff_content=BAD_CONTENT)

    # Force the rolling cap to report "over budget" regardless of DB state.
    async def over_budget(_session: Any, _org_id: int) -> bool:
        return False

    monkeypatch.setattr(services, "_cascade_escalation_within_budget", over_budget)
    opt: dict[str, Any] = {"preset": "balanced", "routing_status": "active"}
    result, opt = _run_probe(opt)
    get_settings.cache_clear()
    # Over budget -> escalation skipped -> defer to strong path (None), like cost mode.
    assert result is None
    assert bool(opt.get("cascade_escalated")) is False
    assert opt.get("cascade_state") == "escalation_capped"
    assert calls["strong"] == 0


def test_cascade_escalation_error_falls_through(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BYTE_ROUTER_CASCADE_MODE", "accuracy")
    monkeypatch.setenv("BYTE_ROUTER_CASCADE_MAX_ESCALATION_PCT", "1.0")
    get_settings.cache_clear()
    _patch_common(monkeypatch, eff_content=BAD_CONTENT)

    async def boom(payload: dict[str, Any], _timeout: float) -> ByteNativeResult:
        if str(payload.get("model_ref")) == "cheap":
            return ByteNativeResult(content=BAD_CONTENT, usage={"prompt_tokens": 100, "completion_tokens": 40}, finish_reason="stop")
        raise RuntimeError("strong provider failed")

    monkeypatch.setattr(services, "native_complete", boom)
    opt: dict[str, Any] = {"preset": "balanced", "routing_status": "active"}
    result, opt = _run_probe(opt)
    get_settings.cache_clear()
    # Strong call raised -> caught -> return None so the existing strong path runs.
    assert result is None
    assert opt.get("cascade_state") == "error"


def test_migration_smoke_cascade_escalated_column() -> None:
    from byte_api.db import SessionLocal, init_db
    from byte_api.models import ByteRequest
    from byte_api.services import ensure_org
    from sqlalchemy import select

    async def run() -> None:
        await init_db()
        async with SessionLocal() as session:
            org = await ensure_org(session)
            session.add(ByteRequest(org_id=org.id, alias="auto", status="ok", cascade_escalated=True))
            await session.commit()
            row = (await session.execute(select(ByteRequest).where(ByteRequest.cascade_escalated.is_(True)))).scalars().first()
            assert row is not None
            assert bool(row.cascade_escalated) is True

    asyncio.run(run())
