"""Backend fixes verified from the v0.6.0 CLI run-through.

Covers: P1-A agentic tool carve-out, P1-C non-chat preflight, P1-E scoped session
memory clear, P1-K manual pricing. All DB-backed cases run through an in-memory
sqlite SessionLocal (the root conftest forces the Windows Selector loop).
"""

from __future__ import annotations

import asyncio
import os
from typing import Any
from uuid import uuid4

import byte_api.services as svc
import pytest
from byte_api.config import get_settings
from byte_api.db import SessionLocal, engine, init_db
from byte_api.models import ByteAlias, ByteModelConnection, ByteProviderModel, ByteSessionMemory, Organization
from byte_api.schemas import ChatRequest


@pytest.fixture(scope="module", autouse=True)
def _ensure_schema() -> None:
    asyncio.run(init_db())


@pytest.fixture(autouse=True)
def _fresh_engine_pool() -> None:
    asyncio.run(engine.dispose())


def _tools(n: int) -> list[dict[str, Any]]:
    # Verbose schemas so the gate (max_k=6) would actually compress/drop without the carve-out.
    return [
        {
            "type": "function",
            "function": {
                "name": f"tool_{i}",
                "description": f"Tool number {i} that performs a distinct multi-step operation with several parameters.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "alpha": {"type": "string", "description": "first parameter for the operation"},
                        "beta": {"type": "integer", "description": "second parameter controlling iteration count"},
                        "gamma": {"type": "boolean", "description": "third parameter toggling a behaviour"},
                    },
                    "required": ["alpha"],
                },
            },
        }
        for i in range(n)
    ]


async def _fresh_org(session: Any) -> Any:
    # A unique org per test so the org-wide clear-all path stays isolated under -n auto.
    org = Organization(name=f"rt-org-{uuid4().hex[:8]}")
    session.add(org)
    await session.commit()
    await session.refresh(org)
    return org


# ---------------------------------------------------------------------------
# P1-A agentic tool carve-out
# ---------------------------------------------------------------------------


def test_agentic_carveout_keeps_all_tools_uncompressed() -> None:
    os.environ["BYTE_AGENTIC_TOOL_CARVEOUT"] = "1"
    get_settings.cache_clear()
    try:
        tools = _tools(12)
        payload = {"tools": list(tools)}
        request = ChatRequest(model="byte-default", messages=[{"role": "user", "content": "use the right tool"}], tools=tools, tool_choice="auto")
        optimizations: dict[str, Any] = {}
        svc._apply_tool_contract(payload, request, optimizations)
        metrics = optimizations["tool_contract_metrics"]
        assert metrics["status"] == "agentic_carve_out"
        assert metrics["tools_before"] == 12
        assert metrics["tools_after"] == 12
        assert metrics["schema_tokens_avoided"] == 0
        # The payload's tools are untouched (no cap, no compression).
        assert payload["tools"] == tools
    finally:
        os.environ.pop("BYTE_AGENTIC_TOOL_CARVEOUT", None)
        get_settings.cache_clear()


def test_agentic_carveout_required_choice_also_preserved() -> None:
    os.environ["BYTE_AGENTIC_TOOL_CARVEOUT"] = "1"
    get_settings.cache_clear()
    try:
        tools = _tools(9)
        payload = {"tools": list(tools)}
        request = ChatRequest(model="byte-default", messages=[{"role": "user", "content": "pick a tool"}], tools=tools, tool_choice="required")
        optimizations: dict[str, Any] = {}
        svc._apply_tool_contract(payload, request, optimizations)
        assert optimizations["tool_contract_metrics"]["status"] == "agentic_carve_out"
        assert payload["tools"] == tools
    finally:
        os.environ.pop("BYTE_AGENTIC_TOOL_CARVEOUT", None)
        get_settings.cache_clear()


def test_no_tools_request_still_gates_normally() -> None:
    os.environ["BYTE_AGENTIC_TOOL_CARVEOUT"] = "1"
    get_settings.cache_clear()
    try:
        payload: dict[str, Any] = {"tools": []}
        request = ChatRequest(model="byte-default", messages=[{"role": "user", "content": "no tools here"}])
        optimizations: dict[str, Any] = {}
        svc._apply_tool_contract(payload, request, optimizations)
        # Empty tools -> skipped (carve-out never engages without a tools list).
        assert optimizations["tool_contract_metrics"]["status"] == "skipped"
    finally:
        os.environ.pop("BYTE_AGENTIC_TOOL_CARVEOUT", None)
        get_settings.cache_clear()


def test_carveout_disabled_reverts_to_gating() -> None:
    os.environ["BYTE_AGENTIC_TOOL_CARVEOUT"] = "0"
    # Toolspace (now default 'active') supersedes the legacy narrowing gate; turn it off
    # so the legacy gate is the path under test here.
    os.environ["BYTE_TOOLSPACE_MODE"] = "off"
    get_settings.cache_clear()
    try:
        tools = _tools(12)
        payload = {"tools": list(tools)}
        request = ChatRequest(model="byte-default", messages=[{"role": "user", "content": "use the weather tool for Paris"}], tools=tools, tool_choice="auto")
        optimizations: dict[str, Any] = {}
        svc._apply_tool_contract(payload, request, optimizations)
        status = optimizations["tool_contract_metrics"]["status"]
        # With the carve-out OFF the gate runs again: it optimizes (caps to max_k) or, if that does not
        # help, passes through -- either way it is NOT the carve-out status.
        assert status != "agentic_carve_out"
        assert status in {"optimized", "passthrough", "preserved"}
    finally:
        os.environ.pop("BYTE_AGENTIC_TOOL_CARVEOUT", None)
        os.environ.pop("BYTE_TOOLSPACE_MODE", None)
        get_settings.cache_clear()


# ---------------------------------------------------------------------------
# 1.pdf #1b agentic tool-contract telemetry
# ---------------------------------------------------------------------------


def test_tool_contract_telemetry_fields_on_agentic_carveout() -> None:
    os.environ["BYTE_AGENTIC_TOOL_CARVEOUT"] = "1"
    get_settings.cache_clear()
    try:
        tools = _tools(10)
        payload = {"tools": list(tools)}
        request = ChatRequest(model="byte-default", messages=[{"role": "user", "content": "pick a tool"}], tools=tools, tool_choice="auto")
        optimizations: dict[str, Any] = {}
        svc._apply_tool_contract(payload, request, optimizations)
        m = optimizations["tool_contract_metrics"]
        assert m["status"] == "agentic_carve_out"
        # The four new telemetry keys are present and coherent on the carve-out path.
        assert m["tools_received"] == 10
        assert m["tools_forwarded"] == 10
        assert m["agentic_passthrough"] is True
        assert m["tool_gate_skipped"] is True
    finally:
        os.environ.pop("BYTE_AGENTIC_TOOL_CARVEOUT", None)
        get_settings.cache_clear()


def test_tool_contract_telemetry_fields_when_gate_optimizes() -> None:
    # With the carve-out OFF, a large verbose tools list is actively gated: agentic_passthrough is
    # False and tool_gate_skipped is False (the gate did real work), and tools_forwarded shrinks.
    os.environ["BYTE_AGENTIC_TOOL_CARVEOUT"] = "0"
    get_settings.cache_clear()
    try:
        tools = _tools(12)
        payload = {"tools": list(tools)}
        request = ChatRequest(model="byte-default", messages=[{"role": "user", "content": "use tool_0 for the alpha operation"}], tools=tools, tool_choice="auto")
        optimizations: dict[str, Any] = {}
        svc._apply_tool_contract(payload, request, optimizations)
        m = optimizations["tool_contract_metrics"]
        assert m["agentic_passthrough"] is False
        assert m["tools_received"] == 12
        if m["status"] == "optimized":
            assert m["tool_gate_skipped"] is False
            assert m["tools_forwarded"] <= 12
        else:
            # passthrough/preserved still expose the keys with tool_gate_skipped True.
            assert m["tool_gate_skipped"] is True
    finally:
        os.environ.pop("BYTE_AGENTIC_TOOL_CARVEOUT", None)
        get_settings.cache_clear()


def test_tool_contract_telemetry_fields_when_no_tools() -> None:
    payload: dict[str, Any] = {}
    request = ChatRequest(model="byte-default", messages=[{"role": "user", "content": "no tools"}])
    optimizations: dict[str, Any] = {}
    svc._apply_tool_contract(payload, request, optimizations)
    m = optimizations["tool_contract_metrics"]
    assert m["status"] == "skipped"
    assert m["tools_received"] == 0
    assert m["tools_forwarded"] == 0
    assert m["agentic_passthrough"] is False
    assert m["tool_gate_skipped"] is True


# ---------------------------------------------------------------------------
# 1.pdf #1a agentic output-cap carve (savings cap skipped, hard cap still applies)
# ---------------------------------------------------------------------------


def test_agentic_output_budget_skips_savings_cap() -> None:
    os.environ["BYTE_AGENTIC_TOOL_CARVEOUT"] = "1"
    get_settings.cache_clear()
    try:
        # short_answer + max_savings would normally cap max_tokens to 160. With tools + auto choice the
        # savings cap is skipped so a large tool-call JSON response is not truncated.
        request = ChatRequest(
            model="byte-default",
            messages=[{"role": "user", "content": "look up the weather"}],
            tools=_tools(2),
            tool_choice="auto",
            max_tokens=8000,
        )
        payload: dict[str, Any] = {"model_ref": "gpt-4o", "max_tokens": 8000}
        optimizations: dict[str, Any] = {"preset": "max_savings", "intent_class": "short_answer", "output_bound": True, "output_contract_compiler": True}
        svc._apply_output_budget_shaping(payload, request, optimizations)
        assert optimizations["output_governor_metrics"]["status"] == "agentic_carve_out"
        assert optimizations["output_budget_state"] == "agentic_carve_out"
        # max_tokens is NOT lowered to the savings cap (160); it stays at the requested value.
        assert payload["max_tokens"] == 8000
    finally:
        os.environ.pop("BYTE_AGENTIC_TOOL_CARVEOUT", None)
        get_settings.cache_clear()


def test_agentic_output_budget_hard_cap_still_applies() -> None:
    # The BYTE-3 model HARD cap is independent of the savings carve-out: an over-cap max_tokens on a
    # tool turn is still clamped to the model's output cap (the savings cap is skipped, the hard cap is not).
    os.environ["BYTE_AGENTIC_TOOL_CARVEOUT"] = "1"
    get_settings.cache_clear()
    try:
        request = ChatRequest(
            model="byte-default",
            messages=[{"role": "user", "content": "call a tool"}],
            tools=_tools(2),
            tool_choice="auto",
            max_tokens=50000,
        )
        payload: dict[str, Any] = {"model_ref": "gpt-4o", "max_tokens": 50000}
        optimizations: dict[str, Any] = {"preset": "max_savings", "intent_class": "short_answer", "output_bound": True, "output_contract_compiler": True}
        # Savings shaping is skipped (carve-out)...
        svc._apply_output_budget_shaping(payload, request, optimizations)
        assert payload["max_tokens"] == 50000
        # ...but the hard cap still clamps the over-cap value to the model's output ceiling.
        svc._clamp_max_tokens_to_model_cap(payload, optimizations)
        assert payload["max_tokens"] == 16_384
        assert optimizations["max_tokens_clamp_metrics"]["status"] == "clamped"
    finally:
        os.environ.pop("BYTE_AGENTIC_TOOL_CARVEOUT", None)
        get_settings.cache_clear()


def test_non_agentic_output_budget_still_caps() -> None:
    # Never-worse the other direction: a NON-tool short-answer request is still savings-capped as before.
    os.environ["BYTE_AGENTIC_TOOL_CARVEOUT"] = "1"
    get_settings.cache_clear()
    try:
        request = ChatRequest(
            model="byte-default",
            messages=[{"role": "user", "content": "what is 2+2"}],
            max_tokens=8000,
        )
        payload: dict[str, Any] = {"model_ref": "gpt-4o", "max_tokens": 8000}
        optimizations: dict[str, Any] = {"preset": "max_savings", "intent_class": "short_answer", "output_bound": True, "output_contract_compiler": True}
        svc._apply_output_budget_shaping(payload, request, optimizations)
        assert optimizations["output_governor_metrics"]["status"] != "agentic_carve_out"
        # short_answer + max_savings caps to 160.
        assert payload["max_tokens"] == 160
    finally:
        os.environ.pop("BYTE_AGENTIC_TOOL_CARVEOUT", None)
        get_settings.cache_clear()


def test_carveout_skips_cascade_probe() -> None:
    os.environ["BYTE_AGENTIC_TOOL_CARVEOUT"] = "1"
    get_settings.cache_clear()
    try:

        async def _run() -> Any:
            async with SessionLocal() as session:
                org = await svc.ensure_org(session)
                request = ChatRequest(
                    model="byte-default",
                    messages=[{"role": "user", "content": "call a tool"}],
                    tools=_tools(3),
                    tool_choice="auto",
                )
                optimizations: dict[str, Any] = {"router_cascade": True}
                return await svc._cascade_probe(session, request=request, alias=_alias(), org_id=org.id, optimizations=optimizations, decision=None), optimizations

        result, optimizations = asyncio.run(_run())
        assert result is None
        assert optimizations.get("cascade_state") == "agentic_carve_out"
    finally:
        os.environ.pop("BYTE_AGENTIC_TOOL_CARVEOUT", None)
        get_settings.cache_clear()


def _alias(alias: str = "byte-alias") -> ByteAlias:
    return ByteAlias(alias=alias, input_price_per_million=1.0, output_price_per_million=2.0, enabled=True)


# ---------------------------------------------------------------------------
# P1-C non-chat preflight
# ---------------------------------------------------------------------------


def test_non_chat_pinned_alias_rejected() -> None:
    async def _run() -> str:
        async with SessionLocal() as session:
            org = await svc.ensure_org(session)
            endpoint = await svc.create_endpoint(session, "img-ep", "https://images.test/v1", "secret", "byte_generative", org_id=org.id)
            await svc.create_alias(session, endpoint.id, "img-alias", "gpt-image-1", 0.1, 0.2, org_id=org.id)
            request = ChatRequest(model="img-alias", messages=[{"role": "user", "content": "draw a cat"}])
            try:
                await svc.prepare_chat_payload(session, request, "byte", org_id=org.id)
            except ValueError as exc:
                return str(exc)
            return "no-error"

    assert asyncio.run(_run()) == "BYTE_NON_CHAT_MODEL_NOT_ALLOWED"


def test_chat_pinned_alias_passes_preflight() -> None:
    async def _run() -> bool:
        async with SessionLocal() as session:
            org = await svc.ensure_org(session)
            endpoint = await svc.create_endpoint(session, "chat-ep", "https://chat.test/v1", "secret", "byte_compatible", org_id=org.id)
            await svc.create_alias(session, endpoint.id, "chat-alias", "gpt-4o-mini", 0.1, 0.2, org_id=org.id)
            request = ChatRequest(model="chat-alias", messages=[{"role": "user", "content": "hello"}])
            prepared = await svc.prepare_chat_payload(session, request, "byte", org_id=org.id)
            return prepared is not None

    assert asyncio.run(_run()) is True


# ---------------------------------------------------------------------------
# P1-E scoped session-memory clear
# ---------------------------------------------------------------------------


def _seed_memory(session: Any, org_id: int, session_id: str, fact_key: str) -> ByteSessionMemory:
    row = ByteSessionMemory(
        id=f"mem-{session_id}-{fact_key}",
        org_id=org_id,
        user_id="",
        session_id=session_id,
        scope_hash=f"scope-{session_id}",
        fact_key=fact_key,
        fact_cipher="x",
    )
    session.add(row)
    return row


def test_clear_one_session_only() -> None:
    async def _run() -> tuple[int, int]:
        async with SessionLocal() as session:
            org = await _fresh_org(session)
            _seed_memory(session, org.id, "sess-a", "k1")
            _seed_memory(session, org.id, "sess-b", "k2")
            await session.commit()
            cleared = await svc.clear_session_memory(session, org.id, None, session_id="sess-a")
            await session.commit()
            from sqlalchemy import func, select
            remaining = int((await session.execute(select(func.count(ByteSessionMemory.id)).where(ByteSessionMemory.org_id == org.id))).scalar_one() or 0)
            return cleared["session_memory"], remaining

    cleared, remaining = asyncio.run(_run())
    assert cleared == 1
    assert remaining == 1


def test_clear_all_sessions() -> None:
    async def _run() -> tuple[int, int]:
        async with SessionLocal() as session:
            org = await _fresh_org(session)
            _seed_memory(session, org.id, "sess-c", "k1")
            _seed_memory(session, org.id, "sess-d", "k2")
            await session.commit()
            cleared = await svc.clear_session_memory(session, org.id, None, all_sessions=True)
            await session.commit()
            from sqlalchemy import func, select
            remaining = int((await session.execute(select(func.count(ByteSessionMemory.id)).where(ByteSessionMemory.org_id == org.id))).scalar_one() or 0)
            return cleared["session_memory"], remaining

    cleared, remaining = asyncio.run(_run())
    assert cleared == 2
    assert remaining == 0


def test_clear_neither_is_noop() -> None:
    async def _run() -> tuple[int, int]:
        async with SessionLocal() as session:
            org = await _fresh_org(session)
            _seed_memory(session, org.id, "sess-e", "k1")
            _seed_memory(session, org.id, "sess-f", "k2")
            await session.commit()
            cleared = await svc.clear_session_memory(session, org.id, None)
            await session.commit()
            from sqlalchemy import func, select
            remaining = int((await session.execute(select(func.count(ByteSessionMemory.id)).where(ByteSessionMemory.org_id == org.id))).scalar_one() or 0)
            return cleared["session_memory"], remaining

    cleared, remaining = asyncio.run(_run())
    assert cleared == 0
    assert remaining == 2


# ---------------------------------------------------------------------------
# P1-K manual pricing
# ---------------------------------------------------------------------------


async def _seed_provider_model(session: Any, org_id: int, *, with_alias: bool = True) -> tuple[int, int | None]:
    suffix = uuid4().hex[:8]
    alias_name = f"price-alias-{suffix}"
    connection = ByteModelConnection(
        org_id=org_id, label=f"price-conn-{suffix}", base_url_cipher="x", secret_cipher="y",
        adapter_profile="byte_compatible", status="connected",
    )
    session.add(connection)
    await session.commit()
    await session.refresh(connection)
    alias_id: int | None = None
    if with_alias:
        alias = ByteAlias(org_id=org_id, endpoint_id=0, alias=alias_name, model_cipher="m", input_price_per_million=0.0, output_price_per_million=0.0, enabled=True)
        session.add(alias)
        await session.commit()
        await session.refresh(alias)
        alias_id = alias.id
    model = ByteProviderModel(
        org_id=org_id, connection_id=connection.id, alias_id=alias_id,
        model_id="some-model", byte_alias=alias_name, display_label="Some Model",
        enabled=True, compare_enabled=False, pricing_status="pending",
    )
    session.add(model)
    await session.commit()
    await session.refresh(model)
    return model.id, alias_id


def test_manual_pricing_flips_to_verified_and_compare_eligible() -> None:
    async def _run() -> dict[str, Any]:
        async with SessionLocal() as session:
            org = await svc.ensure_org(session)
            model_id, alias_id = await _seed_provider_model(session, org.id, with_alias=True)
            updated = await svc.update_provider_model(
                session, org.id, model_id,
                input_price_per_million=3.0, output_price_per_million=6.0, compare_enabled=True,
            )
            alias = await session.get(ByteAlias, alias_id) if alias_id else None
            return {
                "pricing_status": updated.pricing_status,
                "input": updated.input_price_per_million,
                "output": updated.output_price_per_million,
                "compare_enabled": updated.compare_enabled,
                "snapshot_id": updated.price_snapshot_id,
                "alias_input": alias.input_price_per_million if alias else None,
                "alias_output": alias.output_price_per_million if alias else None,
            }

    out = asyncio.run(_run())
    assert out["pricing_status"] == "verified"
    assert out["input"] == 3.0 and out["output"] == 6.0
    assert out["compare_enabled"] is True
    assert out["snapshot_id"]
    assert out["alias_input"] == 3.0 and out["alias_output"] == 6.0


def test_one_sided_price_does_not_verify() -> None:
    async def _run() -> str:
        async with SessionLocal() as session:
            org = await svc.ensure_org(session)
            model_id, _ = await _seed_provider_model(session, org.id, with_alias=False)
            updated = await svc.update_provider_model(
                session, org.id, model_id,
                input_price_per_million=3.0, output_price_per_million=None,
            )
            return updated.pricing_status

    # One-sided price is ignored: status stays pending (manual override needs BOTH sides).
    assert asyncio.run(_run()) == "pending"


def test_zero_price_does_not_verify_and_compare_rejected() -> None:
    async def _run() -> str:
        async with SessionLocal() as session:
            org = await svc.ensure_org(session)
            model_id, _ = await _seed_provider_model(session, org.id, with_alias=False)
            try:
                await svc.update_provider_model(
                    session, org.id, model_id,
                    input_price_per_million=0.0, output_price_per_million=0.0, compare_enabled=True,
                )
            except ValueError as exc:
                return str(exc)
            return "no-error"

    # Zero prices do not verify, so turning compare on is still rejected.
    assert asyncio.run(_run()) == "BYTE_MODEL_PRICE_PENDING"
