from __future__ import annotations

import asyncio
from uuid import uuid4

from byte_api.crypto import encrypt_text
from byte_api.db import SessionLocal, engine, init_db
from byte_api.models import (
    Base,
    ByteEndpoint,
    ByteModelConnection,
    ByteProviderModel,
    Organization,
)
from byte_audio.router import VoiceRouteChoice, VoiceRouteFailure, choose_tier


def _bootstrap_org() -> int:
    async def setup() -> int:
        await init_db()
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with SessionLocal() as session:
            org = Organization(name=f"test-{uuid4().hex[:8]}", slug=f"test-{uuid4().hex[:8]}")
            session.add(org)
            await session.commit()
            await session.refresh(org)
            return int(org.id)

    return asyncio.run(setup())


async def _seed_voice_connection(org_id: int, model_id: str, *, adapter_profile: str = "byte_compatible", price: float = 0.006) -> int:
    async with SessionLocal() as session:
        endpoint = ByteEndpoint(
            org_id=org_id,
            label=f"endpoint-{uuid4().hex[:6]}",
            endpoint_cipher=encrypt_text("https://api.openai.com/v1"),
            secret_cipher=encrypt_text("byte-test-secret"),
            adapter_profile=adapter_profile,
            status="ready",
            secret_last4="cret",
        )
        session.add(endpoint)
        await session.flush()
        connection = ByteModelConnection(
            org_id=org_id,
            created_by="",
            endpoint_id=endpoint.id,
            label=f"connection-{uuid4().hex[:6]}",
            base_url_cipher=encrypt_text("https://api.openai.com/v1"),
            secret_cipher=encrypt_text("byte-test-secret"),
            adapter_profile=adapter_profile,
            status="ready",
            secret_last4="cret",
        )
        session.add(connection)
        await session.flush()
        provider_model = ByteProviderModel(
            org_id=org_id,
            connection_id=connection.id,
            alias_id=None,
            model_id=model_id,
            byte_alias=f"byte-{org_id}-{model_id}",
            display_label=model_id,
            enabled=True,
            compare_enabled=False,
            pricing_status="verified",
            price_snapshot_id="",
            input_price_per_million=price,
            output_price_per_million=price,
            currency="USD",
            context_window=0,
        )
        session.add(provider_model)
        await session.commit()
        return int(connection.id)


def test_choose_tier_returns_failure_without_voice_capable_models() -> None:
    org_id = _bootstrap_org()

    async def go() -> None:
        async with SessionLocal() as session:
            result = await choose_tier(session, org_id=org_id, duration_ms=10_000)
            assert isinstance(result, VoiceRouteFailure)
            assert result.reason == "no_voice_capable_connection"

    asyncio.run(go())


def test_choose_tier_picks_cheapest_whisper_model() -> None:
    org_id = _bootstrap_org()
    asyncio.run(_seed_voice_connection(org_id, "whisper-1", price=0.012))
    asyncio.run(_seed_voice_connection(org_id, "whisper-large-v3-turbo", price=0.004))

    async def go() -> None:
        async with SessionLocal() as session:
            result = await choose_tier(session, org_id=org_id, duration_ms=10_000)
            assert isinstance(result, VoiceRouteChoice)
            assert result.tier == 1
            assert "v3-turbo" in result.model_ref

    asyncio.run(go())


def test_choose_tier_promotes_to_tier_2_for_long_form() -> None:
    org_id = _bootstrap_org()
    asyncio.run(_seed_voice_connection(org_id, "whisper-1", price=0.012))
    asyncio.run(_seed_voice_connection(org_id, "whisper-large-v3-turbo", price=0.004))

    async def go() -> None:
        async with SessionLocal() as session:
            result = await choose_tier(session, org_id=org_id, duration_ms=20 * 60 * 1000)
            assert isinstance(result, VoiceRouteChoice)
            assert result.tier == 2

    asyncio.run(go())


def test_choose_tier_rejects_unsupported_adapter_profile() -> None:
    org_id = _bootstrap_org()
    asyncio.run(_seed_voice_connection(org_id, "whisper-1", adapter_profile="byte_messages"))

    async def go() -> None:
        async with SessionLocal() as session:
            result = await choose_tier(session, org_id=org_id, duration_ms=10_000)
            assert isinstance(result, VoiceRouteFailure)
            assert result.reason == "adapter_profile_unsupported_phase_2"

    asyncio.run(go())
