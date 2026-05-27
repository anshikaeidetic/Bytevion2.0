"""byte_image_provider_arb integration test against a SQLite-backed session.

Mirrors test_byte_video_sweep's pattern for the analogous video module.
"""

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
from byte_image import provider_arb as image_provider_arb


def _bootstrap_org() -> int:
    async def setup() -> int:
        await init_db()
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with SessionLocal() as session:
            org = Organization(name=f"prov-{uuid4().hex[:8]}", slug=f"prov-{uuid4().hex[:8]}")
            session.add(org)
            await session.commit()
            await session.refresh(org)
            return int(org.id)

    return asyncio.run(setup())


async def _seed_vision_connection(
    org_id: int,
    model_id: str,
    *,
    adapter_profile: str = "byte_generative",
    input_price_per_million: float = 0.15,
) -> int:
    async with SessionLocal() as session:
        endpoint = ByteEndpoint(
            org_id=org_id,
            label=f"endpoint-{uuid4().hex[:6]}",
            endpoint_cipher=encrypt_text("https://generativelanguage.googleapis.com/v1beta"),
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
            base_url_cipher=encrypt_text("https://generativelanguage.googleapis.com/v1beta"),
            secret_cipher=encrypt_text("byte-test-secret"),
            adapter_profile=adapter_profile,
            status="ready",
            secret_last4="cret",
        )
        session.add(connection)
        await session.flush()
        session.add(
            ByteProviderModel(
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
                input_price_per_million=input_price_per_million,
                output_price_per_million=input_price_per_million,
                currency="USD",
                context_window=0,
            )
        )
        await session.commit()
        return int(connection.id)


def test_choose_returns_failure_when_no_vision_capable_model() -> None:
    org_id = _bootstrap_org()

    async def go() -> None:
        async with SessionLocal() as session:
            result = await image_provider_arb.choose(session, org_id=org_id, tier=2)
            assert isinstance(result, image_provider_arb.ImageProviderFailure)
            assert result.reason == "no_vision_capable_connection"

    asyncio.run(go())


def test_choose_picks_cheapest_for_tier_2() -> None:
    org_id = _bootstrap_org()
    asyncio.run(_seed_vision_connection(org_id, "gemini-1.5-flash", input_price_per_million=0.10))
    asyncio.run(_seed_vision_connection(org_id, "gpt-4o-mini", adapter_profile="byte_compatible", input_price_per_million=0.30))

    async def go() -> None:
        async with SessionLocal() as session:
            choice = await image_provider_arb.choose(session, org_id=org_id, tier=2)
            assert isinstance(choice, image_provider_arb.ImageProviderChoice)
            assert choice.reason == "cheapest_vision_capable"
            assert "gemini" in choice.model_ref.lower()
            assert choice.input_price_per_million == 0.10
            assert choice.adapter_profile == "byte_generative"

    asyncio.run(go())


def test_choose_escalates_to_second_cheapest_for_tier_3() -> None:
    org_id = _bootstrap_org()
    asyncio.run(_seed_vision_connection(org_id, "gemini-1.5-flash", input_price_per_million=0.10))
    asyncio.run(_seed_vision_connection(org_id, "gpt-4o-mini", adapter_profile="byte_compatible", input_price_per_million=0.30))

    async def go() -> None:
        async with SessionLocal() as session:
            choice = await image_provider_arb.choose(session, org_id=org_id, tier=3)
            assert isinstance(choice, image_provider_arb.ImageProviderChoice)
            assert choice.reason == "second_cheapest_for_spatial_detail"
            assert "gpt-4o" in choice.model_ref.lower()

    asyncio.run(go())


def test_choose_returns_only_candidate_when_just_one_exists_even_at_tier_3() -> None:
    org_id = _bootstrap_org()
    asyncio.run(_seed_vision_connection(org_id, "gemini-1.5-flash"))

    async def go() -> None:
        async with SessionLocal() as session:
            choice = await image_provider_arb.choose(session, org_id=org_id, tier=3)
            assert isinstance(choice, image_provider_arb.ImageProviderChoice)
            # Only one candidate => `cheapest_vision_capable` even for tier 3.
            assert choice.reason == "cheapest_vision_capable"

    asyncio.run(go())


def test_baseline_user_default_picks_strongest_enabled_vision_model() -> None:
    org_id = _bootstrap_org()
    asyncio.run(_seed_vision_connection(org_id, "gemini-1.5-flash", input_price_per_million=0.10))
    asyncio.run(_seed_vision_connection(org_id, "gpt-4o", adapter_profile="byte_compatible", input_price_per_million=2.50))

    async def go() -> None:
        async with SessionLocal() as session:
            choice = await image_provider_arb.baseline_user_default(session, org_id=org_id)
            assert isinstance(choice, image_provider_arb.ImageProviderChoice)
            assert choice.reason == "baseline_user_strongest"
            assert choice.input_price_per_million == 2.50

    asyncio.run(go())


def test_baseline_user_default_returns_failure_when_no_models() -> None:
    org_id = _bootstrap_org()

    async def go() -> None:
        async with SessionLocal() as session:
            result = await image_provider_arb.baseline_user_default(session, org_id=org_id)
            assert isinstance(result, image_provider_arb.ImageProviderFailure)
            assert result.reason == "no_vision_capable_connection"

    asyncio.run(go())
