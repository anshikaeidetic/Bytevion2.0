from __future__ import annotations

import asyncio
from typing import Any
from uuid import uuid4

import byte_api.services as services
from byte_api.crypto import encrypt_text
from byte_api.db import SessionLocal, init_db
from byte_api.engine_wiring import (
    PROVIDER_FALLBACK_BACKEND,
    _decrypt_config,
    ensure_provider_fallback_from_enabled_alias,
    org_fallback_slug,
)
from byte_api.models import ByteAlias, ByteEndpoint, Organization
from byte_api.services import create_alias, create_endpoint


async def _fresh_org(session) -> Organization:
    """A dedicated org per test. The shared sqlite test DB never resets, so isolating each
    test under a fresh org keeps the org_fallback_slug (which is globally unique on
    ByteEngineProfile.slug) and the enabled-alias selection deterministic."""
    org = Organization(name="Engine Wiring Test", slug=f"engine-wiring-{uuid4().hex[:8]}")
    session.add(org)
    await session.flush()
    return org


def test_decrypt_config_empty_and_garbage_return_empty() -> None:
    # Empty short-circuits to "" (line 22); non-cipher text raises inside decrypt_text and is
    # swallowed by the except path (lines 23-24).
    assert _decrypt_config("") == ""
    assert _decrypt_config("not-a-real-fernet-token") == ""


def test_no_enabled_alias_returns_none() -> None:
    async def run() -> None:
        await init_db()
        async with SessionLocal() as session:
            org = await _fresh_org(session)
            # No aliases at all for this org -> selection loop finds nothing (line 81).
            result = await ensure_provider_fallback_from_enabled_alias(session, org.id)
            assert result is None

    asyncio.run(run())


def test_usable_alias_creates_ready_profile() -> None:
    async def run() -> None:
        await init_db()
        async with SessionLocal() as session:
            org = await _fresh_org(session)
            endpoint = await create_endpoint(
                session,
                f"ew-ep-{uuid4().hex[:8]}",
                "https://provider.test/v1/",
                "sk-secret-value",
                "byte_compatible",
                org_id=org.id,
            )
            alias_name = f"ew-alias-{uuid4().hex[:8]}"
            await create_alias(session, endpoint.id, alias_name, "model-ref", 0.1, 0.2, org_id=org.id)

            # A usable enabled alias (endpoint + model + secret all decrypt non-empty) creates a
            # brand-new ByteEngineProfile (lines 92-93) and returns it ready.
            profile = await ensure_provider_fallback_from_enabled_alias(session, org.id)
            assert profile is not None
            assert profile.slug == org_fallback_slug(org.id)
            assert profile.auto_alias == alias_name
            assert profile.status == "ready"
            assert profile.backend == PROVIDER_FALLBACK_BACKEND
            # Trailing slash on the endpoint URL is stripped before it lands on the profile.
            assert profile.provider_base_url == "https://provider.test/v1"

    asyncio.run(run())


def test_exclude_alias_skips_only_alias_returns_none() -> None:
    async def run() -> None:
        await init_db()
        async with SessionLocal() as session:
            org = await _fresh_org(session)
            endpoint = await create_endpoint(
                session,
                f"ew-ep-{uuid4().hex[:8]}",
                "https://provider.test/v1",
                "sk-secret-value",
                "byte_compatible",
                org_id=org.id,
            )
            alias_name = f"ew-alias-{uuid4().hex[:8]}"
            await create_alias(session, endpoint.id, alias_name, "model-ref", 0.1, 0.2, org_id=org.id)

            # The only enabled alias is excluded (line 70) -> nothing else to select -> None.
            result = await ensure_provider_fallback_from_enabled_alias(
                session, org.id, exclude_alias=alias_name
            )
            assert result is None

    asyncio.run(run())


def test_missing_endpoint_row_is_skipped_then_next_alias_selected() -> None:
    async def run() -> None:
        await init_db()
        async with SessionLocal() as session:
            org = await _fresh_org(session)
            endpoint = await create_endpoint(
                session,
                f"ew-ep-{uuid4().hex[:8]}",
                "https://provider.test/v1",
                "sk-secret-value",
                "byte_compatible",
                org_id=org.id,
            )
            # Cheapest alias first in the price-ordered scan, but its endpoint_id points at a row
            # that does not exist -> session.get returns None -> `endpoint is None: continue` (line 73).
            broken_name = f"ew-broken-{uuid4().hex[:8]}"
            broken = ByteAlias(
                org_id=org.id,
                endpoint_id=10_000_000,  # no such ByteEndpoint row
                alias=broken_name,
                model_cipher=encrypt_text("model-ref"),
                input_price_per_million=0.01,
                output_price_per_million=0.01,
                enabled=True,
            )
            session.add(broken)
            await session.flush()
            assert await session.get(ByteEndpoint, broken.endpoint_id) is None

            # A pricier-but-usable alias so the scan still lands on a valid selection after the skip.
            good_name = f"ew-good-{uuid4().hex[:8]}"
            await create_alias(session, endpoint.id, good_name, "model-ref", 0.5, 0.5, org_id=org.id)

            profile = await ensure_provider_fallback_from_enabled_alias(session, org.id)
            assert profile is not None
            assert profile.auto_alias == good_name
            assert profile.status == "ready"

    asyncio.run(run())


def test_ready_provider_fallbacks_does_not_commit_request_session(monkeypatch: Any) -> None:
    async def run() -> None:
        await init_db()
        async with SessionLocal() as session:
            org = await _fresh_org(session)
            primary_endpoint = await create_endpoint(
                session,
                f"ew-primary-{uuid4().hex[:8]}",
                "https://primary.provider.test/v1",
                "sk-primary-value",
                "byte_compatible",
                org_id=org.id,
            )
            fallback_endpoint = await create_endpoint(
                session,
                f"ew-fallback-{uuid4().hex[:8]}",
                "https://fallback.provider.test/v1",
                "sk-fallback-value",
                "byte_compatible",
                org_id=org.id,
            )
            primary_name = f"ew-primary-{uuid4().hex[:8]}"
            fallback_name = f"ew-fallback-{uuid4().hex[:8]}"
            await create_alias(session, primary_endpoint.id, primary_name, "primary-model", 0.5, 0.5, org_id=org.id)
            await create_alias(session, fallback_endpoint.id, fallback_name, "fallback-model", 0.1, 0.1, org_id=org.id)

            async def fail_commit() -> None:
                raise AssertionError("fallback readiness must not commit the live request session")

            monkeypatch.setattr(session, "commit", fail_commit)
            profiles = await services._ready_provider_fallbacks(
                session,
                org.id,
                primary_name,
                failed_endpoint_url="https://primary.provider.test/v1",
            )
            assert profiles
            assert profiles[0][1]["alias"] == fallback_name
            assert profiles[0][1]["alias_snapshot"]["alias"] == fallback_name

    asyncio.run(run())
