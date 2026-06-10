"""Sweep over byte_video stubs / thin wrappers to clear the coverage floor."""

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
from byte_video import (
    chapters as video_chapters,
)
from byte_video import (
    embed_index as video_embed_index,
)
from byte_video import (
    measure as video_measure,
)
from byte_video import (
    provider_arb as video_provider_arb,
)
from byte_video import (
    stream_memory as video_stream_memory,
)
from byte_video import (
    token_compactor as video_token_compactor,
)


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


def test_embed_index_stubs_are_noops() -> None:
    async def go() -> None:
        await video_embed_index.upsert_scene_embedding(
            org_id=1,
            scene=video_embed_index.SceneVector(scene_id=1, scene_ordinal=0, model_tag="x", dim=4, vector=b"\x00"),
        )
        matches = await video_embed_index.search(org_id=1, attachment_id="x", question="hello")
        assert matches == []

    asyncio.run(go())


def test_stream_memory_ring_buffer_capacity() -> None:
    memory = video_stream_memory.StreamMemory(capacity=2)
    memory.remember(video_stream_memory.StreamMemoryEntry(scene_ordinal=0, summary="a", timestamp_ms=0))
    memory.remember(video_stream_memory.StreamMemoryEntry(scene_ordinal=1, summary="b", timestamp_ms=1))
    memory.remember(video_stream_memory.StreamMemoryEntry(scene_ordinal=2, summary="c", timestamp_ms=2))
    assert len(memory) == 2
    entries = memory.recent()
    assert [e.scene_ordinal for e in entries] == [1, 2]
    assert [e.scene_ordinal for e in memory.recent(limit=1)] == [2]


def test_token_compactor_respects_target_budget() -> None:
    scenes = [
        video_token_compactor.SceneSummary(scene_ordinal=i, start_ms=i * 10_000, end_ms=(i + 1) * 10_000, motion_band="low", summary="x" * 80)
        for i in range(20)
    ]
    compacted = video_token_compactor.compact(chapter_titles=["intro", "body"], scenes=scenes, target_tokens=200)
    assert compacted.total_tokens_estimate <= 220  # tolerance for chapter titles
    assert len(compacted.scenes) <= len(scenes)
    assert compacted.chapters == ["intro", "body"]


def test_token_compactor_tokens_estimate_matches_canonical() -> None:
    from byte_api.byte_utils import approx_tokens

    assert video_token_compactor._tokens_estimate("") == 0
    # Canonical rounding is max(1, (len+3)//4) — "xxxxx" (5 chars) is 2 tokens, not 1.
    assert video_token_compactor._tokens_estimate("xxxxx") == 2
    for sample in ("", "a", "xxxxx", "x" * 80):
        assert video_token_compactor._tokens_estimate(sample) == approx_tokens(sample)


def test_token_compactor_render_lists_chapters_then_scene_lines() -> None:
    scenes = [
        video_token_compactor.SceneSummary(
            scene_ordinal=0,
            start_ms=0,
            end_ms=10_000,
            motion_band="low",
            summary="speaker introduces byte",
            frames=[video_token_compactor.FrameCaption(scene_ordinal=0, timestamp_ms=2_000, caption="title card", ocr_text="byte gateway")],
        ),
        video_token_compactor.SceneSummary(scene_ordinal=1, start_ms=10_000, end_ms=20_000, motion_band="low", summary=""),
    ]
    compacted = video_token_compactor.compact(chapter_titles=["intro", ""], scenes=scenes, target_tokens=512)
    rendered = video_token_compactor.render(compacted)
    lines = rendered.splitlines()
    # Chapters first (blank titles dropped), then scene spans in start_ms order.
    assert lines[0] == "intro"
    assert lines[1] == "[0-10000ms] speaker introduces byte"
    assert "  2000ms: title card" in lines
    assert "  2000ms ocr: byte gateway" in lines
    # A summary-less scene renders its bare span line.
    assert lines[-1] == "[10000-20000ms]"


def test_token_compactor_render_empty_is_empty_string() -> None:
    compacted = video_token_compactor.compact(chapter_titles=[], scenes=[], target_tokens=128)
    assert video_token_compactor.render(compacted) == ""


def test_measure_record_route_persists_row() -> None:
    org_id = _bootstrap_org()
    _ = org_id

    async def go() -> None:
        async with SessionLocal() as session:
            row = await video_measure.record_route(
                session,
                video_measure.VideoRouteRecord(
                    request_id=None,
                    attachment_id="att-xyz",
                    chosen_tier=2,
                    chosen_provider="byte_compatible",
                    question_class="visual",
                    transcript_confidence=0.4,
                    ocr_density=0.2,
                    motion_density=0.3,
                    frames_uploaded=4,
                    tokens_avoided=2_400,
                    decision_reason="default_small_vlm",
                ),
            )
            assert row.id is not None
            probe = await video_measure.record_quality_probe(
                session,
                video_measure.VideoQualityProbeRecord(
                    attachment_id="att-xyz",
                    question_hash="hash",
                    byte_route="byte_video_router",
                    baseline_route="naive_upload",
                    byte_cost_usd=0.012,
                    baseline_cost_usd=0.080,
                    byte_latency_ms=2_400,
                    baseline_latency_ms=12_000,
                    accuracy_state="equivalent",
                    dominance_status="win",
                ),
            )
            assert probe.dominance_status == "win"

    asyncio.run(go())


async def _seed_vision_connection(org_id: int, model_id: str, *, adapter_profile: str = "byte_generative") -> int:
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
                input_price_per_million=0.15,
                output_price_per_million=0.15,
                currency="USD",
                context_window=0,
            )
        )
        await session.commit()
        return int(connection.id)


def test_video_provider_arb_picks_vision_capable_or_returns_failure() -> None:
    org_id = _bootstrap_org()

    async def go() -> None:
        async with SessionLocal() as session:
            failure = await video_provider_arb.choose(session, org_id=org_id, tier=2)
            assert isinstance(failure, video_provider_arb.VideoProviderFailure)
            assert failure.reason == "no_vision_capable_connection"

    asyncio.run(go())

    asyncio.run(_seed_vision_connection(org_id, "gemini-1.5-flash"))

    async def go2() -> None:
        async with SessionLocal() as session:
            choice = await video_provider_arb.choose(session, org_id=org_id, tier=2)
            assert isinstance(choice, video_provider_arb.VideoProviderChoice)
            assert "gemini" in choice.model_ref.lower()
            assert choice.reason == "cheapest_vision_capable"

    asyncio.run(go2())


def test_chapter_dataclass_exports_scene_input() -> None:
    assert video_chapters.SceneInput is video_chapters._SceneInput  # public re-export
