"""Coverage sweep across the lean byte_audio modules that stay thin by design:
dominance (route-decision writer), the live embed_rag trio (embed/query/cosine
graceful degradation), and preflight decode. The rescorer's real logic lives in
test_byte_audio_rescorer.py; Tier-0 reuse is covered by test_byte_audio_intake.py.
"""

from __future__ import annotations

import asyncio
from uuid import uuid4

import numpy as np
from byte_api.db import SessionLocal, engine, init_db
from byte_api.models import Base, Organization
from byte_audio import (
    dominance as voice_dominance,
)
from byte_audio import (
    embed_rag as voice_embed_rag,
)
from byte_audio.preflight import preflight as voice_preflight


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


def test_dominance_record_writes_row() -> None:
    org_id = _bootstrap_org()

    async def go() -> None:
        async with SessionLocal() as session:
            row = await voice_dominance.record_voice_route(
                session,
                voice_dominance.RouteDecisionRecord(
                    request_id=None,
                    attachment_id="att-xyz",
                    tier_chosen=1,
                    provider_chosen="whisper-1",
                    provider_latency_ms=820,
                    byte_overhead_ms=42,
                    direct_cost_estimate_usd=0.003,
                    byte_cost_usd=0.0024,
                    cost_delta_usd=0.0006,
                    latency_delta_ms=80,
                    wer_delta=0.0,
                    dominance_status="partial_win",
                ),
            )
            assert row.id is not None
            assert row.provider_chosen == "whisper-1"
            _ = org_id

    asyncio.run(go())


def test_embed_rag_live_trio_degrades_gracefully() -> None:
    # No local embedder on the test box: embed_segments/embed_query signal the
    # caller to stay on the lexical path; cosine is defensive on bad vectors.
    assert voice_embed_rag.embed_segments([]) == []
    assert voice_embed_rag.embed_query("") is None
    assert voice_embed_rag.embed_query("   ") is None
    assert voice_embed_rag.cosine(None, [1.0]) == 0.0
    assert voice_embed_rag.cosine([1.0, 0.0], [1.0]) == 0.0
    assert voice_embed_rag.cosine([0.0, 0.0], [0.0, 0.0]) == 0.0
    assert voice_embed_rag.cosine([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert voice_embed_rag.cosine([1.0, 0.0], [0.0, 1.0]) == 0.0


def test_preflight_decodes_synthetic_wav_to_mono_16k() -> None:
    import io
    import wave

    sample_rate = 22_050
    samples = (np.sin(np.linspace(0, 2 * np.pi * 440, sample_rate)) * 12_000).astype(np.int16)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(samples.tobytes())
    raw = buffer.getvalue()

    result = voice_preflight(raw)
    assert result.sample_rate == 16_000
    assert result.duration_ms >= 900
    assert result.pcm.dtype == np.int16
    assert result.channels_seen == 1
    assert result.original_sample_rate == sample_rate
