"""End-to-end voice intake test using a mocked native bridge.

Drives `byte_voice_intake.ingest` through preflight → silence_gate →
fingerprint → router → bridge (mocked) → clean → confidence → persist
→ dominance.record_voice_route. Mocking the bridge keeps the test fast
and deterministic; the real bridge is unit-covered separately by the
native_adapters tests.
"""

from __future__ import annotations

import asyncio
import io
import wave
from uuid import uuid4

import numpy as np
import pytest
from byte_api.crypto import encrypt_text
from byte_api.db import SessionLocal, engine, init_db
from byte_api.models import (
    Base,
    ByteAttachment,
    ByteEndpoint,
    ByteModelConnection,
    ByteOptimizationSettings,
    ByteProviderModel,
    ByteVoiceFingerprint,
    ByteVoiceRouteDecision,
    ByteVoiceSegment,
    ByteVoiceTranscript,
    Organization,
)
from byte_audio import intake as voice_intake
from byte_audio import native_bridge as voice_native_bridge
from sqlalchemy import select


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


async def _seed_attachment_and_voice_connection(org_id: int) -> ByteAttachment:
    attachment_id = uuid4().hex
    sample_rate = 16_000
    samples = (np.sin(np.linspace(0, 2 * np.pi * 220, sample_rate * 2)) * 14_000).astype(np.int16)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(samples.tobytes())
    raw = buffer.getvalue()

    async with SessionLocal() as session:
        attachment = ByteAttachment(
            id=attachment_id,
            org_id=org_id,
            user_id="",
            filename="byte-test.wav",
            mime_type="audio/wav",
            file_kind="audio",
            size_bytes=len(raw),
            content_sha256=uuid4().hex,
            status="extracting",
        )
        session.add(attachment)
        endpoint = ByteEndpoint(
            org_id=org_id,
            label=f"endpoint-{uuid4().hex[:6]}",
            endpoint_cipher=encrypt_text("https://api.openai.com/v1"),
            secret_cipher=encrypt_text("byte-test-secret"),
            adapter_profile="byte_compatible",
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
            adapter_profile="byte_compatible",
            status="ready",
            secret_last4="cret",
        )
        session.add(connection)
        await session.flush()
        provider_model = ByteProviderModel(
            org_id=org_id,
            connection_id=connection.id,
            alias_id=None,
            model_id="whisper-1",
            byte_alias=f"byte-{org_id}-whisper-1",
            display_label="whisper-1",
            enabled=True,
            compare_enabled=False,
            pricing_status="verified",
            price_snapshot_id="",
            input_price_per_million=0.006,
            output_price_per_million=0.006,
            currency="USD",
            context_window=0,
        )
        session.add(provider_model)
        await session.commit()
        await session.refresh(attachment)
    return attachment, raw


def test_intake_runs_full_pipeline_with_mocked_bridge(monkeypatch: pytest.MonkeyPatch) -> None:
    org_id = _bootstrap_org()
    attachment, raw_audio = asyncio.run(_seed_attachment_and_voice_connection(org_id))

    async def fake_transcribe(**kwargs):  # type: ignore[no-untyped-def]
        return voice_native_bridge.VoiceTranscribeResult(
            text="hello byte. this is a test.",
            language="en",
            segments=[
                voice_native_bridge.VoiceSegmentPayload(seq=0, start_ms=0, end_ms=1500, text="hello byte.", confidence=0.95),
                voice_native_bridge.VoiceSegmentPayload(seq=1, start_ms=1500, end_ms=3000, text="this is a test.", confidence=0.55),
            ],
            provider_latency_ms=420,
            raw={"language": "en"},
        )

    monkeypatch.setattr(voice_intake.voice_native_bridge, "transcribe", fake_transcribe)

    async def go() -> None:
        async with SessionLocal() as session:
            refreshed = await session.get(ByteAttachment, attachment.id)
            result = await voice_intake.ingest(session, attachment=refreshed, audio_bytes=raw_audio)
            await session.commit()

        assert result.ok is True
        assert result.tier_chosen == 1
        assert result.provider_chosen.endswith("whisper-1")
        assert result.segment_count >= 1
        assert result.spoken_ms > 0

        async with SessionLocal() as session:
            transcripts = list((await session.execute(select(ByteVoiceTranscript).where(ByteVoiceTranscript.attachment_id == attachment.id))).scalars())
            assert len(transcripts) == 1
            transcript = transcripts[0]
            assert transcript.language == "en"
            assert transcript.model_tier == "provider_cheap"
            segments = list((await session.execute(select(ByteVoiceSegment).where(ByteVoiceSegment.transcript_id == transcript.id))).scalars())
            kept = [s for s in segments if not s.is_hallucination_filtered]
            assert kept, "expected at least one kept segment"
            # Confidence gate flags the 0.55-confidence segment for rescore
            flagged = [s for s in kept if s.needs_rescore]
            assert flagged, "expected the low-confidence segment to be flagged"

            fingerprints = list((await session.execute(select(ByteVoiceFingerprint).where(ByteVoiceFingerprint.org_id == org_id))).scalars())
            assert len(fingerprints) == 1

            decisions = list((await session.execute(select(ByteVoiceRouteDecision).where(ByteVoiceRouteDecision.attachment_id == attachment.id))).scalars())
            assert decisions, "expected a route decision row"

            ptr = await session.get(ByteAttachment, attachment.id)
            assert ptr.voice_transcript_id == transcript.id
            assert ptr.voice_tier_last == 1

    asyncio.run(go())


def test_intake_tier_zero_hits_fingerprint_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """Re-running intake on the same bytes serves from the fingerprint cache and never calls the bridge."""

    org_id = _bootstrap_org()
    attachment, raw_audio = asyncio.run(_seed_attachment_and_voice_connection(org_id))

    call_count = {"n": 0}

    async def fake_transcribe(**kwargs):  # type: ignore[no-untyped-def]
        call_count["n"] += 1
        return voice_native_bridge.VoiceTranscribeResult(
            text="hello byte",
            language="en",
            segments=[voice_native_bridge.VoiceSegmentPayload(seq=0, start_ms=0, end_ms=2000, text="hello byte", confidence=0.95)],
            provider_latency_ms=420,
            raw={},
        )

    monkeypatch.setattr(voice_intake.voice_native_bridge, "transcribe", fake_transcribe)

    async def go() -> None:
        async with SessionLocal() as session:
            refreshed = await session.get(ByteAttachment, attachment.id)
            first = await voice_intake.ingest(session, attachment=refreshed, audio_bytes=raw_audio)
            await session.commit()
            assert first.ok and not first.fingerprint_reused

            refreshed2 = await session.get(ByteAttachment, attachment.id)
            second = await voice_intake.ingest(session, attachment=refreshed2, audio_bytes=raw_audio)
            await session.commit()
            assert second.ok
            assert second.fingerprint_reused is True
            assert second.tier_chosen == 0
            assert call_count["n"] == 1  # bridge called only on the first run

    asyncio.run(go())


def _set_segment_reuse_flag(org_id: int, enabled: bool) -> None:
    async def go() -> None:
        async with SessionLocal() as session:
            row = (
                await session.execute(select(ByteOptimizationSettings).where(ByteOptimizationSettings.org_id == org_id))
            ).scalar_one_or_none()
            if row is None:
                session.add(ByteOptimizationSettings(org_id=org_id, voice_segment_reuse_enabled=enabled))
            else:
                row.voice_segment_reuse_enabled = enabled
            await session.commit()

    asyncio.run(go())


def test_intake_segment_reuse_flag_off_always_transcribes_but_keeps_fingerprint(monkeypatch: pytest.MonkeyPatch) -> None:
    """voice_segment_reuse off: Tier-0 lookups are skipped (the bridge is billed both
    times) but the fingerprint row is still persisted so reuse resumes on re-enable."""

    org_id = _bootstrap_org()
    attachment, raw_audio = asyncio.run(_seed_attachment_and_voice_connection(org_id))
    _set_segment_reuse_flag(org_id, False)

    call_count = {"n": 0}

    async def fake_transcribe(**kwargs):  # type: ignore[no-untyped-def]
        call_count["n"] += 1
        return voice_native_bridge.VoiceTranscribeResult(
            text="hello byte",
            language="en",
            segments=[voice_native_bridge.VoiceSegmentPayload(seq=0, start_ms=0, end_ms=2000, text="hello byte", confidence=0.95)],
            provider_latency_ms=420,
            raw={},
        )

    monkeypatch.setattr(voice_intake.voice_native_bridge, "transcribe", fake_transcribe)

    async def go() -> None:
        async with SessionLocal() as session:
            refreshed = await session.get(ByteAttachment, attachment.id)
            first = await voice_intake.ingest(session, attachment=refreshed, audio_bytes=raw_audio)
            await session.commit()
            assert first.ok and not first.fingerprint_reused

            refreshed2 = await session.get(ByteAttachment, attachment.id)
            second = await voice_intake.ingest(session, attachment=refreshed2, audio_bytes=raw_audio)
            await session.commit()
            assert second.ok
            assert second.fingerprint_reused is False
            assert second.tier_chosen == 1
            assert call_count["n"] == 2  # bridge billed both times — no Tier-0 reuse

            fingerprints = list((await session.execute(select(ByteVoiceFingerprint).where(ByteVoiceFingerprint.org_id == org_id))).scalars())
            assert len(fingerprints) == 1  # still ONE row (updated in place), ready for re-enable
            assert fingerprints[0].transcript_id == second.transcript_id

    asyncio.run(go())

    # Re-enable: the very next ingest of the same bytes serves Tier-0 from the kept fingerprint.
    _set_segment_reuse_flag(org_id, True)

    async def reuse_resumes() -> None:
        async with SessionLocal() as session:
            refreshed = await session.get(ByteAttachment, attachment.id)
            third = await voice_intake.ingest(session, attachment=refreshed, audio_bytes=raw_audio)
            await session.commit()
            assert third.ok
            assert third.fingerprint_reused is True
            assert third.tier_chosen == 0
            assert call_count["n"] == 2  # no new bridge call

    asyncio.run(reuse_resumes())


def test_intake_segment_reuse_flag_on_explicit_row_serves_tier0(monkeypatch: pytest.MonkeyPatch) -> None:
    org_id = _bootstrap_org()
    attachment, raw_audio = asyncio.run(_seed_attachment_and_voice_connection(org_id))
    _set_segment_reuse_flag(org_id, True)

    call_count = {"n": 0}

    async def fake_transcribe(**kwargs):  # type: ignore[no-untyped-def]
        call_count["n"] += 1
        return voice_native_bridge.VoiceTranscribeResult(
            text="hello byte",
            language="en",
            segments=[voice_native_bridge.VoiceSegmentPayload(seq=0, start_ms=0, end_ms=2000, text="hello byte", confidence=0.95)],
            provider_latency_ms=420,
            raw={},
        )

    monkeypatch.setattr(voice_intake.voice_native_bridge, "transcribe", fake_transcribe)

    async def go() -> None:
        async with SessionLocal() as session:
            refreshed = await session.get(ByteAttachment, attachment.id)
            first = await voice_intake.ingest(session, attachment=refreshed, audio_bytes=raw_audio)
            await session.commit()
            assert first.ok and not first.fingerprint_reused

            refreshed2 = await session.get(ByteAttachment, attachment.id)
            second = await voice_intake.ingest(session, attachment=refreshed2, audio_bytes=raw_audio)
            await session.commit()
            assert second.ok
            assert second.fingerprint_reused is True
            assert second.tier_chosen == 0
            assert call_count["n"] == 1

    asyncio.run(go())


def test_intake_probe_path_runs_without_breaking_ingest(monkeypatch: pytest.MonkeyPatch) -> None:
    """When the sampler fires, the probe path (real shadow baselines) executes but
    is strictly best-effort: it must never break transcript persistence. The probe
    runs in its OWN session/transaction, so on SQLite it cannot commit while
    ingest's transaction is still open — which is exactly the isolation that
    protects ingest (on Postgres both persist independently). The probe-row write
    itself is unit-tested in test_byte_av_dominance; here we assert the integration
    is safe and the path is exercised."""
    from byte_api import byte_av_dominance

    org_id = _bootstrap_org()
    attachment, raw_audio = asyncio.run(_seed_attachment_and_voice_connection(org_id))

    async def fake_transcribe(**kwargs):  # type: ignore[no-untyped-def]
        return voice_native_bridge.VoiceTranscribeResult(
            text="hello byte. this is a test.",
            language="en",
            segments=[voice_native_bridge.VoiceSegmentPayload(seq=0, start_ms=0, end_ms=1500, text="hello byte.", confidence=0.95)],
            provider_latency_ms=420,
            raw={},
        )

    shadow_calls = {"n": 0}

    async def fake_shadow(selection, audio_bytes, filename):  # type: ignore[no-untyped-def]
        shadow_calls["n"] += 1
        return ("hello byte. this is a test.", 700)

    monkeypatch.setattr(voice_intake.voice_native_bridge, "transcribe", fake_transcribe)
    monkeypatch.setattr(byte_av_dominance, "should_probe", lambda: True)
    monkeypatch.setattr(byte_av_dominance, "_shadow_transcribe", fake_shadow)

    async def go() -> None:
        async with SessionLocal() as session:
            refreshed = await session.get(ByteAttachment, attachment.id)
            result = await voice_intake.ingest(session, attachment=refreshed, audio_bytes=raw_audio)
            await session.commit()
        assert result.ok is True
        # The probe path was exercised (single-model shadow baseline attempted)...
        assert shadow_calls["n"] >= 1
        # ...and ingest persisted the transcript regardless of the probe outcome.
        async with SessionLocal() as session:
            transcripts = list(
                (await session.execute(select(ByteVoiceTranscript).where(ByteVoiceTranscript.attachment_id == attachment.id))).scalars()
            )
            assert len(transcripts) == 1

    asyncio.run(go())


def _set_silence_gate_flag(org_id: int, enabled: bool) -> None:
    async def go() -> None:
        async with SessionLocal() as session:
            row = (
                await session.execute(select(ByteOptimizationSettings).where(ByteOptimizationSettings.org_id == org_id))
            ).scalar_one_or_none()
            if row is None:
                session.add(ByteOptimizationSettings(org_id=org_id, voice_silence_gate_enabled=enabled))
            else:
                row.voice_silence_gate_enabled = enabled
            await session.commit()

    asyncio.run(go())


def test_intake_silence_gate_flag_off_sends_original_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    """voice_silence_gate off: the provider receives the ORIGINAL bytes (no trim),
    no trim cost delta is booked, and the route decision says the gate was disabled."""

    org_id = _bootstrap_org()
    attachment, _ = asyncio.run(_seed_attachment_and_voice_connection(org_id))
    _set_silence_gate_flag(org_id, False)

    # Half speech, half silence — the gate WOULD trim this when enabled.
    sample_rate = 16_000
    speech = (np.sin(np.linspace(0, 2 * np.pi * 220, sample_rate)) * 14_000).astype(np.int16)
    silence = np.zeros(sample_rate, dtype=np.int16)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(np.concatenate([speech, silence]).tobytes())
    raw = buffer.getvalue()

    received: list[bytes] = []

    async def fake_transcribe(**kwargs):  # type: ignore[no-untyped-def]
        received.append(kwargs["audio_bytes"])
        return voice_native_bridge.VoiceTranscribeResult(
            text="hello byte",
            language="en",
            segments=[voice_native_bridge.VoiceSegmentPayload(seq=0, start_ms=0, end_ms=900, text="hello byte", confidence=0.95)],
            provider_latency_ms=120,
            raw={},
        )

    monkeypatch.setattr(voice_intake.voice_native_bridge, "transcribe", fake_transcribe)

    async def go() -> None:
        async with SessionLocal() as session:
            refreshed = await session.get(ByteAttachment, attachment.id)
            result = await voice_intake.ingest(session, attachment=refreshed, audio_bytes=raw)
            await session.commit()
        assert result.ok is True
        assert result.diagnostics.get("silence_gate") == "disabled"
        # Original (untrimmed) bytes shipped to the provider.
        assert received and received[0] == raw

        async with SessionLocal() as session:
            decisions = list((await session.execute(
                select(ByteVoiceRouteDecision).where(
                    ByteVoiceRouteDecision.attachment_id == attachment.id,
                    ByteVoiceRouteDecision.tier_chosen >= 1,
                )
            )).scalars())
            assert decisions
            assert decisions[-1].dominance_status == "disabled"
            assert decisions[-1].cost_delta_usd == 0.0

    asyncio.run(go())


def test_intake_skips_silence_only_audio() -> None:
    org_id = _bootstrap_org()
    attachment, _ = asyncio.run(_seed_attachment_and_voice_connection(org_id))

    sample_rate = 16_000
    silence = np.zeros(sample_rate, dtype=np.int16)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(silence.tobytes())
    raw = buffer.getvalue()

    async def go() -> None:
        async with SessionLocal() as session:
            refreshed = await session.get(ByteAttachment, attachment.id)
            result = await voice_intake.ingest(session, attachment=refreshed, audio_bytes=raw)
            assert result.ok is False
            assert result.skipped_reason == "silence_only"

    asyncio.run(go())
