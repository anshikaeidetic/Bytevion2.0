"""byte_voice_intake — top-level orchestration for the audio pipeline.

Pipeline:
  1. preflight  (PyAV mono / 16 kHz / loudness)
  2. silence gate  (amplitude RMS spans)
  3. acoustic fingerprint  (SimHash + Tier-0 cache hit)
  4. router.choose_tier  (cheapest user-wired alias)
  5. native_bridge.transcribe  (provider call)
  6. clean + confidence gate  (drop hallucinations, flag low-confidence)
  7. persist  (ByteVoiceTranscript + ByteVoiceSegment + ByteVoiceFingerprint)
  8. dominance.record_voice_route  (per-tier route decision)

Returns a `VoiceIngestResult` so callers (notably the attachment background
task) can short-circuit to the legacy path if `BYTE_NATIVE_VOICE_UNSUPPORTED`
or `no_voice_capable_connection` comes back.
"""

from __future__ import annotations

import contextlib
import io
import json
import wave
from dataclasses import dataclass, field
from time import perf_counter
from uuid import uuid4

import numpy as np
from byte_api import byte_av_dominance
from byte_api.byte_utils import approx_tokens
from byte_api.crypto import encrypt_text
from byte_api.models import ByteAttachment, ByteOptimizationSettings, ByteVoiceFingerprint, ByteVoiceSegment, ByteVoiceTranscript
from byte_api.native_adapters import ByteNativeError
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from . import clean as voice_clean
from . import confidence as voice_confidence
from . import dominance as voice_dominance
from . import fingerprint as voice_fingerprint
from . import native_bridge as voice_native_bridge
from . import preflight as voice_preflight
from . import silence_gate as voice_silence_gate
from .router import VoiceRouteFailure, choose_tier


@dataclass(slots=True)
class VoiceIngestResult:
    ok: bool
    transcript_id: str = ""
    segment_count: int = 0
    spoken_ms: int = 0
    duration_ms: int = 0
    tier_chosen: int = -1
    provider_chosen: str = ""
    skipped_reason: str = ""
    fingerprint_reused: bool = False
    diagnostics: dict[str, str] = field(default_factory=dict)


async def ingest(
    session: AsyncSession,
    *,
    attachment: ByteAttachment,
    audio_bytes: bytes,
) -> VoiceIngestResult:
    org_id = int(attachment.org_id)
    started_ms = int(perf_counter() * 1000)

    # Org optimization flags — fetched ONCE per ingest and shared by the Tier-0
    # reuse gate (step 3) and the dominance-probe opt-out (step 8). Missing row
    # means defaults (everything on).
    opt_settings = (
        await session.execute(
            select(ByteOptimizationSettings).where(ByteOptimizationSettings.org_id == org_id)
        )
    ).scalar_one_or_none()
    segment_reuse_enabled = opt_settings is None or bool(getattr(opt_settings, "voice_segment_reuse_enabled", True))
    silence_gate_enabled = opt_settings is None or bool(getattr(opt_settings, "voice_silence_gate_enabled", True))

    # 1. Preflight (PyAV decode). An arbitrary upload can fail to decode any
    # number of ways (PyAV/FFmpeg errors, bad containers); this boundary turns
    # any decode failure into a clean skip so the caller falls back to legacy.
    try:
        prep = voice_preflight.preflight(audio_bytes)
    except Exception as exc:
        return VoiceIngestResult(ok=False, skipped_reason="preflight_failed", diagnostics={"error": str(exc)[:240]})

    # 2. Silence gate. Spans are always computed (spoken_ms is a stat); with the org
    # toggle off the gate never ACTS — no silence-only skip, no trim, no span cleaning.
    spans = voice_silence_gate.trim(prep.pcm, sample_rate=prep.sample_rate)
    spoken_ms = voice_silence_gate.total_spoken_ms(spans)
    if silence_gate_enabled and spoken_ms <= 0:
        return VoiceIngestResult(ok=False, skipped_reason="silence_only", duration_ms=prep.duration_ms)

    # 3. Acoustic fingerprint + Tier-0 cache hit. With `voice_segment_reuse` off the
    # lookups are skipped entirely (always transcribe), but the fingerprint is still
    # computed and persisted below so reuse resumes the moment the flag is re-enabled.
    acoustic = voice_fingerprint.fingerprint(prep.pcm, sample_rate=prep.sample_rate)

    # 3a. Fuzzy SimHash lookup — catches same content in different encodings/bitrates.
    # Query candidates sharing the same bucket (indexed), then compute exact Hamming
    # distance. Threshold of 8/256 bits (~3%) treats near-duplicates as cache hits
    # and avoids a full provider transcription call. Duration must also corroborate:
    # a coincidental sub-8-bit collision between two DIFFERENT recordings would serve
    # the wrong transcript, but the same content re-encoded keeps the same duration.
    if segment_reuse_enabled:
        _bucket_candidates = (
            await session.execute(
                select(ByteVoiceFingerprint).where(
                    ByteVoiceFingerprint.org_id == org_id,
                    ByteVoiceFingerprint.simhash_bucket == acoustic.bucket,
                )
            )
        ).scalars().all()
        _dur_tolerance_ms = max(250, int(prep.duration_ms * 0.02))
        for _candidate in _bucket_candidates:
            if abs(int(_candidate.duration_ms or 0) - prep.duration_ms) > _dur_tolerance_ms:
                continue
            if voice_fingerprint.hamming_distance(acoustic.bits, _candidate.acoustic_fingerprint) <= 8:
                await _bump_attachment_voice_pointer(session, attachment, transcript_id=_candidate.transcript_id, tier=0, duration_ms=prep.duration_ms, fingerprint=_candidate.content_sha256)
                await voice_dominance.record_voice_route(
                    session,
                    voice_dominance.RouteDecisionRecord(
                        request_id=None,
                        attachment_id=attachment.id,
                        tier_chosen=0,
                        provider_chosen="byte_fingerprint_cache",
                        provider_latency_ms=0,
                        byte_overhead_ms=int(perf_counter() * 1000) - started_ms,
                        dominance_status="win",
                    ),
                )
                return VoiceIngestResult(
                    ok=True,
                    transcript_id=_candidate.transcript_id,
                    spoken_ms=spoken_ms,
                    duration_ms=prep.duration_ms,
                    tier_chosen=0,
                    provider_chosen="byte_fingerprint_cache",
                    fingerprint_reused=True,
                )

    # The exact-sha row is fetched even when reuse is off: the fingerprint upsert
    # below must update it in place (unique per org+sha) instead of inserting a dup.
    content_sha = voice_fingerprint.content_sha256(audio_bytes)
    existing_fp = (
        await session.execute(
            select(ByteVoiceFingerprint).where(
                ByteVoiceFingerprint.org_id == org_id,
                ByteVoiceFingerprint.content_sha256 == content_sha,
            )
        )
    ).scalar_one_or_none()
    if segment_reuse_enabled and existing_fp is not None:
        await _bump_attachment_voice_pointer(session, attachment, transcript_id=existing_fp.transcript_id, tier=0, duration_ms=prep.duration_ms, fingerprint=content_sha)
        await voice_dominance.record_voice_route(
            session,
            voice_dominance.RouteDecisionRecord(
                request_id=None,
                attachment_id=attachment.id,
                tier_chosen=0,
                provider_chosen="byte_fingerprint_cache",
                provider_latency_ms=0,
                byte_overhead_ms=int(perf_counter() * 1000) - started_ms,
                dominance_status="win",
            ),
        )
        return VoiceIngestResult(
            ok=True,
            transcript_id=existing_fp.transcript_id,
            spoken_ms=spoken_ms,
            duration_ms=prep.duration_ms,
            tier_chosen=0,
            provider_chosen="byte_fingerprint_cache",
            fingerprint_reused=True,
        )

    # 4. Tier selection
    selection = await choose_tier(session, org_id=org_id, duration_ms=prep.duration_ms)
    if isinstance(selection, VoiceRouteFailure):
        return VoiceIngestResult(ok=False, skipped_reason=selection.reason, duration_ms=prep.duration_ms, diagnostics={"detail": selection.detail})

    # 5. Native bridge call — use silence-trimmed audio so provider only bills
    # for speech. Skip re-encoding only when silence is negligible (>98% spoken)
    # because the overhead outweighs the tiny billing difference. With the org
    # toggle off the original bytes ship untouched.
    spoken_ratio = spoken_ms / max(1, prep.duration_ms)
    if not silence_gate_enabled or spoken_ratio > 0.98:
        provider_bytes = audio_bytes
        provider_filename = attachment.filename or "audio.wav"
        trim_applied = False
    else:
        provider_bytes = _spans_to_wav(prep.pcm, spans, prep.sample_rate)
        provider_filename = "audio.wav"
        trim_applied = True
    try:
        bridge_result = await voice_native_bridge.transcribe(
            base_url=selection.base_url,
            secret_key=selection.secret_key,
            adapter_profile=selection.adapter_profile,
            model_ref=selection.model_ref,
            audio_bytes=provider_bytes,
            filename=provider_filename,
        )
    except ByteNativeError as exc:
        return VoiceIngestResult(
            ok=False,
            skipped_reason=exc.code,
            duration_ms=prep.duration_ms,
            tier_chosen=selection.tier,
            provider_chosen=selection.provider_alias,
            diagnostics={"detail": exc.detail[:240] if exc.detail else ""},
        )

    # 6. Clean + confidence. Trimmed audio puts provider timestamps in the
    # concatenated-spans timeline; map them back to ORIGINAL coordinates first so
    # the silence-span check is valid and persisted start/end are original-timeline.
    raw_segments = [
        voice_clean.SegmentLike(seq=s.seq, start_ms=s.start_ms, end_ms=s.end_ms, text=s.text, confidence=s.confidence)
        for s in bridge_result.segments
    ]
    if trim_applied:
        raw_segments = _segments_to_original_timeline(raw_segments, spans)
    silence_spans = (
        [(span.start_ms, span.end_ms) for span in _silence_spans_complement(prep.duration_ms, spans)]
        if silence_gate_enabled
        else []
    )
    cleaned = voice_clean.clean(raw_segments, silence_spans_ms=silence_spans)
    verdict = voice_confidence.evaluate(cleaned.kept)

    # 7. Persist transcript + segments + fingerprint. The version continues any prior
    # transcript chain for this attachment — with segment reuse disabled the same
    # attachment can legitimately be re-transcribed, and (attachment_id, version)
    # is unique.
    prior_version = (
        await session.execute(
            select(func.max(ByteVoiceTranscript.transcript_version)).where(ByteVoiceTranscript.attachment_id == attachment.id)
        )
    ).scalar_one_or_none() or 0
    transcript_id = uuid4().hex
    transcript = ByteVoiceTranscript(
        id=transcript_id,
        attachment_id=attachment.id,
        org_id=org_id,
        transcript_version=int(prior_version) + 1,
        language=bridge_result.language or "",
        duration_ms=prep.duration_ms,
        spoken_ms=spoken_ms,
        model_tier=_tier_label(selection.tier),
        model_ref=selection.model_ref,
        # wer_estimate is intentionally NOT set: it stays at the schema default until
        # a wer_shadow probe actually measures it — never an asserted zero.
        confidence_mean=verdict.confidence_mean,
        confidence_min=verdict.confidence_min,
        hallucination_score=cleaned.hallucination_score,
        segment_count=len(cleaned.kept),
        transcript_text_cipher=encrypt_text(bridge_result.text or ""),
        token_estimate=_token_estimate(bridge_result.text or ""),
    )
    session.add(transcript)
    await session.flush()

    flagged_seqs = set(verdict.flagged_segment_seqs)
    for segment in cleaned.kept:
        session.add(
            ByteVoiceSegment(
                transcript_id=transcript_id,
                seq=segment.seq,
                start_ms=segment.start_ms,
                end_ms=segment.end_ms,
                text_cipher=encrypt_text(segment.text),
                confidence=segment.confidence,
                is_hallucination_filtered=False,
                needs_rescore=segment.seq in flagged_seqs,
                word_timings_json="[]",
            )
        )
    for dropped in cleaned.dropped:
        session.add(
            ByteVoiceSegment(
                transcript_id=transcript_id,
                seq=dropped.seq,
                start_ms=dropped.start_ms,
                end_ms=dropped.end_ms,
                text_cipher=encrypt_text(dropped.text),
                confidence=dropped.confidence,
                is_hallucination_filtered=True,
                needs_rescore=False,
                word_timings_json="[]",
            )
        )
    # Fingerprint upsert: with reuse disabled the same bytes can be re-transcribed, so an
    # existing (org, sha) row is repointed at the newest transcript instead of duplicated.
    if existing_fp is not None:
        existing_fp.acoustic_fingerprint = acoustic.bits
        existing_fp.simhash_bucket = acoustic.bucket
        existing_fp.transcript_id = transcript_id
        existing_fp.duration_ms = prep.duration_ms
    else:
        session.add(
            ByteVoiceFingerprint(
                org_id=org_id,
                content_sha256=content_sha,
                acoustic_fingerprint=acoustic.bits,
                simhash_bucket=acoustic.bucket,
                transcript_id=transcript_id,
                duration_ms=prep.duration_ms,
            )
        )
    await _bump_attachment_voice_pointer(session, attachment, transcript_id=transcript_id, tier=selection.tier, duration_ms=prep.duration_ms, fingerprint=content_sha)

    # 8. Dominance route record.
    # direct_cost = full audio duration billed (what a naive direct call pays).
    # byte_cost   = what was ACTUALLY sent to the provider (trimmed or full).
    # Costs are real USD only when the route carries a real per-minute price;
    # otherwise they persist as 0 with an explicit "unmeasured" verdict (the
    # ranking figure is per-million-token and must never pose as dollars).
    # wer_delta stays at the schema default — no probe measured it here.
    overhead_ms = int(perf_counter() * 1000) - started_ms - bridge_result.provider_latency_ms
    rate = selection.price_per_minute_usd
    if rate is not None and rate > 0:
        full_cost_usd = (prep.duration_ms / 60_000.0) * rate
        byte_cost_usd = (spoken_ms / 60_000.0) * rate if trim_applied else full_cost_usd
        cost_delta = full_cost_usd - byte_cost_usd
        priced_status = "win" if cost_delta > 0.001 else ("loss" if cost_delta < -0.001 else "neutral")
    else:
        full_cost_usd = 0.0
        byte_cost_usd = 0.0
        cost_delta = 0.0
        priced_status = "unmeasured"
    dominance_status = priced_status if silence_gate_enabled else "disabled"
    await voice_dominance.record_voice_route(
        session,
        voice_dominance.RouteDecisionRecord(
            request_id=None,
            attachment_id=attachment.id,
            tier_chosen=selection.tier,
            provider_chosen=selection.provider_alias,
            provider_latency_ms=bridge_result.provider_latency_ms,
            byte_overhead_ms=max(0, overhead_ms),
            direct_cost_estimate_usd=full_cost_usd,
            byte_cost_usd=byte_cost_usd,
            cost_delta_usd=cost_delta,
            latency_delta_ms=0,
            dominance_status=dominance_status,
        ),
    )

    # Sampled dominance proof. The shadow baselines below issue real provider
    # calls (billed to the user), so gate on the 2% sampler first, then honour
    # the per-org av_dominance_probe_enabled opt-out (read from the settings row
    # fetched at the top of ingest) before spending anything.
    if byte_av_dominance.should_probe():
        if opt_settings is None or bool(getattr(opt_settings, "av_dominance_probe_enabled", True)):
            strong_selection = await choose_tier(session, org_id=org_id, duration_ms=prep.duration_ms, slo_class="quality")
            if isinstance(strong_selection, VoiceRouteFailure):
                strong_selection = None
            # A probe failure must never break ingest — the transcript is already persisted.
            with contextlib.suppress(Exception):
                await byte_av_dominance.measure_voice_baselines(
                    org_id=org_id,
                    attachment_id=str(attachment.id),
                    byte_text=bridge_result.text or "",
                    byte_cost_usd=byte_cost_usd,
                    byte_latency_ms=bridge_result.provider_latency_ms,
                    full_audio_bytes=audio_bytes,
                    filename=attachment.filename or "audio.wav",
                    byte_selection=selection,
                    strong_selection=strong_selection,
                    full_duration_ms=prep.duration_ms,
                )

    diagnostics = {"language": bridge_result.language or "", "filtered": str(len(cleaned.dropped))}
    if not silence_gate_enabled:
        diagnostics["silence_gate"] = "disabled"
    return VoiceIngestResult(
        ok=True,
        transcript_id=transcript_id,
        segment_count=len(cleaned.kept),
        spoken_ms=spoken_ms,
        duration_ms=prep.duration_ms,
        tier_chosen=selection.tier,
        provider_chosen=selection.provider_alias,
        diagnostics=diagnostics,
    )


async def _bump_attachment_voice_pointer(session: AsyncSession, attachment: ByteAttachment, *, transcript_id: str, tier: int, duration_ms: int, fingerprint: str) -> None:
    attachment.voice_transcript_id = transcript_id
    attachment.voice_tier_last = tier
    attachment.voice_duration_ms = duration_ms
    attachment.voice_fingerprint = fingerprint
    await session.flush()


def _segments_to_original_timeline(
    segments: list[voice_clean.SegmentLike],
    spans: list[voice_silence_gate.SpokenSpan],
) -> list[voice_clean.SegmentLike]:
    """Map trimmed-audio segment times back to original-audio coordinates.

    The provider transcribed the concatenation of the spoken spans, so its
    timestamps count only spoken milliseconds; each is offset back through the
    span table. Times past the trimmed total clamp to the last span's end.
    """
    if not spans:
        return segments
    ordered = sorted(spans, key=lambda span: span.start_ms)
    table: list[tuple[int, int, int]] = []  # (trimmed_start, original_start, duration)
    cursor = 0
    for span in ordered:
        table.append((cursor, span.start_ms, span.duration_ms))
        cursor += span.duration_ms
    trimmed_total = cursor

    def to_original(ms: int, *, is_end: bool) -> int:
        # A span-boundary instant belongs to the EARLIER span for segment ends and
        # the LATER span for segment starts, so boundary segments stay inside their
        # own spoken span instead of bleeding into the preceding silence.
        clamped = max(0, min(int(ms), trimmed_total))
        for trimmed_start, original_start, duration in table:
            within = clamped <= trimmed_start + duration if is_end else clamped < trimmed_start + duration
            if within:
                return original_start + (clamped - trimmed_start)
        _, last_original_start, last_duration = table[-1]
        return last_original_start + last_duration

    return [
        voice_clean.SegmentLike(
            seq=segment.seq,
            start_ms=to_original(segment.start_ms, is_end=False),
            end_ms=to_original(segment.end_ms, is_end=True),
            text=segment.text,
            confidence=segment.confidence,
        )
        for segment in segments
    ]


def _silence_spans_complement(duration_ms: int, spoken: list[voice_silence_gate.SpokenSpan]) -> list[voice_silence_gate.SpokenSpan]:
    if not spoken:
        return [voice_silence_gate.SpokenSpan(0, duration_ms)]
    silence: list[voice_silence_gate.SpokenSpan] = []
    cursor = 0
    sorted_spans = sorted(spoken, key=lambda s: s.start_ms)
    for span in sorted_spans:
        if span.start_ms > cursor:
            silence.append(voice_silence_gate.SpokenSpan(cursor, span.start_ms))
        cursor = max(cursor, span.end_ms)
    if cursor < duration_ms:
        silence.append(voice_silence_gate.SpokenSpan(cursor, duration_ms))
    return silence


def _tier_label(tier: int) -> str:
    if tier == 0:
        return "fingerprint"
    if tier == 1:
        return "provider_cheap"
    if tier == 2:
        return "provider_strong"
    if tier == 3:
        return "verified"
    return "neutral"


def _token_estimate(text: str) -> int:
    # Canonical gateway estimate (byte_utils.approx_tokens, ceiling-rounded with a
    # 1-token floor); 0 for empty text since this is a stat-only field. The old local
    # len//4 variant drifted from the canonical formula by up to one token.
    return approx_tokens(text) if text else 0


def _spans_to_wav(pcm: np.ndarray, spans: list[voice_silence_gate.SpokenSpan], sample_rate: int) -> bytes:
    """Concatenate spoken spans and encode as 16-bit mono WAV for provider delivery."""
    chunks = [voice_silence_gate.slice_pcm(pcm, span, sample_rate) for span in spans]
    combined = np.concatenate(chunks) if chunks else pcm[:0]
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(combined.tobytes())
    return buf.getvalue()


__all__ = ["VoiceIngestResult", "ingest"]


# Defensive: silence "imported but unused" noise on the json import; the
# diagnostics payload is intentionally string-only today but may serialize
# structured details as Phase 2 evolves.
_ = json
