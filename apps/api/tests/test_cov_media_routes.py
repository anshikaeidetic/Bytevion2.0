"""Supplemental coverage for media_routes video helpers + question path.

The existing media_routes test modules cover the voice/image impls and the
optimization/dominance endpoints. This module targets the still-uncovered
video surface — chapters/scenes/keyframes/frame_at/segment_search/route_trace
impls, the keyframe payload + decode helpers, and the full `_video_question_impl`
tier ladder — by calling the module-level async impls directly with a real
sqlite session and seeded rows. External provider/network paths
(`byte_image.provider_arb.choose`, `byte_api.native_adapters.complete`,
`byte_image.preflight.preflight`) are monkeypatched so the tests stay
deterministic and never touch a real model, ffmpeg, or socket.
"""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass
from uuid import uuid4

import pytest
from byte_api import media_routes
from byte_api.crypto import encrypt_text
from byte_api.db import SessionLocal, engine, init_db
from byte_api.media_routes import (
    _decode_keyframe_frames,
    _keyframe_payload,
    _video_chapters_impl,
    _video_frame_at_impl,
    _video_keyframes_impl,
    _video_question_impl,
    _video_route_trace_impl,
    _video_scenes_impl,
    _video_segment_search_impl,
    _video_token_cost_usd,
)
from byte_api.models import (
    Base,
    ByteAttachment,
    ByteVideoChapter,
    ByteVideoKeyframe,
    ByteVideoRouteDecision,
    ByteVideoScene,
    ByteVoiceTranscript,
    Organization,
)
from fastapi import HTTPException


def _bootstrap_org() -> int:
    async def setup() -> int:
        await init_db()
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with SessionLocal() as session:
            org = Organization(name=f"vid-{uuid4().hex[:8]}", slug=f"vid-{uuid4().hex[:8]}")
            session.add(org)
            await session.commit()
            await session.refresh(org)
            return int(org.id)

    return asyncio.run(setup())


def _seed_attachment(session, org_id: int) -> str:
    attachment_id = uuid4().hex
    session.add(
        ByteAttachment(
            id=attachment_id,
            org_id=org_id,
            user_id="",
            filename="byte-test.mp4",
            mime_type="video/mp4",
            file_kind="video",
            size_bytes=4096,
            content_sha256=uuid4().hex,
            status="ready",
        )
    )
    return attachment_id


# --------------------------------------------------------------------------- #
# Fakes for the provider/native paths used by _video_question_impl.            #
# --------------------------------------------------------------------------- #
@dataclass(slots=True)
class _FakeChoice:
    provider_alias: str = "byte_alias_vid"
    provider_label: str = "vid-model"
    adapter_profile: str = "byte_compatible"
    base_url: str = "https://example.invalid"
    secret_key: str = "secret"
    model_ref: str = "vlm-mini"
    reason: str = "test_choice"
    input_price_per_million: float = 2.0


@dataclass(slots=True)
class _FakeNativeResult:
    content: str = "BYTE ANSWER"
    provider_latency_ms: int = 12


class _RecordingComplete:
    def __init__(self, content: str = "BYTE ANSWER") -> None:
        self.content = content
        self.calls: list[dict] = []

    async def __call__(self, payload: dict, timeout_seconds: float = 60.0) -> _FakeNativeResult:
        self.calls.append(payload)
        return _FakeNativeResult(content=self.content)


def _patch_provider_choice(monkeypatch: pytest.MonkeyPatch, choice: object) -> None:
    """Force both provider_arb entrypoints used by the video path to return `choice`.

    `_video_question_impl` imports `byte_image.provider_arb` lazily, so patch the
    source module attributes; the late import resolves to the patched callables.
    """
    from byte_image import provider_arb as image_provider_arb

    async def _choose(session: object, *, org_id: int, tier: int) -> object:
        _ = (session, org_id, tier)
        return choice

    monkeypatch.setattr(image_provider_arb, "choose", _choose)


# --------------------------------------------------------------------------- #
# Video index impls: chapters / scenes / keyframes / frame_at.                 #
# --------------------------------------------------------------------------- #
def test_video_chapters_impl_returns_ordered_chapters_and_404() -> None:
    org_id = _bootstrap_org()

    async def go() -> None:
        async with SessionLocal() as session:
            attachment_id = _seed_attachment(session, org_id)
            session.add(
                ByteVideoChapter(
                    attachment_id=attachment_id,
                    ordinal=0,
                    start_ms=0,
                    end_ms=5_000,
                    title="Intro",
                    summary_cipher=encrypt_text("opening remarks"),
                )
            )
            session.add(
                ByteVideoChapter(
                    attachment_id=attachment_id,
                    ordinal=1,
                    start_ms=5_000,
                    end_ms=9_000,
                    title="Body",
                    summary_cipher="",
                )
            )
            await session.commit()

            payload = await _video_chapters_impl(session, org_id=org_id, attachment_id=attachment_id)
            assert payload["attachment_id"] == attachment_id
            assert [c["ordinal"] for c in payload["chapters"]] == [0, 1]
            assert payload["chapters"][0]["title"] == "Intro"
            assert payload["chapters"][0]["summary"] == "opening remarks"
            assert payload["chapters"][1]["summary"] == ""

            with pytest.raises(HTTPException) as excinfo:
                await _video_chapters_impl(session, org_id=org_id, attachment_id=uuid4().hex)
            assert excinfo.value.status_code == 404
            assert "BYTE_ATTACHMENT_NOT_FOUND" in str(excinfo.value.detail)

    asyncio.run(go())


def test_video_scenes_impl_returns_scene_metrics_and_404() -> None:
    org_id = _bootstrap_org()

    async def go() -> None:
        async with SessionLocal() as session:
            attachment_id = _seed_attachment(session, org_id)
            session.add(
                ByteVideoScene(
                    attachment_id=attachment_id,
                    ordinal=0,
                    start_ms=0,
                    end_ms=3_000,
                    mean_motion=0.2,
                    peak_motion=0.6,
                    keyframe_count=2,
                )
            )
            await session.commit()

            payload = await _video_scenes_impl(session, org_id=org_id, attachment_id=attachment_id)
            assert len(payload["scenes"]) == 1
            scene = payload["scenes"][0]
            assert scene["mean_motion"] == 0.2
            assert scene["peak_motion"] == 0.6
            assert scene["keyframe_count"] == 2

            with pytest.raises(HTTPException) as excinfo:
                await _video_scenes_impl(session, org_id=org_id, attachment_id=uuid4().hex)
            assert excinfo.value.status_code == 404

    asyncio.run(go())


def test_video_keyframes_impl_scene_filter_and_404() -> None:
    org_id = _bootstrap_org()

    async def go() -> None:
        async with SessionLocal() as session:
            attachment_id = _seed_attachment(session, org_id)
            scene = ByteVideoScene(attachment_id=attachment_id, ordinal=0, start_ms=0, end_ms=4_000)
            session.add(scene)
            await session.flush()
            session.add(
                ByteVideoKeyframe(
                    attachment_id=attachment_id,
                    scene_id=scene.id,
                    frame_index=0,
                    timestamp_ms=500,
                    bytes_uri="data:image/jpeg;base64,/9j/AAA",
                    phash_8x8="f" * 16,
                    ocr_text_cipher=encrypt_text("slide one"),
                    blur_score=0.1,
                    width=320,
                    height=240,
                )
            )
            session.add(
                ByteVideoKeyframe(
                    attachment_id=attachment_id,
                    scene_id=scene.id + 999,
                    frame_index=1,
                    timestamp_ms=1_500,
                    bytes_uri="https://cdn.example/frame.jpg",
                    ocr_text_cipher="",
                )
            )
            await session.commit()

            # No scene filter -> both frames, ordered by timestamp.
            payload = await _video_keyframes_impl(session, org_id=org_id, attachment_id=attachment_id, scene_id=None, limit=20)
            assert len(payload["keyframes"]) == 2
            first = payload["keyframes"][0]
            assert first["timestamp_ms"] == 500
            assert first["ocr_text"] == "slide one"
            assert first["phash"] == "f" * 16

            # scene_id filter narrows to the matching scene only.
            filtered = await _video_keyframes_impl(session, org_id=org_id, attachment_id=attachment_id, scene_id=scene.id, limit=20)
            assert len(filtered["keyframes"]) == 1
            assert filtered["keyframes"][0]["timestamp_ms"] == 500

            with pytest.raises(HTTPException) as excinfo:
                await _video_keyframes_impl(session, org_id=org_id, attachment_id=uuid4().hex, scene_id=None, limit=20)
            assert excinfo.value.status_code == 404

    asyncio.run(go())


def test_video_frame_at_impl_nearest_empty_and_404() -> None:
    org_id = _bootstrap_org()

    async def go() -> None:
        async with SessionLocal() as session:
            # Attachment with no keyframes -> frame is None.
            empty_attachment = _seed_attachment(session, org_id)
            await session.commit()
            empty = await _video_frame_at_impl(session, org_id=org_id, attachment_id=empty_attachment, timestamp_ms=1_000)
            assert empty["frame"] is None

            # Attachment with frames -> nearest selected.
            attachment_id = _seed_attachment(session, org_id)
            scene = ByteVideoScene(attachment_id=attachment_id, ordinal=0)
            session.add(scene)
            await session.flush()
            for idx, ts in enumerate((0, 1_000, 5_000)):
                session.add(
                    ByteVideoKeyframe(
                        attachment_id=attachment_id,
                        scene_id=scene.id,
                        frame_index=idx,
                        timestamp_ms=ts,
                    )
                )
            await session.commit()

            payload = await _video_frame_at_impl(session, org_id=org_id, attachment_id=attachment_id, timestamp_ms=1_200)
            assert payload["frame"] is not None
            assert payload["frame"]["timestamp_ms"] == 1_000

            with pytest.raises(HTTPException) as excinfo:
                await _video_frame_at_impl(session, org_id=org_id, attachment_id=uuid4().hex, timestamp_ms=0)
            assert excinfo.value.status_code == 404

    asyncio.run(go())


def test_video_segment_search_impl_matches_empty_and_404() -> None:
    org_id = _bootstrap_org()

    async def go() -> None:
        async with SessionLocal() as session:
            attachment_id = _seed_attachment(session, org_id)
            session.add(
                ByteVideoChapter(
                    attachment_id=attachment_id,
                    ordinal=0,
                    start_ms=0,
                    end_ms=5_000,
                    title="fingerprint design",
                    summary_cipher=encrypt_text("dedup strategy walkthrough"),
                )
            )
            scene = ByteVideoScene(attachment_id=attachment_id, ordinal=0)
            session.add(scene)
            await session.flush()
            session.add(
                ByteVideoKeyframe(
                    attachment_id=attachment_id,
                    scene_id=scene.id,
                    frame_index=0,
                    timestamp_ms=1_000,
                    ocr_text_cipher=encrypt_text("fingerprint slide on screen"),
                )
            )
            # Keyframe with no OCR text is skipped by the search.
            session.add(
                ByteVideoKeyframe(
                    attachment_id=attachment_id,
                    scene_id=scene.id,
                    frame_index=1,
                    timestamp_ms=2_000,
                    ocr_text_cipher="",
                )
            )
            await session.commit()

            payload = await _video_segment_search_impl(
                session, org_id=org_id, attachment_id=attachment_id, payload={"question": "fingerprint dedup", "k": 5}
            )
            kinds = {m["kind"] for m in payload["matches"]}
            assert "chapter" in kinds
            assert "keyframe" in kinds
            for match in payload["matches"]:
                assert match["score"] > 0

            # Empty question -> empty matches, no DB scan needed.
            empty = await _video_segment_search_impl(
                session, org_id=org_id, attachment_id=attachment_id, payload={"question": "   "}
            )
            assert empty["matches"] == []

            with pytest.raises(HTTPException) as excinfo:
                await _video_segment_search_impl(session, org_id=org_id, attachment_id=uuid4().hex, payload={"question": "x"})
            assert excinfo.value.status_code == 404

    asyncio.run(go())


def test_video_route_trace_impl_request_filter_and_404() -> None:
    org_id = _bootstrap_org()

    async def go() -> None:
        async with SessionLocal() as session:
            attachment_id = _seed_attachment(session, org_id)
            session.add(
                ByteVideoRouteDecision(
                    request_id=777,
                    attachment_id=attachment_id,
                    chosen_tier=2,
                    chosen_provider="byte_alias_vid",
                    question_class="visual",
                    transcript_confidence=0.4,
                    ocr_density=0.1,
                    motion_density=0.2,
                    frames_uploaded=3,
                    tokens_avoided=120,
                    decision_reason="small_vlm_window",
                )
            )
            await session.commit()

            payload = await _video_route_trace_impl(session, org_id=org_id, attachment_id=attachment_id, request_id=None)
            assert len(payload["decisions"]) == 1
            decision = payload["decisions"][0]
            assert decision["chosen_tier"] == 2
            assert decision["frames_uploaded"] == 3
            assert decision["tokens_avoided"] == 120

            # Matching request_id keeps the row; non-matching drops it.
            kept = await _video_route_trace_impl(session, org_id=org_id, attachment_id=attachment_id, request_id=777)
            assert len(kept["decisions"]) == 1
            empty = await _video_route_trace_impl(session, org_id=org_id, attachment_id=attachment_id, request_id=12)
            assert empty["decisions"] == []

            with pytest.raises(HTTPException) as excinfo:
                await _video_route_trace_impl(session, org_id=org_id, attachment_id=uuid4().hex, request_id=None)
            assert excinfo.value.status_code == 404

    asyncio.run(go())


# --------------------------------------------------------------------------- #
# Pure / near-pure helpers.                                                    #
# --------------------------------------------------------------------------- #
def test_keyframe_payload_serializes_fields() -> None:
    row = ByteVideoKeyframe(
        attachment_id="a" * 32,
        scene_id=3,
        frame_index=7,
        timestamp_ms=4_200,
        bytes_uri="data:image/jpeg;base64,xxx",
        phash_8x8="9" * 16,
        ocr_text_cipher="",
        blur_score=0.33,
        width=640,
        height=480,
    )
    payload = _keyframe_payload(row)
    assert payload["scene_id"] == 3
    assert payload["frame_index"] == 7
    assert payload["timestamp_ms"] == 4_200
    assert payload["phash"] == "9" * 16
    assert payload["ocr_text"] == ""
    assert payload["width"] == 640


def test_video_token_cost_usd_clamps_and_scales() -> None:
    # 1M tokens at $3/M = $3.
    assert _video_token_cost_usd(3.0, 1_000_000) == pytest.approx(3.0)
    # Negative token counts clamp to zero.
    assert _video_token_cost_usd(3.0, -50) == 0.0
    # Missing price -> zero cost.
    assert _video_token_cost_usd(0.0, 1_000_000) == 0.0


def test_decode_keyframe_frames_handles_each_branch(monkeypatch: pytest.MonkeyPatch) -> None:
    from byte_image import preflight as image_preflight_mod

    @dataclass(slots=True)
    class _PF:
        encoded_bytes: bytes

    def _fake_preflight(data: bytes, sweet: object) -> _PF:
        _ = sweet
        return _PF(encoded_bytes=b"jpeg-" + data[:3])

    monkeypatch.setattr(image_preflight_mod, "preflight", _fake_preflight)

    payload_b64 = base64.b64encode(b"rawframe").decode("ascii")

    class _Row:
        def __init__(self, bytes_uri: str) -> None:
            self.bytes_uri = bytes_uri

    rows = [
        _Row(f"data:image/jpeg;base64,{payload_b64}"),  # inline data URI -> decoded
        _Row("https://cdn.example/frame.jpg"),          # http -> skipped
        _Row(""),                                         # empty -> skipped
        _Row("data:image/jpeg;base64,"),                # empty payload -> skipped (raw None)
        _Row("ciphertext-blob"),                         # non-data -> decrypt fallback raises -> skipped
    ]

    decoded = _decode_keyframe_frames(rows, "byte_compatible")
    assert len(decoded) == 1
    assert decoded[0]["media_type"] == "image/jpeg"
    assert base64.b64decode(decoded[0]["b64"]) == b"jpeg-raw"


# --------------------------------------------------------------------------- #
# _video_question_impl: full tier ladder.                                      #
# --------------------------------------------------------------------------- #
def _seed_video_with_transcript(
    session,
    org_id: int,
    *,
    confidence: float,
    transcript_text: str,
    scenes: int = 1,
) -> str:
    attachment_id = _seed_attachment(session, org_id)
    session.add(
        ByteVoiceTranscript(
            id=uuid4().hex,
            attachment_id=attachment_id,
            org_id=org_id,
            transcript_version=1,
            language="en",
            duration_ms=30_000,
            spoken_ms=20_000,
            model_tier="provider_strong",
            model_ref="whisper-large-v3",
            confidence_mean=confidence,
            confidence_min=confidence,
            hallucination_score=0.0,
            segment_count=1,
            transcript_text_cipher=encrypt_text(transcript_text) if transcript_text else "",
            token_estimate=10,
        )
    )
    for ordinal in range(scenes):
        session.add(
            ByteVideoScene(
                attachment_id=attachment_id,
                ordinal=ordinal,
                start_ms=ordinal * 3_000,
                end_ms=(ordinal + 1) * 3_000,
                mean_motion=0.05,
                peak_motion=0.1,
            )
        )
    return attachment_id


def test_video_question_impl_404_and_missing_question() -> None:
    org_id = _bootstrap_org()

    async def go() -> None:
        async with SessionLocal() as session:
            attachment_id = _seed_attachment(session, org_id)
            await session.commit()

            with pytest.raises(HTTPException) as excinfo:
                await _video_question_impl(session, org_id=org_id, attachment_id=uuid4().hex, payload={"question": "x"})
            assert excinfo.value.status_code == 404

            with pytest.raises(HTTPException) as excinfo:
                await _video_question_impl(session, org_id=org_id, attachment_id=attachment_id, payload={"question": "   "})
            assert excinfo.value.status_code == 400
            assert "BYTE_VIDEO_QUESTION_REQUIRED" in str(excinfo.value.detail)

    asyncio.run(go())


def test_video_question_impl_tier1_transcript_path(monkeypatch: pytest.MonkeyPatch) -> None:
    org_id = _bootstrap_org()
    fake_complete = _RecordingComplete(content="transcript-derived answer")
    # Patch the native completion at its source so the lazy import resolves to it.
    monkeypatch.setattr("byte_api.native_adapters.complete", fake_complete)
    _patch_provider_choice(monkeypatch, _FakeChoice())

    async def go() -> None:
        async with SessionLocal() as session:
            # High-confidence summary question -> router returns tier 1.
            attachment_id = _seed_video_with_transcript(
                session, org_id, confidence=0.95, transcript_text="byte makes media dominance cheap"
            )
            await session.commit()

            payload = await _video_question_impl(
                session, org_id=org_id, attachment_id=attachment_id, payload={"question": "summarize this video"}
            )
            assert payload["tier"] == 1
            assert payload["answer"] == "transcript-derived answer"
            assert payload["frames_uploaded"] == 0
            # No keyframes were ever extracted for this attachment: the honest
            # avoided-token figure is 0, never a scene-count invention.
            assert payload["tokens_avoided"] == 0
            assert payload["provider_alias"] == "byte_alias_vid"
            assert payload["cost_basis"] == "estimate"
            assert payload["dominance_status"] == "neutral"
            assert fake_complete.calls, "native complete should have been invoked"

            # A route-decision row was persisted.
            rows = list(await session.execute(
                ByteVideoRouteDecision.__table__.select().where(
                    ByteVideoRouteDecision.attachment_id == attachment_id
                )
            ))
            assert len(rows) == 1

            # Second identical question hits the semantic cache (tier 0).
            cached = await _video_question_impl(
                session, org_id=org_id, attachment_id=attachment_id, payload={"question": "summarize this video"}
            )
            assert cached["cache_hit"] is True
            assert cached["tier"] == 0

    asyncio.run(go())


def test_video_question_impl_tier1_avoidance_counts_real_keyframes(monkeypatch: pytest.MonkeyPatch) -> None:
    org_id = _bootstrap_org()
    fake_complete = _RecordingComplete(content="transcript answer with frames indexed")
    monkeypatch.setattr("byte_api.native_adapters.complete", fake_complete)
    _patch_provider_choice(monkeypatch, _FakeChoice())

    async def go() -> None:
        async with SessionLocal() as session:
            attachment_id = _seed_video_with_transcript(
                session, org_id, confidence=0.95, transcript_text="byte indexes keyframes too"
            )
            scene = ByteVideoScene(attachment_id=attachment_id, ordinal=8, start_ms=0, end_ms=2_000)
            session.add(scene)
            await session.flush()
            for index in range(2):
                session.add(
                    ByteVideoKeyframe(
                        attachment_id=attachment_id,
                        scene_id=scene.id,
                        frame_index=index,
                        timestamp_ms=index * 400,
                        bytes_uri="",
                        ocr_text_cipher="",
                    )
                )
            await session.commit()

            payload = await _video_question_impl(
                session, org_id=org_id, attachment_id=attachment_id, payload={"question": "summarize this video"}
            )
            assert payload["tier"] == 1
            assert payload["frames_uploaded"] == 0
            # 2 REAL extracted keyframes (under the 4-frame window) x 85 tokens.
            assert payload["tokens_avoided"] == 170
            assert payload["cost_basis"] == "estimate"
            # A token-heuristic delta never claims a measured win.
            assert payload["dominance_status"] == "estimate"
            assert payload["cost_delta_usd"] > 0

            rows = list(await session.execute(
                ByteVideoRouteDecision.__table__.select().where(
                    ByteVideoRouteDecision.attachment_id == attachment_id
                )
            ))
            assert len(rows) == 1
            assert "basis=estimate" in rows[0].decision_reason

    asyncio.run(go())


def test_video_question_impl_tier2_keyframe_path(monkeypatch: pytest.MonkeyPatch) -> None:
    org_id = _bootstrap_org()
    fake_complete = _RecordingComplete(content="vision answer from frames")
    monkeypatch.setattr("byte_api.native_adapters.complete", fake_complete)
    _patch_provider_choice(monkeypatch, _FakeChoice())

    # Make keyframe decoding deterministic (no real JPEG handling).
    from byte_image import preflight as image_preflight_mod

    @dataclass(slots=True)
    class _PF:
        encoded_bytes: bytes = b"frame-bytes"

    monkeypatch.setattr(image_preflight_mod, "preflight", lambda data, sweet: _PF())

    async def go() -> None:
        async with SessionLocal() as session:
            # Low-confidence + a visual ("on screen") question -> tier 2.
            attachment_id = _seed_video_with_transcript(
                session, org_id, confidence=0.3, transcript_text="some spoken words", scenes=2
            )
            scene = ByteVideoScene(attachment_id=attachment_id, ordinal=9, start_ms=0, end_ms=2_000)
            session.add(scene)
            await session.flush()
            payload_b64 = base64.b64encode(b"img").decode("ascii")
            session.add(
                ByteVideoKeyframe(
                    attachment_id=attachment_id,
                    scene_id=scene.id,
                    frame_index=0,
                    timestamp_ms=500,
                    bytes_uri=f"data:image/jpeg;base64,{payload_b64}",
                    ocr_text_cipher="",
                )
            )
            await session.commit()

            payload = await _video_question_impl(
                session,
                org_id=org_id,
                attachment_id=attachment_id,
                payload={"question": "what is shown on screen in the slide"},
            )
            assert payload["answer"] == "vision answer from frames"
            assert payload["frames_uploaded"] == 1
            assert payload["tier"] in {2, 3}
            assert payload["provider_alias"] == "byte_alias_vid"
            # The frame image was forwarded to the native vision call.
            assert fake_complete.calls[-1].get("byte_vision_images")

    asyncio.run(go())


def test_video_question_impl_tier2_transcript_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    org_id = _bootstrap_org()
    fake_complete = _RecordingComplete(content="fallback transcript answer")
    monkeypatch.setattr("byte_api.native_adapters.complete", fake_complete)
    _patch_provider_choice(monkeypatch, _FakeChoice())

    async def go() -> None:
        async with SessionLocal() as session:
            # Visual question, low confidence, but NO keyframes -> tier 2 path
            # decodes zero frames and falls back to transcript-only answering,
            # collapsing tier_used back to 1.
            attachment_id = _seed_video_with_transcript(
                session, org_id, confidence=0.3, transcript_text="the only context we have", scenes=2
            )
            await session.commit()

            payload = await _video_question_impl(
                session,
                org_id=org_id,
                attachment_id=attachment_id,
                payload={"question": "what is shown on screen"},
            )
            assert payload["answer"] == "fallback transcript answer"
            assert payload["frames_uploaded"] == 0
            assert payload["tier"] == 1
            # Zero extracted keyframes -> zero honestly-avoided frame tokens.
            assert payload["tokens_avoided"] == 0

    asyncio.run(go())


def test_video_question_impl_provider_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    org_id = _bootstrap_org()
    from byte_image import provider_arb as image_provider_arb

    async def _fail(session: object, *, org_id: int, tier: int) -> object:
        _ = (session, org_id, tier)
        return image_provider_arb.ImageProviderFailure(reason="no_vision_capable_connection")

    monkeypatch.setattr(image_provider_arb, "choose", _fail)

    async def go() -> None:
        async with SessionLocal() as session:
            attachment_id = _seed_video_with_transcript(
                session, org_id, confidence=0.95, transcript_text="needs a provider", scenes=1
            )
            await session.commit()

            with pytest.raises(HTTPException) as excinfo:
                await _video_question_impl(
                    session, org_id=org_id, attachment_id=attachment_id, payload={"question": "summarize this"}
                )
            assert excinfo.value.status_code == 409

    asyncio.run(go())


def test_video_question_impl_insufficient_context(monkeypatch: pytest.MonkeyPatch) -> None:
    org_id = _bootstrap_org()
    fake_complete = _RecordingComplete()
    monkeypatch.setattr("byte_api.native_adapters.complete", fake_complete)
    _patch_provider_choice(monkeypatch, _FakeChoice())

    async def go() -> None:
        async with SessionLocal() as session:
            # No transcript, no keyframes, visual question -> tier 2 path finds
            # neither frames nor transcript text and raises 404 insufficient.
            attachment_id = _seed_attachment(session, org_id)
            session.add(ByteVideoScene(attachment_id=attachment_id, ordinal=0, start_ms=0, end_ms=2_000))
            await session.commit()

            with pytest.raises(HTTPException) as excinfo:
                await _video_question_impl(
                    session,
                    org_id=org_id,
                    attachment_id=attachment_id,
                    payload={"question": "what is shown on screen"},
                )
            assert excinfo.value.status_code == 404
            assert "BYTE_VIDEO_INSUFFICIENT_CONTEXT" in str(excinfo.value.detail)
            assert fake_complete.calls == []

    asyncio.run(go())


# Keep a reference to the module so linters don't flag the import as unused when
# only attribute patching by string path is exercised above.
assert hasattr(media_routes, "_video_question_impl")
