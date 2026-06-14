"""byte_video_intake — orchestrate the video pipeline at upload time.

  1. preflight  (PyAV probe of codec/fps/GOP/motion)
  2. scene_segmenter  (HSV chi-square boundaries)
  3. keyframe_gate  (per-scene perceptual-hash deduped frames)
  4. ocr  (blur-gated rapidocr on surviving frames)
  5. chapters  (agglomerative clustering of scenes)
  6. transcript_router  (demux audio → byte_audio.intake)
  7. persist  (ByteVideoScene / ByteVideoKeyframe / ByteVideoChapter / ByteFrameFingerprint)

Q&A and provider routing happen later via `_video_*_impl` request handlers
in media_routes. This intake produces the data those handlers read.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from byte_api.config import get_settings
from byte_api.crypto import encrypt_text
from byte_api.models import (
    ByteAttachment,
    ByteFrameFingerprint,
    ByteVideoChapter,
    ByteVideoKeyframe,
    ByteVideoScene,
    ByteVideoSegmentEmbedding,
)
from byte_image.preflight import inline_jpeg_data_uri
from sqlalchemy import delete, text
from sqlalchemy.ext.asyncio import AsyncSession

from . import chapters as video_chapters
from . import decode_once as video_decode_once
from . import ocr as video_ocr
from . import preflight as video_preflight
from . import scene_segmenter as video_scene_segmenter


@dataclass(slots=True)
class VideoIngestResult:
    ok: bool
    scenes: int = 0
    keyframes: int = 0
    chapters: int = 0
    ocr_density: float = 0.0
    motion_density: float = 0.0
    duration_ms: int = 0
    skipped_reason: str = ""
    diagnostics: dict[str, str] = field(default_factory=dict)


async def ingest(
    session: AsyncSession,
    *,
    attachment: ByteAttachment,
    video_bytes: bytes,
) -> VideoIngestResult:
    org_id = int(attachment.org_id)

    # 1. Preflight
    try:
        probe = video_preflight.preflight(video_bytes)
    except ValueError as exc:
        return VideoIngestResult(ok=False, skipped_reason="preflight_failed", diagnostics={"error": str(exc)[:240]})

    if probe.duration_ms <= 0:
        return VideoIngestResult(ok=False, skipped_reason="empty_video", duration_ms=0)

    # 2-3. Scene segmentation + keyframe extraction in a SINGLE decode pass
    # (previously two separate av.open + full-decode passes over the same bytes).
    scene_spans, candidates = video_decode_once.decode_scenes_and_keyframes(
        video_bytes, per_scene_max=get_settings().video_keyframes_per_scene_max
    )
    if not scene_spans:
        # Whole-video fallback so downstream still has a single segment to work on.
        # (Only reached if the container couldn't be decoded — no candidates then.)
        scene_spans = [
            video_scene_segmenter.SceneSpan(
                ordinal=0,
                start_ms=0,
                end_ms=probe.duration_ms,
                mean_motion=probe.motion_density,
                peak_motion=probe.motion_density,
            )
        ]
        candidates = []

    # Re-ingest (extractor bump / retry) must not duplicate or trip the unique
    # constraints on the derived index: drop this attachment's prior rows now
    # that the new bytes decoded. Children first — SQLite test runs don't
    # enforce the FK cascade.
    # Serialize concurrent ingests of the same attachment (two uploads / workers) so the
    # DELETE+INSERT can't interleave and collide on (attachment_id, ordinal). Postgres
    # advisory xact lock, auto-released at commit; skipped on sqlite (single-writer).
    try:
        is_pg = session.bind.dialect.name == "postgresql"
    except Exception:
        is_pg = False
    if is_pg:
        await session.execute(text("SELECT pg_advisory_xact_lock(:ns, :aid)"), {"ns": 0x5649, "aid": int(attachment.id) % 2147483647})
    await session.execute(delete(ByteVideoSegmentEmbedding).where(ByteVideoSegmentEmbedding.attachment_id == attachment.id))
    await session.execute(delete(ByteVideoKeyframe).where(ByteVideoKeyframe.attachment_id == attachment.id))
    await session.execute(delete(ByteVideoScene).where(ByteVideoScene.attachment_id == attachment.id))
    await session.execute(delete(ByteVideoChapter).where(ByteVideoChapter.attachment_id == attachment.id))
    await session.execute(
        delete(ByteFrameFingerprint).where(
            ByteFrameFingerprint.org_id == org_id,
            ByteFrameFingerprint.attachment_id == attachment.id,
        )
    )

    # Persist scenes first so keyframe rows can FK them.
    scene_id_by_ordinal: dict[int, int] = {}
    span_by_ordinal: dict[int, video_scene_segmenter.SceneSpan] = {}
    for span in scene_spans:
        row = ByteVideoScene(
            attachment_id=attachment.id,
            ordinal=span.ordinal,
            start_ms=span.start_ms,
            end_ms=span.end_ms,
            mean_motion=span.mean_motion,
            peak_motion=span.peak_motion,
            keyframe_count=0,
            summary_cipher="",
        )
        session.add(row)
        await session.flush()
        scene_id_by_ordinal[span.ordinal] = int(row.id)
        span_by_ordinal[span.ordinal] = span

    # 4. OCR + persist keyframes + frame fingerprints
    #    (candidates were produced by the single-pass decode above)
    ocr_results: list[video_ocr.OCRResult] = []
    keyframes_per_scene: dict[int, int] = {}
    ocr_text_by_scene: dict[int, list[str]] = {}
    for cand in candidates:
        scene_id = scene_id_by_ordinal.get(cand.scene_ordinal)
        if scene_id is None:
            continue
        ocr_result = video_ocr.ocr_frame(cand.pixels, blur_score=cand.blur_score)
        ocr_results.append(ocr_result)
        if ocr_result.text:
            ocr_text_by_scene.setdefault(cand.scene_ordinal, []).append(ocr_result.text)
        keyframes_per_scene[cand.scene_ordinal] = keyframes_per_scene.get(cand.scene_ordinal, 0) + 1
        session.add(
            ByteVideoKeyframe(
                attachment_id=attachment.id,
                scene_id=scene_id,
                frame_index=cand.frame_index,
                timestamp_ms=cand.timestamp_ms,
                # Keyframe thumbs are stored VERBATIM as inline JPEG data URIs (NOT
                # encrypted; no object store wired yet — once
                # BYTE_FRAME_OBJECT_STORE_BUCKET exists the uploader swaps to signed
                # URLs). media_routes._decode_keyframe_frames decodes the base64
                # payload directly, so this contract must hold for vision Q&A to
                # see any frames.
                bytes_uri=inline_jpeg_data_uri(cand.pixels, max_px=96, quality=68),
                phash_8x8=cand.phash,
                dhash_8x8=cand.dhash,
                ocr_text_cipher=encrypt_text(ocr_result.text) if ocr_result.text else "",
                caption_cipher="",
                width=cand.width,
                height=cand.height,
                blur_score=cand.blur_score,
            )
        )
        session.add(
            ByteFrameFingerprint(
                org_id=org_id,
                phash_8x8=cand.phash,
                dhash_8x8=cand.dhash,
                attachment_id=attachment.id,
                timestamp_ms=cand.timestamp_ms,
            )
        )

    # Update keyframe_count + deterministic scene summary now that totals are known.
    # The summary (span + motion band + OCR snippet when present) is the writer
    # summary_cipher never had: it keeps OCR-less/silent videos resolvable into
    # canonical sections instead of bricking on an empty transcript.
    summary_by_ordinal: dict[int, str] = {}
    for ordinal, scene_id in scene_id_by_ordinal.items():
        scene = await session.get(ByteVideoScene, scene_id)
        if scene is not None:
            scene.keyframe_count = keyframes_per_scene.get(ordinal, 0)
            span = span_by_ordinal.get(ordinal)
            if span is not None:
                summary = _scene_summary(span, ocr_text_by_scene.get(ordinal, []))
                summary_by_ordinal[ordinal] = summary
                scene.summary_cipher = encrypt_text(summary)

    # 5. Chapters
    chapter_inputs = [
        video_chapters.SceneInput(
            ordinal=s.ordinal,
            start_ms=s.start_ms,
            end_ms=s.end_ms,
            mean_motion=s.mean_motion,
            peak_motion=s.peak_motion,
        )
        for s in scene_spans
    ]
    chapter_spans = video_chapters.cluster_scenes(
        chapter_inputs, min_chapter_ms=get_settings().video_chapter_min_seconds * 1000
    )
    for chapter in chapter_spans:
        member_summaries = [
            summary_by_ordinal[s.ordinal]
            for s in scene_spans
            if s.ordinal in summary_by_ordinal and chapter.start_ms <= s.start_ms < max(chapter.end_ms, chapter.start_ms + 1)
        ]
        chapter_summary = " ".join(member_summaries)
        session.add(
            ByteVideoChapter(
                attachment_id=attachment.id,
                ordinal=chapter.ordinal,
                start_ms=chapter.start_ms,
                end_ms=chapter.end_ms,
                title=f"chapter {chapter.ordinal + 1}",
                summary_cipher=encrypt_text(chapter_summary) if chapter_summary else "",
                prefix_hash="",
            )
        )

    await session.flush()

    ocr_density = video_ocr.ocr_density(ocr_results)
    return VideoIngestResult(
        ok=True,
        scenes=len(scene_spans),
        keyframes=len(candidates),
        chapters=len(chapter_spans),
        ocr_density=ocr_density,
        motion_density=probe.motion_density,
        duration_ms=probe.duration_ms,
        diagnostics={
            "codec": probe.codec,
            "fps": f"{probe.fps:.2f}",
            "container": probe.container,
        },
    )


def _scene_summary(span: video_scene_segmenter.SceneSpan, ocr_texts: list[str]) -> str:
    """Deterministic per-scene summary: span + motion band + OCR snippet when present."""
    if span.mean_motion >= 0.5:
        band = "high"
    elif span.mean_motion >= 0.2:
        band = "medium"
    else:
        band = "low"
    text = f"Scene {span.ordinal + 1} ({span.start_ms / 1000.0:.1f}s-{span.end_ms / 1000.0:.1f}s): {band} motion"
    snippet = " ".join(" ".join(ocr_texts).split())[:120]
    if snippet:
        text += f'; on-screen text: "{snippet}"'
    return text
