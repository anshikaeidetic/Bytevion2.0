"""byte_segment_reuse — chunk-fingerprint cache for incremental transcription.

When the user edits a clip (appends, splices, re-uploads), most chunks are
identical to a prior version. The reuse cache lets `byte_voice_intake` skip
re-transcribing chunks whose acoustic fingerprint already maps to a
persisted segment in the org, paying provider cost only for what changed.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from byte_api.models import ByteVoiceReuseCache, ByteVoiceSegment
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from .fingerprint import AcousticFingerprint, fingerprint


@dataclass(slots=True)
class ReuseHit:
    chunk_fingerprint: str
    segment: ByteVoiceSegment


def chunk_fingerprint(samples_chunk_bytes: bytes) -> tuple[str, AcousticFingerprint]:
    """Fingerprint a PCM chunk and return the indexable key plus the
    underlying bit pattern. The key embeds the bucket so a `LIKE 'NNNNN%'`
    Postgres scan can prefetch likely matches before computing full Hamming
    distance.
    """

    import numpy as np

    pcm = np.frombuffer(samples_chunk_bytes, dtype=np.int16)
    fp = fingerprint(pcm)
    return f"{fp.bucket:08x}-{fp.bits.hex()}", fp


async def lookup(session: AsyncSession, *, org_id: int, chunk_fp: str) -> ReuseHit | None:
    row = (
        await session.execute(
            select(ByteVoiceReuseCache).where(
                ByteVoiceReuseCache.org_id == org_id,
                ByteVoiceReuseCache.chunk_fingerprint == chunk_fp,
            )
        )
    ).scalar_one_or_none()
    if row is None:
        return None
    segment = await session.get(ByteVoiceSegment, row.transcript_segment_id)
    if segment is None:
        return None
    row.hit_count += 1
    row.last_used_at = datetime.now(UTC)
    await session.flush()
    return ReuseHit(chunk_fingerprint=chunk_fp, segment=segment)


async def remember(
    session: AsyncSession,
    *,
    org_id: int,
    chunk_fp: str,
    segment_id: int,
    duration_ms: int,
) -> None:
    existing = (
        await session.execute(
            select(ByteVoiceReuseCache).where(
                ByteVoiceReuseCache.org_id == org_id,
                ByteVoiceReuseCache.chunk_fingerprint == chunk_fp,
            )
        )
    ).scalar_one_or_none()
    if existing is not None:
        existing.transcript_segment_id = segment_id
        existing.duration_ms = duration_ms
        existing.last_used_at = datetime.now(UTC)
        await session.flush()
        return
    session.add(
        ByteVoiceReuseCache(
            org_id=org_id,
            chunk_fingerprint=chunk_fp,
            transcript_segment_id=segment_id,
            duration_ms=duration_ms,
            hit_count=0,
            last_used_at=datetime.now(UTC),
        )
    )
    await session.flush()
