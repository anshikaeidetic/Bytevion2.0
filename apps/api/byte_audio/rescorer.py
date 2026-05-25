"""byte_voice_rescorer — N-best rerank via the user's chat alias.

When the confidence gate flags segments, the rescorer asks the user's
strongest enabled chat alias to pick the most likely transcript for each
flagged span from a list of candidates. Charges only for the flagged
windows, not the whole transcript.

Phase 2 ships the contract; the actual N-best rerank lands when the
arbiter can resolve the user's strongest alias deterministically.
"""

from __future__ import annotations

from dataclasses import dataclass

from .clean import SegmentLike


@dataclass(slots=True)
class RescoreVerdict:
    rescored: list[SegmentLike]
    cost_usd: float
    elapsed_ms: int
    reason: str


async def rescore(*, org_id: int, segments: list[SegmentLike], flagged_seqs: list[int]) -> RescoreVerdict:
    if not flagged_seqs:
        return RescoreVerdict(rescored=list(segments), cost_usd=0.0, elapsed_ms=0, reason="no_flags")
    # Phase 2 stub: keep the originals but flag rescore as pending so the
    # router can decide whether to escalate the tier instead.
    _ = org_id
    return RescoreVerdict(rescored=list(segments), cost_usd=0.0, elapsed_ms=0, reason="rescore_pending_phase_2_arbiter")
