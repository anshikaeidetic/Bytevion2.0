"""byte_voice_confidence_gate — flag low-confidence segments for rescore.

Reads per-segment confidence scores (returned by the chosen provider where
available; a provider that surfaces none yields the UNKNOWN sentinel, a
negative value), compares against `BYTE_VOICE_CONF_TAU_1` and
`BYTE_VOICE_CONF_TAU_2`, and marks segments below threshold for the rescorer
to handle. Unknown-confidence segments are never flagged and never counted
in the mean/min — an unmeasured score is not a low score.
"""

from __future__ import annotations

from dataclasses import dataclass

from byte_api.config import get_settings

from .clean import SegmentLike


@dataclass(slots=True)
class ConfidenceVerdict:
    flagged_segment_seqs: list[int]
    confidence_mean: float
    confidence_min: float
    flagged_fraction: float


def evaluate(segments: list[SegmentLike], *, threshold: float | None = None) -> ConfidenceVerdict:
    if not segments:
        return ConfidenceVerdict(flagged_segment_seqs=[], confidence_mean=0.0, confidence_min=0.0, flagged_fraction=0.0)

    settings = get_settings()
    cutoff = settings.voice_conf_tau_1 if threshold is None else threshold

    flagged: list[int] = []
    for seg in segments:
        conf = float(seg.confidence)
        if conf < 0.0:
            continue  # unknown sentinel — unmeasured, not low
        if conf < cutoff:
            flagged.append(seg.seq)

    measured = [
        (float(seg.confidence), max(1, int(getattr(seg, 'end_ms', 0)) - int(getattr(seg, 'start_ms', 0))))
        for seg in segments
        if float(seg.confidence) >= 0.0
    ]
    confidences = [conf for conf, _ in measured]
    total_duration = sum(duration for _, duration in measured)
    mean_conf = sum(c * d for c, d in measured) / total_duration if total_duration > 0 else (sum(confidences) / len(confidences) if confidences else 0.0)
    min_conf = min(confidences) if confidences else 0.0
    fraction = len(flagged) / len(segments)
    return ConfidenceVerdict(
        flagged_segment_seqs=flagged,
        confidence_mean=mean_conf,
        confidence_min=min_conf,
        flagged_fraction=fraction,
    )
