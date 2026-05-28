"""byte_voice_confidence_gate — flag low-confidence segments for rescore.

Reads per-segment confidence scores (returned by the chosen provider
where available; defaulted to 1.0 when the provider does not surface
them), compares against `BYTE_VOICE_CONF_TAU_1` and `BYTE_VOICE_CONF_TAU_2`,
and marks segments below threshold for the rescorer to handle.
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
    confidences = [float(seg.confidence) for seg in segments]
    for seg in segments:
        conf = float(seg.confidence)
        if conf < cutoff:
            flagged.append(seg.seq)

    durations = [max(1, int(getattr(seg, 'end_ms', 0)) - int(getattr(seg, 'start_ms', 0))) for seg in segments]
    total_duration = sum(durations)
    mean_conf = sum(c * d for c, d in zip(confidences, durations, strict=False)) / total_duration if total_duration > 0 else (sum(confidences) / len(confidences) if confidences else 0.0)
    min_conf = min(confidences) if confidences else 0.0
    fraction = len(flagged) / len(segments)
    return ConfidenceVerdict(
        flagged_segment_seqs=flagged,
        confidence_mean=mean_conf,
        confidence_min=min_conf,
        flagged_fraction=fraction,
    )
