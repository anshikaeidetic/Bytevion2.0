"""Named bundles of media optimization flags exposed in the OptimizationsView.

Each preset maps to a fixed set of `ByteOptimizationSettings` booleans that
the user can flip in one click. Phase 1 ships the catalog; Phase 2/3 wire
preset application into the settings PATCH endpoint.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class MediaPreset:
    slug: str
    label: str
    blurb: str
    flags: tuple[tuple[str, bool], ...]


PRESETS: tuple[MediaPreset, ...] = (
    MediaPreset(
        slug="byte_fast_transcribe",
        label="Fast Transcribe",
        blurb="Cheapest path. Silence-gated, fingerprint-cached, no rescore.",
        flags=(
            ("voice_silence_gate_enabled", True),
            ("voice_segment_reuse_enabled", True),
            ("voice_confidence_gate_enabled", True),
            ("voice_rescore_enabled", False),
            ("voice_embed_rag_enabled", False),
        ),
    ),
    MediaPreset(
        slug="byte_long_lecture",
        label="Long Lecture",
        blurb="Optimized for multi-hour single-speaker audio. Chunked at silence boundaries with segment reuse.",
        flags=(
            ("voice_silence_gate_enabled", True),
            ("voice_segment_reuse_enabled", True),
            ("voice_embed_rag_enabled", True),
            ("voice_rescore_enabled", True),
            ("voice_confidence_gate_enabled", True),
        ),
    ),
    MediaPreset(
        slug="byte_meeting_recap",
        label="Meeting Recap",
        blurb="Audio chosen on cost-arbitrage; embed RAG enabled for follow-up Q&A.",
        flags=(
            ("voice_silence_gate_enabled", True),
            ("voice_embed_rag_enabled", True),
            ("av_provider_arbitrage_enabled", True),
            ("av_dominance_probe_enabled", True),
        ),
    ),
    MediaPreset(
        slug="byte_visual_search",
        label="Visual Search",
        blurb="Scene + chapter indexing + keyframe gate. Best for finding moments in long videos.",
        flags=(
            ("video_scene_segmenter_enabled", True),
            ("video_chapter_index_enabled", True),
            ("video_keyframe_gate_enabled", True),
            ("video_transcript_router_enabled", True),
            ("video_token_compactor_enabled", True),
        ),
    ),
    MediaPreset(
        slug="byte_full_forensic",
        label="Full Forensic",
        blurb="Every check on, including N-best rescore and cross-provider verifier.",
        flags=(
            ("voice_silence_gate_enabled", True),
            ("voice_segment_reuse_enabled", True),
            ("voice_embed_rag_enabled", True),
            ("voice_rescore_enabled", True),
            ("voice_confidence_gate_enabled", True),
            ("video_scene_segmenter_enabled", True),
            ("video_chapter_index_enabled", True),
            ("video_keyframe_gate_enabled", True),
            ("video_transcript_router_enabled", True),
            ("video_token_compactor_enabled", True),
            ("av_provider_arbitrage_enabled", True),
            ("av_dominance_probe_enabled", True),
        ),
    ),
)


def list_presets() -> list[dict[str, str]]:
    return [{"slug": p.slug, "label": p.label, "blurb": p.blurb} for p in PRESETS]


def preset_by_slug(slug: str) -> MediaPreset | None:
    for preset in PRESETS:
        if preset.slug == slug:
            return preset
    return None
