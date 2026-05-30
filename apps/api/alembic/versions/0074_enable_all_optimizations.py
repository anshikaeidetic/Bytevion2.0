"""Enable every live optimization layer for all orgs

Turns on the full Advanced-controls stack for existing orgs so every optimization runs
per Byte API key. The four retired/superseded layers (code_context_optimizer,
deep_context, step_reuse, dictionary_compression) stay off.

Revision ID: 0074
Revises: 0073
Create Date: 2026-05-30
"""

from __future__ import annotations

from alembic import op

revision = "0074"
down_revision = "0073"
branch_labels = None
depends_on = None

_LIVE_FLAGS = (
    "routing_enabled",
    "compression_enabled",
    "context_reuse_enabled",
    "provider_cache_signals_enabled",
    "native_outcomes_enabled",
    "provider_fallback_enabled",
    "managed_sandbox_enabled",
    "quality_guard_enabled",
    "work_graph_enabled",
    "answer_change_detector_enabled",
    "claim_level_cascade_enabled",
    "deterministic_verifier_enabled",
    "reasoning_governor_enabled",
    "typed_context_enabled",
    "prefix_cache_enabled",
    "response_cache_enabled",
    "semantic_reuse_enabled",
    "verified_reuse_enabled",
    "dependency_context_enabled",
    "code_delta_enabled",
    "tool_contract_enabled",
    "output_contract_enabled",
    "section_reuse_enabled",
    "context_distill_enabled",
    "output_bound_enabled",
    "runtime_evidence_enabled",
    "multi_model_routing_enabled",
    "rag_budget_controller_enabled",
    "tool_contract_gate_enabled",
    "repair_not_retry_enabled",
    "gateway_slo_scheduler_enabled",
    "batch_offline_enabled",
    "reasoning_budget_gate_enabled",
    "prediction_prepared_tokens_enabled",
    "provider_payload_compiler_enabled",
    "session_memory_enabled",
    "verifier_receipts_v2_enabled",
    "streaming_coalescing_enabled",
    "tool_result_cache_enabled",
    "adaptive_calibration_enabled",
    "capability_route_planner_enabled",
    "output_contract_compiler_enabled",
    "voice_silence_gate_enabled",
    "voice_segment_reuse_enabled",
    "voice_embed_rag_enabled",
    "voice_rescore_enabled",
    "voice_confidence_gate_enabled",
    "video_scene_segmenter_enabled",
    "video_chapter_index_enabled",
    "video_keyframe_gate_enabled",
    "video_transcript_router_enabled",
    "video_token_compactor_enabled",
    "av_provider_arbitrage_enabled",
    "av_dominance_probe_enabled",
)


def upgrade() -> None:
    assignments = ", ".join(f"{flag} = true" for flag in _LIVE_FLAGS)
    op.execute(f"UPDATE byte_optimization_settings SET {assignments}, default_mode = 'maximum', cache_mode = 'hybrid'")


def downgrade() -> None:
    # Non-reversible data backfill; leave settings as enabled.
    pass
