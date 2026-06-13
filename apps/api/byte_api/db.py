from __future__ import annotations

import asyncio
import contextlib
import os
from collections.abc import AsyncIterator

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.pool import NullPool

from .config import get_settings


class Base(DeclarativeBase):
    pass


settings = get_settings()


def _create_engine():
    # Postgres (asyncpg) pooled connections can bind to a stale event loop when reused under the
    # security middleware request task, which surfaces as "Future attached to a different loop" and
    # an intermittent 500 on any DB-touching route. Opening a fresh connection per request removes
    # the cross-loop reuse. Scoped to Postgres and gated by an env flag for fast rollback; sqlite
    # keeps the default pool so local and test behavior is unchanged.
    url = settings.database_url
    kwargs = {"future": True}
    if os.getenv("BYTE_DB_NULLPOOL", "1") == "1" and url.startswith(("postgresql", "postgres")):
        kwargs["poolclass"] = NullPool
    return create_async_engine(url, **kwargs)


engine = _create_engine()
SessionLocal = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)


async def init_db() -> None:
    from . import models

    _ = models
    async with engine.begin() as conn:
        if conn.dialect.name == "sqlite":
            await conn.run_sync(Base.metadata.create_all)
            endpoint_indexes = await conn.execute(text("PRAGMA index_list(byte_endpoints)"))
            endpoint_index_rows = endpoint_indexes.fetchall()
            label_index = next((row for row in endpoint_index_rows if row[1] == "ix_byte_endpoints_label"), None)
            if label_index is not None and int(label_index[2] or 0) == 1:
                await conn.execute(text("DROP INDEX ix_byte_endpoints_label"))
            await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_byte_endpoints_label ON byte_endpoints (label)"))
            await conn.execute(text("CREATE UNIQUE INDEX IF NOT EXISTS uq_byte_endpoints_org_label ON byte_endpoints (org_id, label)"))

            async def add_missing_columns(table: str, columns: dict[str, str]) -> None:
                rows = await conn.execute(text(f"PRAGMA table_info({table})"))
                existing = {row[1] for row in rows.fetchall()}
                for name, definition in columns.items():
                    if name not in existing:
                        await conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {name} {definition}"))

            async def drop_obsolete_columns(table: str, columns: list[str]) -> None:
                rows = await conn.execute(text(f"PRAGMA table_info({table})"))
                existing = {row[1] for row in rows.fetchall()}
                for name in columns:
                    if name in existing:
                        await conn.execute(text(f"ALTER TABLE {table} DROP COLUMN {name}"))

            async def repair_kv_cache_policy_indexes() -> None:
                rows = await conn.execute(text("PRAGMA index_list(byte_kv_cache_policies)"))
                indexes = rows.fetchall()
                for row in indexes:
                    name = str(row[1])
                    unique = int(row[2] or 0) == 1
                    origin = str(row[3] or "") if len(row) > 3 else ""
                    if not unique:
                        continue
                    if origin != "c":
                        continue
                    info = await conn.execute(text(f"PRAGMA index_info({name})"))
                    columns = [str(item[2]) for item in info.fetchall()]
                    if columns == ["slug"]:
                        await conn.execute(text(f"DROP INDEX {name}"))
                duplicates = await conn.execute(
                    text(
                        """
                        SELECT org_id, slug
                        FROM byte_kv_cache_policies
                        GROUP BY org_id, slug
                        HAVING COUNT(*) > 1
                        """
                    )
                )
                for org_id, slug in duplicates.fetchall():
                    dupe_rows = await conn.execute(
                        text(
                            """
                            SELECT id
                            FROM byte_kv_cache_policies
                            WHERE org_id = :org_id AND slug = :slug
                            ORDER BY id ASC
                            """
                        ),
                        {"org_id": org_id, "slug": slug},
                    )
                    ids = [int(item[0]) for item in dupe_rows.fetchall()]
                    for dupe_id in ids[1:]:
                        await conn.execute(
                            text("UPDATE byte_kv_cache_policies SET slug = :slug WHERE id = :id"),
                            {"slug": f"{slug}-{dupe_id}", "id": dupe_id},
                        )
                await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_byte_kv_cache_policies_slug ON byte_kv_cache_policies (slug)"))
                await conn.execute(
                    text("CREATE UNIQUE INDEX IF NOT EXISTS uq_byte_kv_cache_policies_org_slug_idx ON byte_kv_cache_policies (org_id, slug)")
                )

            await add_missing_columns("byte_organizations", {
                "slug": "VARCHAR(120) NOT NULL DEFAULT 'byte-workspace'",
                "plan": "VARCHAR(40) NOT NULL DEFAULT 'free'",
                "token_limit": "INTEGER NOT NULL DEFAULT 1000000",
            })
            await add_missing_columns("byte_optimization_settings", {
                "default_mode": "VARCHAR(40) NOT NULL DEFAULT 'balanced'",
                "cache_mode": "VARCHAR(40) NOT NULL DEFAULT 'hybrid'",
                "routing_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "compression_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "context_reuse_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "provider_cache_signals_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "native_outcomes_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "provider_fallback_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "managed_sandbox_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "managed_sandbox_url_cipher": "TEXT NOT NULL DEFAULT ''",
                "code_context_optimizer_enabled": "BOOLEAN NOT NULL DEFAULT 0",
                "quality_guard_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "prefix_cache_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "response_cache_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "semantic_reuse_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "verified_reuse_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "step_reuse_enabled": "BOOLEAN NOT NULL DEFAULT 0",
                "dictionary_compression_enabled": "BOOLEAN NOT NULL DEFAULT 0",
                "context_graph_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "dependency_context_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "code_delta_enabled": "BOOLEAN NOT NULL DEFAULT 0",
                "edit_delta_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "tool_gate_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "tool_contract_enabled": "BOOLEAN NOT NULL DEFAULT 0",
                "output_contract_enabled": "BOOLEAN NOT NULL DEFAULT 0",
                "work_graph_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "answer_change_detector_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "deterministic_verifier_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "section_reuse_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "context_distill_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "output_bound_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "runtime_evidence_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "multi_model_routing_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "router_learned_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "router_cascade_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "router_bandit_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "router_nway_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "router_knn_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "rag_budget_controller_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "rag_reranker_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "tool_contract_gate_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "repair_not_retry_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "gateway_slo_scheduler_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "batch_offline_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "reasoning_budget_gate_enabled": "BOOLEAN NOT NULL DEFAULT 0",
                "prediction_prepared_tokens_enabled": "BOOLEAN NOT NULL DEFAULT 0",
                "provider_payload_compiler_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "session_memory_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "verifier_receipts_v2_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "streaming_coalescing_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "stream_interceptor_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "prompt_module_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "grounding_contract_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "deterministic_coprocessor_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "immune_memory_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "lexicon_macros_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "tool_result_cache_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "adaptive_calibration_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "capability_route_planner_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "output_contract_compiler_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "answer_salvage_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "virtual_toolspace_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "prefix_forge_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "context_engine_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "thinking_governor_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "reliability_engine_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "execution_scheduler_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "computation_ledger_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "loop_sentinel_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "loop_short_circuit_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "conversation_futures_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "exchange_composer_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "compressor_learned_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "rag_reranker_learned_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "compressor_pruner_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "rag_cross_encoder_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "triad_learned_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "adaptive_temperature_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "self_consistency_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "token_economics_learned_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "output_compiler_learned_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "provider_arbitrage_viability_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "tool_cache_bind_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "cache_warmer_enabled": "BOOLEAN NOT NULL DEFAULT 1",
                "updated_at": "DATETIME",
            })
            await add_missing_columns("byte_client_keys", {
                "created_by": "VARCHAR(36) NOT NULL DEFAULT ''",
                "last_used_at": "DATETIME",
                "expires_at": "DATETIME",
                "preset": "VARCHAR(40)",
                "optimization_overrides_json": "TEXT NOT NULL DEFAULT ''",
            })
            await add_missing_columns("byte_device_authorizations", {
                "consumed_at": "DATETIME",
                "issued_token_cipher": "TEXT",
            })
            await add_missing_columns("byte_code_projects", {
                "active_path": "VARCHAR(240) NOT NULL DEFAULT ''",
            })
            await add_missing_columns("byte_chat_messages", {
                "request_id": "INTEGER NOT NULL DEFAULT 0",
                "byte_metrics_json": "TEXT NOT NULL DEFAULT '{}'",
                "attachment_ids_json": "TEXT NOT NULL DEFAULT '[]'",
            })
            await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_byte_chat_messages_request_id ON byte_chat_messages (request_id)"))
            await add_missing_columns("byte_requests", {
                "raw_cost_usd": "FLOAT NOT NULL DEFAULT 0",
                "byte_cost_usd": "FLOAT NOT NULL DEFAULT 0",
                "savings_usd": "FLOAT NOT NULL DEFAULT 0",
                "routing_savings_usd": "FLOAT NOT NULL DEFAULT 0",
                "compression_savings_usd": "FLOAT NOT NULL DEFAULT 0",
                "cache_savings_usd": "FLOAT NOT NULL DEFAULT 0",
                "runtime_savings_usd": "FLOAT NOT NULL DEFAULT 0",
                "unattributed_savings_usd": "FLOAT NOT NULL DEFAULT 0",
                "single_model_savings_usd": "FLOAT NOT NULL DEFAULT 0",
                "multi_model_savings_usd": "FLOAT NOT NULL DEFAULT 0",
                "cost_reduction_pct": "FLOAT NOT NULL DEFAULT 0",
                "latency_reduction_pct": "FLOAT NOT NULL DEFAULT 0",
                "quality_gate_state": "VARCHAR(40) NOT NULL DEFAULT 'not_measured'",
                "method_family": "VARCHAR(160) NOT NULL DEFAULT ''",
                "opportunity_state": "VARCHAR(40) NOT NULL DEFAULT ''",
                "discard_reason": "VARCHAR(240) NOT NULL DEFAULT ''",
                "method_ids_json": "TEXT NOT NULL DEFAULT '[]'",
                "attribution_json": "TEXT NOT NULL DEFAULT '{}'",
                "baseline_alias": "VARCHAR(120) NOT NULL DEFAULT ''",
                "byte_alias": "VARCHAR(120) NOT NULL DEFAULT ''",
                "ttft_ms": "INTEGER NOT NULL DEFAULT 0",
                "latency_saved_ms": "INTEGER NOT NULL DEFAULT 0",
                "native_outcome_status": "VARCHAR(40) NOT NULL DEFAULT ''",
                "context_pressure_score": "FLOAT NOT NULL DEFAULT 0",
                "context_reuse_state": "VARCHAR(40) NOT NULL DEFAULT ''",
                "provider_cache_state": "VARCHAR(40) NOT NULL DEFAULT ''",
                "cached_input_tokens": "INTEGER NOT NULL DEFAULT 0",
                "price_snapshot_id": "VARCHAR(36) NOT NULL DEFAULT ''",
                "pricing_status": "VARCHAR(40) NOT NULL DEFAULT 'pending'",
                "usage_source": "VARCHAR(40) NOT NULL DEFAULT 'estimated'",
                "input_price_per_million": "FLOAT NOT NULL DEFAULT 0",
                "output_price_per_million": "FLOAT NOT NULL DEFAULT 0",
                "billing_currency": "VARCHAR(8) NOT NULL DEFAULT 'USD'",
                "is_comparison": "BOOLEAN NOT NULL DEFAULT 0",
                "compare_pair_id": "VARCHAR(36) NOT NULL DEFAULT ''",
                "compare_side": "VARCHAR(20) NOT NULL DEFAULT ''",
                "router_profile": "VARCHAR(120) NOT NULL DEFAULT ''",
                "router_kind": "VARCHAR(80) NOT NULL DEFAULT ''",
                "selected_alias": "VARCHAR(120) NOT NULL DEFAULT ''",
                "decision_score": "FLOAT NOT NULL DEFAULT 0",
                "threshold": "FLOAT NOT NULL DEFAULT 0",
                "router_decision_id": "INTEGER NOT NULL DEFAULT 0",
                "router_feature_json": "TEXT NOT NULL DEFAULT '{}'",
                "compressor_profile": "VARCHAR(80) NOT NULL DEFAULT ''",
                "compression_status": "VARCHAR(40) NOT NULL DEFAULT ''",
                "thinking_governor_status": "VARCHAR(40) NOT NULL DEFAULT ''",
                "reliability_status": "VARCHAR(40) NOT NULL DEFAULT ''",
                "original_tokens": "INTEGER NOT NULL DEFAULT 0",
                "compressed_tokens": "INTEGER NOT NULL DEFAULT 0",
                "compression_ratio": "FLOAT NOT NULL DEFAULT 1",
                "compressor_latency_ms": "INTEGER NOT NULL DEFAULT 0",
                "compressor_decision_json": "TEXT NOT NULL DEFAULT '{}'",
                "reranker_trace_json": "TEXT NOT NULL DEFAULT '[]'",
                "kv_policy": "VARCHAR(80) NOT NULL DEFAULT ''",
                "cache_mode": "VARCHAR(40) NOT NULL DEFAULT 'hybrid'",
                "kv_hit_tokens": "INTEGER NOT NULL DEFAULT 0",
                "exact_hit_tokens": "INTEGER NOT NULL DEFAULT 0",
                "semantic_hit_tokens": "INTEGER NOT NULL DEFAULT 0",
                "semantic_similarity": "FLOAT NOT NULL DEFAULT 0",
                "provider_cached_tokens": "INTEGER NOT NULL DEFAULT 0",
                "prompt_tokens_saved": "INTEGER NOT NULL DEFAULT 0",
                "dictionary_tokens_saved": "INTEGER NOT NULL DEFAULT 0",
                "context_tokens_saved": "INTEGER NOT NULL DEFAULT 0",
                "step_tokens_saved": "INTEGER NOT NULL DEFAULT 0",
                "output_tokens_avoided": "INTEGER NOT NULL DEFAULT 0",
                "output_contract_status": "VARCHAR(40) NOT NULL DEFAULT ''",
                "semantic_risk_state": "VARCHAR(40) NOT NULL DEFAULT ''",
                "quality_guard_state": "VARCHAR(40) NOT NULL DEFAULT 'not_measured'",
                "quality_guard_score": "FLOAT NOT NULL DEFAULT 0",
                "kv_miss_tokens": "INTEGER NOT NULL DEFAULT 0",
                "kv_hit_rate": "FLOAT NOT NULL DEFAULT 0",
                "kv_saved_ttft_ms": "INTEGER NOT NULL DEFAULT 0",
                "kv_transfer_ms": "INTEGER NOT NULL DEFAULT 0",
                "fallback_attempts": "INTEGER NOT NULL DEFAULT 0",
                "fallback_alias": "VARCHAR(120) NOT NULL DEFAULT ''",
                "fallback_reason": "VARCHAR(80) NOT NULL DEFAULT ''",
                "fallback_status": "VARCHAR(40) NOT NULL DEFAULT ''",
                "context_optimizer_status": "VARCHAR(40) NOT NULL DEFAULT ''",
                "context_optimizer_reason": "VARCHAR(120) NOT NULL DEFAULT ''",
                "context_optimizer_original_tokens": "INTEGER NOT NULL DEFAULT 0",
                "context_optimizer_optimized_tokens": "INTEGER NOT NULL DEFAULT 0",
                "context_optimizer_tokens_saved": "INTEGER NOT NULL DEFAULT 0",
                "context_optimizer_latency_ms": "INTEGER NOT NULL DEFAULT 0",
                "typed_context_status": "VARCHAR(40) NOT NULL DEFAULT ''",
                "typed_context_tokens_saved": "INTEGER NOT NULL DEFAULT 0",
                "typed_context_manifest_tokens": "INTEGER NOT NULL DEFAULT 0",
                "recursive_context_status": "VARCHAR(40) NOT NULL DEFAULT ''",
                "recursive_chunks_scanned": "INTEGER NOT NULL DEFAULT 0",
                "recursive_chunks_selected": "INTEGER NOT NULL DEFAULT 0",
                "recursive_context_tokens_saved": "INTEGER NOT NULL DEFAULT 0",
                "recursive_context_manifest_tokens": "INTEGER NOT NULL DEFAULT 0",
                "recursive_context_reason": "VARCHAR(160) NOT NULL DEFAULT ''",
                "provider_call_skipped": "BOOLEAN NOT NULL DEFAULT 0",
                "input_tokens_removed": "INTEGER NOT NULL DEFAULT 0",
                "schema_tokens_avoided": "INTEGER NOT NULL DEFAULT 0",
                "tool_contract_status": "VARCHAR(40) NOT NULL DEFAULT ''",
                "tools_before": "INTEGER NOT NULL DEFAULT 0",
                "tools_after": "INTEGER NOT NULL DEFAULT 0",
                "rag_budget_status": "VARCHAR(40) NOT NULL DEFAULT ''",
                "retrieval_chunks_before": "INTEGER NOT NULL DEFAULT 0",
                "retrieval_chunks_after": "INTEGER NOT NULL DEFAULT 0",
                "retrieval_tokens_before": "INTEGER NOT NULL DEFAULT 0",
                "retrieval_tokens_after": "INTEGER NOT NULL DEFAULT 0",
                "retrieval_tokens_saved": "INTEGER NOT NULL DEFAULT 0",
                "repair_cost_usd": "FLOAT NOT NULL DEFAULT 0",
                "slo_class": "VARCHAR(40) NOT NULL DEFAULT ''",
                "queue_wait_ms": "INTEGER NOT NULL DEFAULT 0",
                "coalesced_requests": "INTEGER NOT NULL DEFAULT 0",
                "batch_job_id": "VARCHAR(36) NOT NULL DEFAULT ''",
                "savings_ledger_state": "VARCHAR(40) NOT NULL DEFAULT ''",
                "no_opportunity_reason": "VARCHAR(160) NOT NULL DEFAULT ''",
                "action_router_state": "VARCHAR(40) NOT NULL DEFAULT ''",
                "activated_actions_json": "TEXT NOT NULL DEFAULT '[]'",
                "skipped_actions_json": "TEXT NOT NULL DEFAULT '[]'",
                "action_router_decision_json": "TEXT NOT NULL DEFAULT '{}'",
                "shared_preflight_ms": "INTEGER NOT NULL DEFAULT 0",
                "routed_action_overhead_ms": "INTEGER NOT NULL DEFAULT 0",
                "fast_thought_state": "VARCHAR(40) NOT NULL DEFAULT ''",
                "long_context_policy": "VARCHAR(40) NOT NULL DEFAULT ''",
                "activated_cost_delta_json": "TEXT NOT NULL DEFAULT '{}'",
                "code_delta_status": "VARCHAR(40) NOT NULL DEFAULT ''",
                "prediction_prepared_tokens": "INTEGER NOT NULL DEFAULT 0",
                "prediction_accepted_tokens": "INTEGER NOT NULL DEFAULT 0",
                "prediction_rejected_tokens": "INTEGER NOT NULL DEFAULT 0",
                "response_cache_status": "VARCHAR(40) NOT NULL DEFAULT ''",
                "response_cache_key": "VARCHAR(128) NOT NULL DEFAULT ''",
                "decision_reason": "VARCHAR(160) NOT NULL DEFAULT ''",
                "dominance_status": "VARCHAR(40) NOT NULL DEFAULT 'neutral'",
                "quality_reasons_json": "TEXT NOT NULL DEFAULT '[]'",
                "stage_timings_json": "TEXT NOT NULL DEFAULT '{}'",
                "provider_latency_ms": "INTEGER NOT NULL DEFAULT 0",
                "byte_overhead_ms": "INTEGER NOT NULL DEFAULT 0",
                "cost_delta_usd": "FLOAT NOT NULL DEFAULT 0",
                "latency_delta_ms": "INTEGER NOT NULL DEFAULT 0",
                "token_delta": "INTEGER NOT NULL DEFAULT 0",
                "dominant_savings_usd": "FLOAT NOT NULL DEFAULT 0",
                "work_graph_status": "VARCHAR(40) NOT NULL DEFAULT ''",
                "claims_reused": "INTEGER NOT NULL DEFAULT 0",
                "claims_invalidated": "INTEGER NOT NULL DEFAULT 0",
                "claims_generated": "INTEGER NOT NULL DEFAULT 0",
                "delta_only_tokens": "INTEGER NOT NULL DEFAULT 0",
                "verification_status": "VARCHAR(40) NOT NULL DEFAULT ''",
                "cascade_savings_usd": "FLOAT NOT NULL DEFAULT 0",
                "cascade_escalated": "BOOLEAN NOT NULL DEFAULT 0",
                "reasoning_budget_tokens": "INTEGER NOT NULL DEFAULT 0",
                "work_fingerprint": "VARCHAR(64) NOT NULL DEFAULT ''",
                "triad_state": "VARCHAR(40) NOT NULL DEFAULT ''",
                "triad_mode": "VARCHAR(40) NOT NULL DEFAULT ''",
                "triad_win": "BOOLEAN NOT NULL DEFAULT 0",
                "triad_reason": "VARCHAR(160) NOT NULL DEFAULT ''",
                "accuracy_state": "VARCHAR(40) NOT NULL DEFAULT ''",
                "cost_state": "VARCHAR(40) NOT NULL DEFAULT ''",
                "latency_state": "VARCHAR(40) NOT NULL DEFAULT ''",
                "projected_cost_delta_usd": "FLOAT NOT NULL DEFAULT 0",
                "projected_latency_delta_ms": "INTEGER NOT NULL DEFAULT 0",
                "projected_tokens_saved": "INTEGER NOT NULL DEFAULT 0",
                "actual_cost_delta_usd": "FLOAT NOT NULL DEFAULT 0",
                "actual_latency_delta_ms": "INTEGER NOT NULL DEFAULT 0",
                "actual_tokens_saved": "INTEGER NOT NULL DEFAULT 0",
                "byte_added_tokens": "INTEGER NOT NULL DEFAULT 0",
                "reused_output_tokens": "INTEGER NOT NULL DEFAULT 0",
                "generated_output_tokens": "INTEGER NOT NULL DEFAULT 0",
                "repair_attempts": "INTEGER NOT NULL DEFAULT 0",
                "repair_status": "VARCHAR(40) NOT NULL DEFAULT ''",
                "work_class_hash": "VARCHAR(64) NOT NULL DEFAULT ''",
                "triad_evidence_json": "TEXT NOT NULL DEFAULT '{}'",
                "single_model_governor_status": "VARCHAR(40) NOT NULL DEFAULT ''",
                "model_capability_profile_json": "TEXT NOT NULL DEFAULT '{}'",
                "cacheable_prefix_tokens": "INTEGER NOT NULL DEFAULT 0",
                "reasoning_budget_state": "VARCHAR(80) NOT NULL DEFAULT ''",
                "evidence_sketch_status": "VARCHAR(40) NOT NULL DEFAULT ''",
                "evidence_sketch_coverage": "FLOAT NOT NULL DEFAULT 0",
                "deterministic_prework_status": "VARCHAR(40) NOT NULL DEFAULT ''",
                "output_governor_status": "VARCHAR(40) NOT NULL DEFAULT ''",
                "early_close_status": "VARCHAR(40) NOT NULL DEFAULT ''",
                "cancelled_output_tokens": "INTEGER NOT NULL DEFAULT 0",
                "provider_payload_compiler_status": "VARCHAR(40) NOT NULL DEFAULT ''",
                "payload_bytes_before": "INTEGER NOT NULL DEFAULT 0",
                "payload_bytes_after": "INTEGER NOT NULL DEFAULT 0",
                "payload_bytes_avoided": "INTEGER NOT NULL DEFAULT 0",
                "payload_tokens_avoided": "INTEGER NOT NULL DEFAULT 0",
                "session_memory_status": "VARCHAR(40) NOT NULL DEFAULT ''",
                "session_memory_tokens_saved": "INTEGER NOT NULL DEFAULT 0",
                "memory_facts_used": "INTEGER NOT NULL DEFAULT 0",
                "tool_result_cache_status": "VARCHAR(40) NOT NULL DEFAULT ''",
                "tool_result_cache_hit": "BOOLEAN NOT NULL DEFAULT 0",
                "tool_result_tokens_saved": "INTEGER NOT NULL DEFAULT 0",
                "stream_coalesced_subscribers": "INTEGER NOT NULL DEFAULT 0",
                "capability_route_reason": "VARCHAR(160) NOT NULL DEFAULT ''",
                "capability_score": "FLOAT NOT NULL DEFAULT 0",
                "calibration_policy_version": "INTEGER NOT NULL DEFAULT 1",
                "output_contract_tokens_saved": "INTEGER NOT NULL DEFAULT 0",
                "verifier_receipt_status": "VARCHAR(40) NOT NULL DEFAULT ''",
                "verifier_receipt_count": "INTEGER NOT NULL DEFAULT 0",
                "decision_trace_json": "TEXT NOT NULL DEFAULT '{}'",
                "prefix_hash": "VARCHAR(64) NOT NULL DEFAULT ''",
                "adapter_profile": "VARCHAR(80) NOT NULL DEFAULT ''",
                "message_count": "INTEGER NOT NULL DEFAULT 0",
                "provider_cached_discount_usd": "FLOAT NOT NULL DEFAULT 0",
                "optimization_layers_json": "TEXT NOT NULL DEFAULT '[]'",
                "forensics_json": "TEXT NOT NULL DEFAULT '{}'",
                "context_trimmed_tokens": "INTEGER NOT NULL DEFAULT 0",
                "context_trim_source": "VARCHAR(40) NOT NULL DEFAULT ''",
            })
            await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_byte_requests_prefix_hash ON byte_requests (prefix_hash)"))
            await add_missing_columns("byte_work_claims", {
                "work_fingerprint": "VARCHAR(64) NOT NULL DEFAULT ''",
                "content_text": "TEXT NOT NULL DEFAULT ''",
                "output_section": "VARCHAR(120) NOT NULL DEFAULT ''",
                "verified_state": "VARCHAR(40) NOT NULL DEFAULT 'pending'",
                "verified_score": "FLOAT NOT NULL DEFAULT 0",
                "last_hit_at": "DATETIME",
            })
            await add_missing_columns("byte_verification_receipts", {
                "request_id": "INTEGER NOT NULL DEFAULT 0",
                "work_fingerprint": "VARCHAR(64) NOT NULL DEFAULT ''",
            })
            await add_missing_columns("byte_answer_macros", {
                "work_class_hash": "VARCHAR(64) NOT NULL DEFAULT ''",
                "determinant_hashes_json": "TEXT NOT NULL DEFAULT '[]'",
                "output_contract_hash": "VARCHAR(64) NOT NULL DEFAULT ''",
                "answer_shape_json": "TEXT NOT NULL DEFAULT '{}'",
                "section_order_json": "TEXT NOT NULL DEFAULT '[]'",
            })
            await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_byte_answer_macros_work_class_hash ON byte_answer_macros (work_class_hash)"))
            await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_byte_work_claims_work_fingerprint ON byte_work_claims (work_fingerprint)"))
            await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_byte_verification_receipts_request_id ON byte_verification_receipts (request_id)"))
            await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_byte_verification_receipts_work_fingerprint ON byte_verification_receipts (work_fingerprint)"))
            await conn.execute(
                text(
                    """
                    CREATE TABLE IF NOT EXISTS byte_triad_ledger (
                        id INTEGER PRIMARY KEY,
                        org_id INTEGER NOT NULL,
                        request_id INTEGER NOT NULL DEFAULT 0,
                        alias VARCHAR(120) NOT NULL DEFAULT '',
                        surface VARCHAR(80) NOT NULL DEFAULT '',
                        triad_state VARCHAR(40) NOT NULL DEFAULT '',
                        triad_mode VARCHAR(40) NOT NULL DEFAULT '',
                        triad_win BOOLEAN NOT NULL DEFAULT 0,
                        triad_reason VARCHAR(160) NOT NULL DEFAULT '',
                        accuracy_state VARCHAR(40) NOT NULL DEFAULT '',
                        cost_state VARCHAR(40) NOT NULL DEFAULT '',
                        latency_state VARCHAR(40) NOT NULL DEFAULT '',
                        work_class_hash VARCHAR(64) NOT NULL DEFAULT '',
                        projected_cost_delta_usd FLOAT NOT NULL DEFAULT 0,
                        projected_latency_delta_ms INTEGER NOT NULL DEFAULT 0,
                        projected_tokens_saved INTEGER NOT NULL DEFAULT 0,
                        actual_cost_delta_usd FLOAT NOT NULL DEFAULT 0,
                        actual_latency_delta_ms INTEGER NOT NULL DEFAULT 0,
                        actual_tokens_saved INTEGER NOT NULL DEFAULT 0,
                        evidence_json TEXT NOT NULL DEFAULT '{}',
                        created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                        FOREIGN KEY(org_id) REFERENCES byte_organizations (id)
                    )
                    """
                )
            )
            await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_byte_triad_ledger_org_id ON byte_triad_ledger (org_id)"))
            await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_byte_triad_ledger_request_id ON byte_triad_ledger (request_id)"))
            await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_byte_triad_ledger_work_class_hash ON byte_triad_ledger (work_class_hash)"))
            await conn.execute(
                text(
                    """
                    CREATE TABLE IF NOT EXISTS byte_batch_jobs (
                        id VARCHAR(36) PRIMARY KEY,
                        org_id INTEGER NOT NULL,
                        created_by VARCHAR(36) NOT NULL DEFAULT '',
                        status VARCHAR(40) NOT NULL DEFAULT 'queued',
                        model VARCHAR(120) NOT NULL DEFAULT '',
                        surface VARCHAR(80) NOT NULL DEFAULT 'byte_batch',
                        messages_json TEXT NOT NULL DEFAULT '[]',
                        metadata_json TEXT NOT NULL DEFAULT '{}',
                        result_content TEXT NOT NULL DEFAULT '',
                        metrics_json TEXT NOT NULL DEFAULT '{}',
                        error_code VARCHAR(80) NOT NULL DEFAULT '',
                        request_id INTEGER NOT NULL DEFAULT 0,
                        created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                        updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                        completed_at DATETIME,
                        FOREIGN KEY(org_id) REFERENCES byte_organizations (id)
                    )
                    """
                )
            )
            await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_byte_batch_jobs_org_id ON byte_batch_jobs (org_id)"))
            await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_byte_batch_jobs_status ON byte_batch_jobs (status)"))
            await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_byte_batch_jobs_request_id ON byte_batch_jobs (request_id)"))
            await conn.execute(
                text(
                    """
                    CREATE TABLE IF NOT EXISTS byte_session_memory (
                        id VARCHAR(36) PRIMARY KEY,
                        org_id INTEGER NOT NULL,
                        user_id VARCHAR(36) NOT NULL DEFAULT '',
                        session_id VARCHAR(36) NOT NULL DEFAULT '',
                        scope_hash VARCHAR(64) NOT NULL DEFAULT '',
                        fact_key VARCHAR(64) NOT NULL,
                        fact_cipher TEXT NOT NULL,
                        terms_json TEXT NOT NULL DEFAULT '[]',
                        token_count INTEGER NOT NULL DEFAULT 0,
                        source_request_id INTEGER NOT NULL DEFAULT 0,
                        sensitivity VARCHAR(40) NOT NULL DEFAULT 'normal',
                        status VARCHAR(40) NOT NULL DEFAULT 'ready',
                        reuse_count INTEGER NOT NULL DEFAULT 0,
                        last_used_at DATETIME,
                        created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                        updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                        FOREIGN KEY(org_id) REFERENCES byte_organizations (id),
                        UNIQUE(org_id, scope_hash, fact_key)
                    )
                    """
                )
            )
            await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_byte_session_memory_org_id ON byte_session_memory (org_id)"))
            await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_byte_session_memory_user_id ON byte_session_memory (user_id)"))
            await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_byte_session_memory_session_id ON byte_session_memory (session_id)"))
            await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_byte_session_memory_scope_hash ON byte_session_memory (scope_hash)"))
            await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_byte_session_memory_source_request_id ON byte_session_memory (source_request_id)"))
            await conn.execute(
                text(
                    """
                    CREATE TABLE IF NOT EXISTS byte_tool_result_cache (
                        id INTEGER PRIMARY KEY,
                        org_id INTEGER NOT NULL,
                        tool_name VARCHAR(120) NOT NULL,
                        args_hash VARCHAR(64) NOT NULL,
                        result_cipher TEXT NOT NULL,
                        terms_json TEXT NOT NULL DEFAULT '[]',
                        token_count INTEGER NOT NULL DEFAULT 0,
                        ttl_seconds INTEGER NOT NULL DEFAULT 3600,
                        sensitivity VARCHAR(40) NOT NULL DEFAULT 'normal',
                        status VARCHAR(40) NOT NULL DEFAULT 'ready',
                        reuse_count INTEGER NOT NULL DEFAULT 0,
                        last_hit_at DATETIME,
                        expires_at DATETIME,
                        created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                        FOREIGN KEY(org_id) REFERENCES byte_organizations (id),
                        UNIQUE(org_id, tool_name, args_hash)
                    )
                    """
                )
            )
            await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_byte_tool_result_cache_org_id ON byte_tool_result_cache (org_id)"))
            await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_byte_tool_result_cache_tool_name ON byte_tool_result_cache (tool_name)"))
            await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_byte_tool_result_cache_args_hash ON byte_tool_result_cache (args_hash)"))
            # Four-component innovation: the org-scoped canonical-args hash the binding path keys on.
            # Nullable + additive: a row written before this column existed reads back identically.
            await add_missing_columns("byte_tool_result_cache", {
                "canonical_args_hash": "VARCHAR(64)",
                # Semantic-reuse layer: dense canonical-args embedding (JSON list[float]). NULL on a
                # model-less box; additive, so the exact-hash path is unchanged.
                "vector_json": "TEXT",
            })
            await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_byte_tool_result_cache_canonical_args_hash ON byte_tool_result_cache (canonical_args_hash)"))
            await conn.execute(
                text(
                    """
                    CREATE TABLE IF NOT EXISTS byte_tool_policies (
                        id INTEGER PRIMARY KEY,
                        org_id INTEGER NOT NULL,
                        tool_name VARCHAR(120) NOT NULL,
                        cacheable BOOLEAN NOT NULL DEFAULT 1,
                        ttl_seconds INTEGER,
                        idempotent BOOLEAN NOT NULL DEFAULT 0,
                        read_only BOOLEAN NOT NULL DEFAULT 0,
                        sensitivity VARCHAR(40) NOT NULL DEFAULT 'normal',
                        source_version VARCHAR(80) NOT NULL DEFAULT '',
                        updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                        created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                        FOREIGN KEY(org_id) REFERENCES byte_organizations (id),
                        UNIQUE(org_id, tool_name)
                    )
                    """
                )
            )
            await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_byte_tool_policies_org_id ON byte_tool_policies (org_id)"))
            await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_byte_tool_policies_tool_name ON byte_tool_policies (tool_name)"))
            for _model_table, _model_kind, _model_metric in (
                ("byte_token_economics_models", "byte_token_economics", "r2"),
                ("byte_output_compiler_models", "byte_output_compiler", "savings"),
            ):
                await conn.execute(
                    text(
                        f"""
                        CREATE TABLE IF NOT EXISTS {_model_table} (
                            id INTEGER PRIMARY KEY,
                            org_id INTEGER NOT NULL,
                            kind VARCHAR(80) NOT NULL DEFAULT '{_model_kind}',
                            version INTEGER NOT NULL DEFAULT 0,
                            status VARCHAR(20) NOT NULL DEFAULT 'shadow',
                            model_json TEXT NOT NULL DEFAULT '{{}}',
                            n_train INTEGER NOT NULL DEFAULT 0,
                            {_model_metric} FLOAT NOT NULL DEFAULT 0,
                            trained_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                            FOREIGN KEY(org_id) REFERENCES byte_organizations (id),
                            UNIQUE(org_id, kind, version)
                        )
                        """
                    )
                )
                await conn.execute(text(f"CREATE INDEX IF NOT EXISTS ix_{_model_table}_org_id ON {_model_table} (org_id)"))
            await conn.execute(
                text(
                    """
                    CREATE TABLE IF NOT EXISTS byte_arbitrage_ledger (
                        id INTEGER PRIMARY KEY,
                        org_id INTEGER NOT NULL,
                        canonical_model VARCHAR(120) NOT NULL DEFAULT '',
                        original_alias VARCHAR(160) NOT NULL DEFAULT '',
                        selected_alias VARCHAR(160) NOT NULL DEFAULT '',
                        status VARCHAR(40) NOT NULL DEFAULT '',
                        savings_pct FLOAT NOT NULL DEFAULT 0,
                        realized_savings_usd FLOAT NOT NULL DEFAULT 0,
                        viability_score FLOAT NOT NULL DEFAULT 1,
                        effective_price FLOAT NOT NULL DEFAULT 0,
                        original_effective_price FLOAT NOT NULL DEFAULT 0,
                        quality_drift FLOAT NOT NULL DEFAULT 0,
                        provider_channel VARCHAR(40) NOT NULL DEFAULT '',
                        served_latency_ms FLOAT NOT NULL DEFAULT 0,
                        slo_class VARCHAR(40) NOT NULL DEFAULT '',
                        created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                        FOREIGN KEY(org_id) REFERENCES byte_organizations (id)
                    )
                    """
                )
            )
            await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_byte_arbitrage_ledger_org_id ON byte_arbitrage_ledger (org_id)"))
            await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_byte_arbitrage_ledger_canonical_model ON byte_arbitrage_ledger (canonical_model)"))
            await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_byte_arbitrage_ledger_created_at ON byte_arbitrage_ledger (created_at)"))
            await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_byte_arbitrage_ledger_org_created ON byte_arbitrage_ledger (org_id, created_at)"))
            await conn.execute(
                text(
                    """
                    CREATE TABLE IF NOT EXISTS byte_model_equivalence (
                        id INTEGER PRIMARY KEY,
                        org_id INTEGER,
                        canonical_model VARCHAR(120) NOT NULL DEFAULT '',
                        group_key VARCHAR(120) NOT NULL DEFAULT '',
                        provider_channel VARCHAR(40) NOT NULL DEFAULT '',
                        model_id VARCHAR(240) NOT NULL DEFAULT '',
                        equivalent BOOLEAN NOT NULL DEFAULT 1,
                        measured_quality_drift FLOAT NOT NULL DEFAULT 0,
                        sample_count INTEGER NOT NULL DEFAULT 0,
                        note VARCHAR(240) NOT NULL DEFAULT '',
                        updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                        created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                        FOREIGN KEY(org_id) REFERENCES byte_organizations (id),
                        UNIQUE(org_id, canonical_model, provider_channel, model_id)
                    )
                    """
                )
            )
            await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_byte_model_equivalence_org_id ON byte_model_equivalence (org_id)"))
            await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_byte_model_equivalence_canonical_model ON byte_model_equivalence (canonical_model)"))
            await conn.execute(
                text(
                    """
                    CREATE TABLE IF NOT EXISTS byte_model_capability_observations (
                        id INTEGER PRIMARY KEY,
                        org_id INTEGER NOT NULL,
                        alias VARCHAR(120) NOT NULL,
                        model_id VARCHAR(240) NOT NULL DEFAULT '',
                        adapter_profile VARCHAR(80) NOT NULL DEFAULT '',
                        capability_json TEXT NOT NULL DEFAULT '{}',
                        request_count INTEGER NOT NULL DEFAULT 0,
                        avg_latency_ms FLOAT NOT NULL DEFAULT 0,
                        avg_ttft_ms FLOAT NOT NULL DEFAULT 0,
                        verifier_pass_rate FLOAT NOT NULL DEFAULT 0,
                        avg_cost_usd FLOAT NOT NULL DEFAULT 0,
                        error_rate FLOAT NOT NULL DEFAULT 0,
                        last_reason VARCHAR(160) NOT NULL DEFAULT '',
                        created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                        updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                        FOREIGN KEY(org_id) REFERENCES byte_organizations (id),
                        UNIQUE(org_id, alias)
                    )
                    """
                )
            )
            await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_byte_model_capability_observations_org_id ON byte_model_capability_observations (org_id)"))
            await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_byte_model_capability_observations_alias ON byte_model_capability_observations (alias)"))
            await conn.execute(
                text(
                    """
                    CREATE TABLE IF NOT EXISTS byte_optimization_policies (
                        id INTEGER PRIMARY KEY,
                        org_id INTEGER NOT NULL,
                        policy_key VARCHAR(80) NOT NULL DEFAULT 'adaptive',
                        scope_hash VARCHAR(64) NOT NULL DEFAULT '',
                        action_key VARCHAR(80) NOT NULL,
                        status VARCHAR(40) NOT NULL DEFAULT 'observing',
                        reason VARCHAR(160) NOT NULL DEFAULT '',
                        confidence FLOAT NOT NULL DEFAULT 0,
                        wins INTEGER NOT NULL DEFAULT 0,
                        losses INTEGER NOT NULL DEFAULT 0,
                        no_opportunities INTEGER NOT NULL DEFAULT 0,
                        version INTEGER NOT NULL DEFAULT 1,
                        created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                        updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                        FOREIGN KEY(org_id) REFERENCES byte_organizations (id),
                        UNIQUE(org_id, scope_hash, action_key)
                    )
                    """
                )
            )
            await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_byte_optimization_policies_org_id ON byte_optimization_policies (org_id)"))
            await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_byte_optimization_policies_policy_key ON byte_optimization_policies (policy_key)"))
            await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_byte_optimization_policies_scope_hash ON byte_optimization_policies (scope_hash)"))
            await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_byte_optimization_policies_action_key ON byte_optimization_policies (action_key)"))
            await add_missing_columns("byte_cache_entries", {
                "prompt_hash": "VARCHAR(64) NOT NULL DEFAULT ''",
                "prompt_cipher": "TEXT NOT NULL DEFAULT ''",
                "semantic_terms_json": "TEXT NOT NULL DEFAULT '[]'",
                "speculative": "BOOLEAN NOT NULL DEFAULT 0",
                "prompt_tokens": "INTEGER NOT NULL DEFAULT 0",
                "completion_tokens": "INTEGER NOT NULL DEFAULT 0",
                "quality_guard_state": "VARCHAR(40) NOT NULL DEFAULT 'quality_held'",
                "reuse_count": "INTEGER NOT NULL DEFAULT 0",
                "last_hit_at": "DATETIME",
                "expires_at": "DATETIME",
            })
            await add_missing_columns("byte_kv_cache_policies", {
                "cache_mode": "VARCHAR(40) NOT NULL DEFAULT 'hybrid'",
                "semantic_threshold": "FLOAT NOT NULL DEFAULT 0.62",
                "semantic_max_candidates": "INTEGER NOT NULL DEFAULT 12",
            })
            await repair_kv_cache_policy_indexes()
            await add_missing_columns("byte_kv_cache_chunks", {
                "semantic_fingerprint": "VARCHAR(80) NOT NULL DEFAULT ''",
                "semantic_terms_json": "TEXT NOT NULL DEFAULT '[]'",
            })
            await add_missing_columns("byte_kv_cache_events", {
                "cache_mode": "VARCHAR(40) NOT NULL DEFAULT 'hybrid'",
                "exact_hit_tokens": "INTEGER NOT NULL DEFAULT 0",
                "semantic_hit_tokens": "INTEGER NOT NULL DEFAULT 0",
                "semantic_similarity": "FLOAT NOT NULL DEFAULT 0",
            })
            await add_missing_columns("byte_optimization_benchmark_runs", {
                "dominance_status": "VARCHAR(40) NOT NULL DEFAULT 'neutral'",
            })
            await drop_obsolete_columns("byte_requests", [
                "attention_pressure_score",
                "speculator_profile",
                "speculator_status",
                "speculator_mode",
                "draft_tokens",
                "accept_rate",
                "accepted_tokens",
                "rejected_tokens",
                "speculator_latency_ms",
                "quantizer_profile",
                "quantizer_status",
                "quantizer_format",
                "quantizer_latency_ms",
                "quantizer_error_code",
                "attention_profile",
                "attention_status",
                "attention_kernel",
                "attention_latency_ms",
                "attention_error_code",
            ])
            await drop_obsolete_columns("byte_optimization_settings", [
                "draft_verify_enabled",
            ])


async def get_session() -> AsyncIterator[AsyncSession]:
    # On a streaming client disconnect the request task is cancelled mid-yield; guard
    # teardown so a closing/cancelled aiosqlite connection can't surface as an unhandled
    # ASGI error ("Connection closed").
    session = SessionLocal()
    try:
        yield session
    finally:
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await session.close()
