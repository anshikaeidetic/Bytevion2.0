"""Byte automatic exact-endpoint optimization policy.

Revision ID: 0112
Revises: 0111
Create Date: 2026-07-11
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0112"
down_revision = "0111"
branch_labels = None
depends_on = None

_REQUEST_COLUMNS_TO_KEEP = {
    "alias",
    "attribution_json",
    "baseline_alias",
    "batch_job_id",
    "bcu_breakdown_json",
    "bcu_fee_micro_usd",
    "bcu_rate_snapshot_id",
    "bcu_total_micro",
    "billable",
    "billing_currency",
    "byte_alias",
    "byte_cost_usd",
    "byte_overhead_ms",
    "byte_supplier_cost_micro_usd",
    "cache_layer",
    "cache_skipped_input_tokens",
    "cache_skipped_output_tokens",
    "coalesced_requests",
    "compare_pair_id",
    "compare_side",
    "cost_reduction_pct",
    "cost_usd",
    "created_at",
    "customer_bill_micro_usd",
    "endpoint_identity",
    "endpoint_identity_match",
    "error_code",
    "forensics_json",
    "harness",
    "id",
    "input_price_per_million",
    "invoice_currency",
    "is_comparison",
    "latency_ms",
    "measurement_basis",
    "method_family",
    "method_ids_json",
    "no_opportunity_reason",
    "opportunity_state",
    "optimization_layers_json",
    "org_id",
    "output_price_per_million",
    "pass_through_micro_usd",
    "physical_input_tokens_removed",
    "premium_micro_usd",
    "price_snapshot_id",
    "pricing_status",
    "provider_cached_discount_usd",
    "provider_cached_input_tokens",
    "provider_cache_write_input_tokens",
    "provider_call_skipped",
    "provider_latency_ms",
    "quality_gate_state",
    "quality_result",
    "raw_cost_usd",
    "savings_usd",
    "selected_alias",
    "stage_timings_json",
    "status",
    "surface",
    "tokens_in",
    "tokens_out",
    "ttft_ms",
    "usage_source",
    "value_share_micro_usd",
}

_CACHE_COLUMNS_TO_KEEP = {
    "alias",
    "answer_cipher",
    "cache_key",
    "completion_tokens",
    "created_at",
    "expires_at",
    "id",
    "last_hit_at",
    "org_id",
    "prompt_tokens",
    "reuse_count",
    "usage_state",
}

_WORKLOAD_PLAN_COLUMNS_TO_KEEP = {
    "created_at",
    "id",
    "org_id",
    "plan_hash",
    "plan_ir_json",
    "plan_signature",
    "status",
    "task_text_cipher",
}

_PLAN_NODE_COLUMNS_TO_KEEP = {
    "actual_cost_usd",
    "actual_latency_ms",
    "actual_request_id",
    "id",
    "node_id",
    "plan_id",
    "selected_alias",
    "status",
    "work_class_hash",
}

_RECEIPT_ENTRY_COLUMNS_TO_KEEP = {
    "bcu_fee_micro_usd",
    "byte_cost_usd",
    "byte_supplier_cost_micro_usd",
    "cache_skipped_input_tokens",
    "created_at",
    "customer_bill_micro_usd",
    "endpoint_identity",
    "endpoint_identity_match",
    "entry_hash",
    "id",
    "measurement_basis",
    "method_ids_json",
    "no_opportunity_reason",
    "opportunity_state",
    "org_id",
    "physical_input_tokens_removed",
    "prev_hash",
    "price_snapshot_id",
    "provider_cached_input_tokens",
    "provider_cache_write_input_tokens",
    "quality_result",
    "raw_cost_usd",
    "request_id",
    "savings_usd",
    "schema_version",
    "seq",
    "usage_state",
}

_RECEIPT_CHECKPOINT_COLUMNS_TO_KEEP = {
    "count",
    "eligible_count",
    "endpoint_mismatch_count",
    "head_hash",
    "id",
    "no_opportunity_count",
    "org_id",
    "quality_failure_count",
    "schema_version",
    "signature",
    "signed_at",
    "total_bcu_fee_micro_usd",
    "total_byte_usd",
    "total_cache_skipped_input_tokens",
    "total_customer_bill_micro_usd",
    "total_physical_input_tokens_removed",
    "total_provider_cached_input_tokens",
    "total_provider_cache_write_input_tokens",
    "total_raw_usd",
    "total_savings_usd",
    "total_supplier_cost_micro_usd",
    "window_end",
    "window_start",
}

_RETIRED_TABLES = (
    "byte_adaptive_temp_models",
    "byte_alerts",
    "byte_answer_macros",
    "byte_arbitrage_ledger",
    "byte_attachment_budgets",
    "byte_attention_benchmark_runs",
    "byte_attention_probes",
    "byte_attention_source_pins",
    "byte_baseline_policies",
    "byte_baseline_routes",
    "byte_cache_thresholds",
    "byte_calibration_runs",
    "byte_cli_tokens",
    "byte_compact_runs",
    "byte_compression_runs",
    "byte_compressor_models",
    "byte_compressor_profiles",
    "byte_device_authorizations",
    "byte_draft_training_jobs",
    "byte_engine_profiles",
    "byte_evaluation_runs",
    "byte_exchange_outcomes",
    "byte_futures_ledger",
    "byte_image_quality_probes",
    "byte_image_route_decisions",
    "byte_immune_rules",
    "byte_immune_stats",
    "byte_kv_cache_chunks",
    "byte_kv_cache_events",
    "byte_kv_cache_policies",
    "byte_lexicon_motifs",
    "byte_media_probes",
    "byte_metric_snapshots",
    "byte_model_equivalence",
    "byte_model_routing_stats",
    "byte_optimization_benchmark_runs",
    "byte_optimization_policies",
    "byte_optimization_settings",
    "byte_output_compiler_models",
    "byte_policy_rules",
    "byte_quantization_artifacts",
    "byte_quantization_profiles",
    "byte_reasoning_models",
    "byte_reranker_models",
    "byte_reuse_calibrator_state",
    "byte_reuse_validity_models",
    "byte_router_decisions",
    "byte_router_models",
    "byte_router_policies",
    "byte_router_profiles",
    "byte_salvage_stats",
    "byte_sandbox_profiles",
    "byte_sandbox_runs",
    "byte_self_consistency_models",
    "byte_session_memory",
    "byte_speculator_profiles",
    "byte_speculator_runs",
    "byte_token_economics_models",
    "byte_tool_policies",
    "byte_tool_result_cache",
    "byte_tool_usage_priors",
    "byte_toolspace_pages",
    "byte_triad_ledger",
    "byte_triad_value_models",
    "byte_usage_daily",
    "byte_verifier_confidence_models",
    "byte_video_quality_probes",
    "byte_video_route_decisions",
    "byte_voice_fingerprints",
    "byte_voice_reuse_cache",
    "byte_voice_route_decisions",
    "byte_warm_prefixes",
    "byte_work_claims",
    "byte_quantization_jobs",
)


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    organization_columns = {
        column["name"] for column in inspector.get_columns("byte_organizations")
    }
    if "media_pipeline_override" in organization_columns:
        with op.batch_alter_table("byte_organizations") as batch:
            batch.drop_column("media_pipeline_override")

    attachment_columns = {
        column["name"] for column in inspector.get_columns("byte_attachments")
    }
    retired_attachment_columns = {
        "dense_prefix_hash",
        "dense_status",
        "dense_token_estimate",
        "dense_version",
        "image_tier_last",
        "voice_duration_ms",
        "voice_fingerprint",
        "voice_tier_last",
        "voice_transcript_id",
    }
    with op.batch_alter_table("byte_attachments") as batch:
        for name in sorted(attachment_columns & retired_attachment_columns):
            batch.drop_column(name)

    voice_segment_columns = {
        column["name"] for column in inspector.get_columns("byte_voice_segments")
    }
    with op.batch_alter_table("byte_voice_segments") as batch:
        for name in sorted(
            voice_segment_columns
            & {"embed_vector_id", "is_hallucination_filtered", "needs_rescore"}
        ):
            batch.drop_column(name)

    with op.batch_alter_table("byte_client_keys") as batch:
        batch.add_column(sa.Column("harness", sa.String(length=80), nullable=False, server_default=""))
        batch.add_column(sa.Column("model_alias", sa.String(length=120), nullable=False, server_default=""))
        batch.drop_column("optimization_overrides_json")
        batch.drop_column("preset")

    provider_columns = {column["name"] for column in inspector.get_columns("byte_provider_models")}
    if "compare_enabled" in provider_columns:
        with op.batch_alter_table("byte_provider_models") as batch:
            batch.drop_column("compare_enabled")

    request_columns = {column["name"] for column in inspector.get_columns("byte_requests")}
    request_additions = {
        "cache_skipped_input_tokens": sa.Column("cache_skipped_input_tokens", sa.Integer(), nullable=False, server_default="0"),
        "cache_skipped_output_tokens": sa.Column("cache_skipped_output_tokens", sa.Integer(), nullable=False, server_default="0"),
        "endpoint_identity": sa.Column("endpoint_identity", sa.String(length=64), nullable=False, server_default=""),
        "endpoint_identity_match": sa.Column("endpoint_identity_match", sa.Boolean(), nullable=False, server_default=sa.true()),
        "harness": sa.Column("harness", sa.String(length=80), nullable=False, server_default=""),
        "measurement_basis": sa.Column("measurement_basis", sa.String(length=40), nullable=False, server_default="none"),
        "physical_input_tokens_removed": sa.Column("physical_input_tokens_removed", sa.Integer(), nullable=False, server_default="0"),
        "provider_cached_input_tokens": sa.Column("provider_cached_input_tokens", sa.Integer(), nullable=False, server_default="0"),
        "provider_cache_write_input_tokens": sa.Column("provider_cache_write_input_tokens", sa.Integer(), nullable=False, server_default="0"),
        "quality_result": sa.Column("quality_result", sa.String(length=40), nullable=False, server_default="not_measured"),
    }
    for index in inspector.get_indexes("byte_requests"):
        columns = set(index.get("column_names") or [])
        if columns - _REQUEST_COLUMNS_TO_KEEP:
            op.drop_index(str(index["name"]), table_name="byte_requests")
    with op.batch_alter_table("byte_requests") as batch:
        for name, column in request_additions.items():
            if name not in request_columns:
                batch.add_column(column)
        for name in sorted(request_columns - _REQUEST_COLUMNS_TO_KEEP):
            batch.drop_column(name)

    cache_columns = {column["name"] for column in inspector.get_columns("byte_cache_entries")}
    for index in inspector.get_indexes("byte_cache_entries"):
        columns = set(index.get("column_names") or [])
        if columns - _CACHE_COLUMNS_TO_KEEP:
            op.drop_index(str(index["name"]), table_name="byte_cache_entries")
    with op.batch_alter_table("byte_cache_entries") as batch:
        if "usage_state" not in cache_columns:
            batch.add_column(sa.Column("usage_state", sa.String(length=24), nullable=False, server_default="trusted"))
        for name in sorted(cache_columns - _CACHE_COLUMNS_TO_KEEP):
            batch.drop_column(name)

    workload_columns = {column["name"] for column in inspector.get_columns("byte_workload_plans")}
    with op.batch_alter_table("byte_workload_plans") as batch:
        for name in sorted(workload_columns - _WORKLOAD_PLAN_COLUMNS_TO_KEEP):
            batch.drop_column(name)

    node_columns = {column["name"] for column in inspector.get_columns("byte_plan_nodes")}
    for index in inspector.get_indexes("byte_plan_nodes"):
        columns = set(index.get("column_names") or [])
        if columns - _PLAN_NODE_COLUMNS_TO_KEEP:
            op.drop_index(str(index["name"]), table_name="byte_plan_nodes")
    with op.batch_alter_table("byte_plan_nodes") as batch:
        if "actual_request_id" not in node_columns:
            batch.add_column(sa.Column("actual_request_id", sa.Integer(), nullable=False, server_default="0"))
        if "actual_cost_usd" not in node_columns:
            batch.add_column(sa.Column("actual_cost_usd", sa.Float(), nullable=False, server_default="0"))
        if "actual_latency_ms" not in node_columns:
            batch.add_column(sa.Column("actual_latency_ms", sa.Integer(), nullable=False, server_default="0"))
        for name in sorted(node_columns - _PLAN_NODE_COLUMNS_TO_KEEP):
            batch.drop_column(name)

    ledger_columns = {column["name"] for column in inspector.get_columns("byte_usage_ledger")}
    with op.batch_alter_table("byte_usage_ledger") as batch:
        if "service_class" not in ledger_columns:
            batch.add_column(sa.Column("service_class", sa.String(length=40), nullable=False, server_default="exact_endpoint"))
        if "route_class" in ledger_columns:
            batch.drop_column("route_class")

    receipt_columns = {column["name"] for column in inspector.get_columns("byte_receipt_entries")}
    receipt_additions = {
        "cache_skipped_input_tokens": sa.Column("cache_skipped_input_tokens", sa.Integer(), nullable=False, server_default="0"),
        "endpoint_identity": sa.Column("endpoint_identity", sa.String(length=64), nullable=False, server_default=""),
        "endpoint_identity_match": sa.Column("endpoint_identity_match", sa.Boolean(), nullable=False, server_default=sa.true()),
        "measurement_basis": sa.Column("measurement_basis", sa.String(length=40), nullable=False, server_default="none"),
        "method_ids_json": sa.Column("method_ids_json", sa.Text(), nullable=False, server_default="[]"),
        "no_opportunity_reason": sa.Column("no_opportunity_reason", sa.String(length=160), nullable=False, server_default=""),
        "opportunity_state": sa.Column("opportunity_state", sa.String(length=40), nullable=False, server_default="no_safe_opportunity"),
        "physical_input_tokens_removed": sa.Column("physical_input_tokens_removed", sa.Integer(), nullable=False, server_default="0"),
        "provider_cached_input_tokens": sa.Column("provider_cached_input_tokens", sa.Integer(), nullable=False, server_default="0"),
        "provider_cache_write_input_tokens": sa.Column("provider_cache_write_input_tokens", sa.Integer(), nullable=False, server_default="0"),
        "quality_result": sa.Column("quality_result", sa.String(length=40), nullable=False, server_default="not_measured"),
        "usage_state": sa.Column("usage_state", sa.String(length=24), nullable=False, server_default="not_measured"),
    }
    with op.batch_alter_table("byte_receipt_entries") as batch:
        for name, column in receipt_additions.items():
            if name not in receipt_columns:
                batch.add_column(column)
        for name in sorted(receipt_columns - _RECEIPT_ENTRY_COLUMNS_TO_KEEP):
            batch.drop_column(name)
        batch.alter_column("schema_version", server_default="byte.exact.receipt.v1")

    checkpoint_columns = {column["name"] for column in inspector.get_columns("byte_receipt_checkpoints")}
    checkpoint_additions = {
        "eligible_count": sa.Column("eligible_count", sa.Integer(), nullable=False, server_default="0"),
        "endpoint_mismatch_count": sa.Column("endpoint_mismatch_count", sa.Integer(), nullable=False, server_default="0"),
        "no_opportunity_count": sa.Column("no_opportunity_count", sa.Integer(), nullable=False, server_default="0"),
        "quality_failure_count": sa.Column("quality_failure_count", sa.Integer(), nullable=False, server_default="0"),
        "total_cache_skipped_input_tokens": sa.Column("total_cache_skipped_input_tokens", sa.BigInteger(), nullable=False, server_default="0"),
        "total_physical_input_tokens_removed": sa.Column("total_physical_input_tokens_removed", sa.BigInteger(), nullable=False, server_default="0"),
        "total_provider_cached_input_tokens": sa.Column("total_provider_cached_input_tokens", sa.BigInteger(), nullable=False, server_default="0"),
        "total_provider_cache_write_input_tokens": sa.Column("total_provider_cache_write_input_tokens", sa.BigInteger(), nullable=False, server_default="0"),
    }
    with op.batch_alter_table("byte_receipt_checkpoints") as batch:
        for name, column in checkpoint_additions.items():
            if name not in checkpoint_columns:
                batch.add_column(column)
        for name in sorted(checkpoint_columns - _RECEIPT_CHECKPOINT_COLUMNS_TO_KEEP):
            batch.drop_column(name)

    op.create_table(
        "byte_optimization_gate_cells",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("cell_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("adapter_profile", sa.String(length=80), nullable=False),
        sa.Column("endpoint_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("model_alias", sa.String(length=120), nullable=False),
        sa.Column("api_surface", sa.String(length=80), nullable=False),
        sa.Column("workload_family", sa.String(length=80), nullable=False),
        sa.Column("stream_mode", sa.String(length=20), nullable=False),
        sa.Column("tool_mode", sa.String(length=20), nullable=False),
        sa.Column("modality", sa.String(length=40), nullable=False),
        sa.Column("harness", sa.String(length=80), nullable=False),
        sa.Column("method_id", sa.String(length=80), nullable=False),
        sa.Column("method_version", sa.String(length=40), nullable=False),
        sa.Column("activation_state", sa.String(length=24), nullable=False, server_default="observing"),
        sa.Column("consecutive_passing_windows", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("last_window_end_sample_id", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("latest_window_samples", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("eligible_samples", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("cost_reduction_pct", sa.Float(), nullable=False, server_default="0"),
        sa.Column("cost_reduction_lcb_pct", sa.Float(), nullable=False, server_default="0"),
        sa.Column("ttft_delta_ucb_ms", sa.Float(), nullable=False, server_default="0"),
        sa.Column("p50_delta_ucb_ms", sa.Float(), nullable=False, server_default="0"),
        sa.Column("p95_delta_ucb_ms", sa.Float(), nullable=False, server_default="0"),
        sa.Column("observed_direct_p50_ms", sa.Float(), nullable=False, server_default="0"),
        sa.Column("predicted_overhead_ms", sa.Float(), nullable=False, server_default="0"),
        sa.Column("direct_pass_byte_fail_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("last_failure_reason", sa.String(length=240), nullable=False, server_default=""),
        sa.Column("last_evaluated_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("activated_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("demoted_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint(
            "org_id",
            "adapter_profile",
            "endpoint_fingerprint",
            "model_alias",
            "api_surface",
            "workload_family",
            "stream_mode",
            "tool_mode",
            "modality",
            "harness",
            "method_id",
            "method_version",
            name="uq_byte_optimization_gate_cell",
        ),
    )
    op.create_index("ix_byte_optimization_gate_cells_org_id", "byte_optimization_gate_cells", ["org_id"])
    op.create_index("ix_byte_optimization_gate_cells_cell_fingerprint", "byte_optimization_gate_cells", ["cell_fingerprint"])
    op.create_index("ix_byte_optimization_gate_cells_activation_state", "byte_optimization_gate_cells", ["activation_state"])
    op.create_index("ix_byte_optimization_gate_cells_lookup", "byte_optimization_gate_cells", ["org_id", "cell_fingerprint", "activation_state"])

    op.create_table(
        "byte_optimization_paired_samples",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("pair_id", sa.String(length=36), nullable=False),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("gate_cell_id", sa.Integer(), sa.ForeignKey("byte_optimization_gate_cells.id"), nullable=False),
        sa.Column("request_id", sa.Integer(), sa.ForeignKey("byte_requests.id"), nullable=True),
        sa.Column("randomized_order", sa.String(length=20), nullable=False),
        sa.Column("direct_endpoint_identity", sa.String(length=64), nullable=False),
        sa.Column("byte_endpoint_identity", sa.String(length=64), nullable=False),
        sa.Column("direct_payload_hash", sa.String(length=64), nullable=False),
        sa.Column("byte_payload_hash", sa.String(length=64), nullable=False),
        sa.Column("endpoint_identity_match", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("eligible", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("no_opportunity_reason", sa.String(length=120), nullable=False, server_default=""),
        sa.Column("measurement_basis", sa.String(length=40), nullable=False, server_default="paired_measured"),
        sa.Column("direct_usage_state", sa.String(length=24), nullable=False, server_default="trusted"),
        sa.Column("byte_usage_state", sa.String(length=24), nullable=False, server_default="trusted"),
        sa.Column("direct_input_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("direct_output_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("byte_input_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("byte_output_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("cache_skipped_input_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("provider_cached_input_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("provider_cache_write_input_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("physical_input_tokens_removed", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("direct_cost_usd", sa.Float(), nullable=False, server_default="0"),
        sa.Column("byte_cost_usd", sa.Float(), nullable=False, server_default="0"),
        sa.Column("direct_ttft_ms", sa.Float(), nullable=False, server_default="0"),
        sa.Column("byte_ttft_ms", sa.Float(), nullable=False, server_default="0"),
        sa.Column("direct_latency_ms", sa.Float(), nullable=False, server_default="0"),
        sa.Column("byte_latency_ms", sa.Float(), nullable=False, server_default="0"),
        sa.Column("byte_planning_ms", sa.Float(), nullable=False, server_default="0"),
        sa.Column("byte_cache_lookup_ms", sa.Float(), nullable=False, server_default="0"),
        sa.Column("byte_persistence_ms", sa.Float(), nullable=False, server_default="0"),
        sa.Column("direct_retries", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("byte_retries", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("quality_validator", sa.String(length=80), nullable=False, server_default=""),
        sa.Column("direct_quality_passed", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("byte_quality_passed", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("quality_result_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("method_ids_json", sa.Text(), nullable=False, server_default="[]"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_index("ix_byte_optimization_paired_samples_pair_id", "byte_optimization_paired_samples", ["pair_id"], unique=True)
    op.create_index("ix_byte_optimization_paired_samples_org_id", "byte_optimization_paired_samples", ["org_id"])
    op.create_index("ix_byte_optimization_paired_samples_gate_cell_id", "byte_optimization_paired_samples", ["gate_cell_id"])
    op.create_index("ix_byte_optimization_paired_samples_request_id", "byte_optimization_paired_samples", ["request_id"])
    op.create_index("ix_byte_optimization_paired_samples_eligible", "byte_optimization_paired_samples", ["eligible"])
    op.create_index("ix_byte_optimization_paired_samples_created_at", "byte_optimization_paired_samples", ["created_at"])
    op.create_index("ix_byte_optimization_paired_samples_window", "byte_optimization_paired_samples", ["org_id", "gate_cell_id", "created_at"])

    op.create_table(
        "byte_request_method_effects",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("request_id", sa.Integer(), sa.ForeignKey("byte_requests.id"), nullable=False),
        sa.Column("paired_sample_id", sa.Integer(), sa.ForeignKey("byte_optimization_paired_samples.id"), nullable=True),
        sa.Column("gate_cell_id", sa.Integer(), sa.ForeignKey("byte_optimization_gate_cells.id"), nullable=True),
        sa.Column("method_id", sa.String(length=80), nullable=False),
        sa.Column("method_version", sa.String(length=40), nullable=False),
        sa.Column("eligibility_state", sa.String(length=40), nullable=False, server_default="ineligible"),
        sa.Column("activation_state", sa.String(length=24), nullable=False, server_default="observing"),
        sa.Column("applied", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("no_opportunity_reason", sa.String(length=120), nullable=False, server_default=""),
        sa.Column("measurement_basis", sa.String(length=40), nullable=False, server_default="none"),
        sa.Column("usage_state", sa.String(length=24), nullable=False, server_default="not_measured"),
        sa.Column("physical_input_tokens_removed", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("cache_skipped_input_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("provider_cached_input_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("provider_cache_write_input_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("measured_savings_usd", sa.Float(), nullable=False, server_default="0"),
        sa.Column("overhead_ms", sa.Float(), nullable=False, server_default="0"),
        sa.Column("quality_result", sa.String(length=24), nullable=False, server_default="not_measured"),
        sa.Column("endpoint_identity_match", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("telemetry_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("request_id", "method_id", "method_version", name="uq_byte_request_method_effect"),
    )
    op.create_index("ix_byte_request_method_effects_org_id", "byte_request_method_effects", ["org_id"])
    op.create_index("ix_byte_request_method_effects_request_id", "byte_request_method_effects", ["request_id"])
    op.create_index("ix_byte_request_method_effects_paired_sample_id", "byte_request_method_effects", ["paired_sample_id"])
    op.create_index("ix_byte_request_method_effects_gate_cell_id", "byte_request_method_effects", ["gate_cell_id"])
    op.create_index("ix_byte_request_method_effects_org_method", "byte_request_method_effects", ["org_id", "method_id", "created_at"])

    existing_tables = set(inspector.get_table_names())
    retired = [table for table in _RETIRED_TABLES if table in existing_tables]
    if op.get_bind().dialect.name == "postgresql":
        for table in retired:
            op.execute(sa.text(f'DROP TABLE IF EXISTS "{table}" CASCADE'))
    else:
        for table in retired:
            op.drop_table(table)


def downgrade() -> None:
    raise RuntimeError("0112 is an irreversible retirement migration")
