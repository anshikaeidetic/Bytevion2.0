from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

from byte_api.optimization_overview import measured_impact
from byte_api.request_metrics import build_layer_deltas, build_optimization_layers


ROOT = Path(__file__).resolve().parents[3]


def load_quality_module():
    spec = importlib.util.spec_from_file_location("code_quality_audit", ROOT / "scripts" / "code_quality_audit.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_quality_gate_allows_baseline_and_blocks_worsening(tmp_path: Path) -> None:
    audit_module = load_quality_module()
    package = tmp_path / "pkg"
    package.mkdir()
    (tmp_path / "README.md").write_text("quality fixture\n", encoding="utf-8")
    source = package / "sample.py"
    source.write_text(
        "def route(value):\n"
        "    if value:\n"
        "        return 1\n"
        "    return 0\n",
        encoding="utf-8",
    )
    thresholds = {
        "python_complexity": 1,
        "duplicate_block_lines": 10,
        "file_lines": {".py": 200, ".md": 200},
    }
    audit = audit_module.run_audit(tmp_path, tracked_dirs=[Path("pkg")], required_docs=["README.md"], thresholds=thresholds)
    baseline = audit_module.build_baseline(audit)
    assert audit_module.check_gate(audit, baseline)["ok"]

    source.write_text(
        "def route(value):\n"
        "    if value:\n"
        "        if value > 2:\n"
        "            return 2\n"
        "        return 1\n"
        "    return 0\n",
        encoding="utf-8",
    )
    worsened = audit_module.run_audit(tmp_path, tracked_dirs=[Path("pkg")], required_docs=["README.md"], thresholds=thresholds)
    gate = audit_module.check_gate(worsened, baseline)
    assert not gate["ok"]
    assert any("complexity increased" in failure for failure in gate["failures"])


def test_quality_audit_detects_visible_text_regressions(tmp_path: Path) -> None:
    audit_module = load_quality_module()
    package = tmp_path / "pkg"
    package.mkdir()
    (tmp_path / "README.md").write_text("quality fixture\n", encoding="utf-8")
    (package / "panel.tsx").write_text("export const label = 'proof ' + 'stream';\n", encoding="utf-8")
    audit = audit_module.run_audit(
        tmp_path,
        tracked_dirs=[Path("pkg")],
        required_docs=["README.md"],
        thresholds={"python_complexity": 20, "duplicate_block_lines": 10, "file_lines": {".tsx": 200, ".md": 200}},
    )
    assert audit["metrics"]["brand_regression_count"] == 0

    old_label = "proof " + "stream"
    (package / "panel.tsx").write_text(f"export const label = '{old_label}';\n", encoding="utf-8")
    audit = audit_module.run_audit(
        tmp_path,
        tracked_dirs=[Path("pkg")],
        required_docs=["README.md"],
        thresholds={"python_complexity": 20, "duplicate_block_lines": 10, "file_lines": {".tsx": 200, ".md": 200}},
    )
    assert audit["metrics"]["brand_regression_count"] == 1


def test_request_metric_layer_helpers_keep_signed_outcomes() -> None:
    context = {
        "adaptive_policy": {"status": "active"},
        "billing_summary": {"cache_savings_usd": 0.012, "routing_savings_usd": 0.0},
        "batch_job_id": "",
        "capability_route_reason": "observed",
        "capability_score": 0.72,
        "code_delta_status": "prepared_not_reported",
        "context_tokens_saved": 15,
        "cost_delta_usd": -0.012,
        "evidence_sketch": {"tokens_saved": 4},
        "native_outcome": {"provider_cache_state": "measured"},
        "optimizations": {"gateway_slo_scheduler": True, "output_bound": True, "verification_status": "verified"},
        "output_contract_status": "prepared",
        "output_contract_tokens_saved": 9,
        "output_governor": {"tokens_saved": 3},
        "prediction_prepared_tokens": 20,
        "prompt_module": {"tokens_saved": 5},
        "provider_cached_tokens": 40,
        "provider_call_skipped": True,
        "provider_payload_compiler": {"status": "compiled", "tokens_avoided": 2},
        "quality_guard_state": "held",
        "queue_wait_ms": 8,
        "rag_budget_status": "optimized",
        "reasoning_governor": {"budget_tokens": 32},
        "repair_attempts": 0,
        "repair_status": "not_needed",
        "response_reuse": {"status": "hit"},
        "retrieval_tokens_saved": 12,
        "reused_output_tokens": 55,
        "savings_ledger_state": "signed_win",
        "schema_tokens_avoided": 6,
        "session_memory": {"status": "used", "tokens_saved": 11},
        "single_model_governor": {"status": "active"},
        "slo_metrics": {"status": "active", "stream_subscribers": 2},
        "tool_contract_status": "optimized",
        "tool_result_cache": {"status": "hit", "tokens_saved": 7},
        "triad_mode": "full_reuse",
        "triad_win": True,
        "verifier_receipt_count": 3,
        "verifier_receipt_status": "held",
    }
    layers = build_optimization_layers(context)
    deltas = build_layer_deltas(context)
    assert layers["verified_reuse"] == "won"
    assert layers["runtime_evidence"] == "measured"
    assert deltas["verified_reuse"] == 0.012
    assert deltas["single_model_governor"] == 20
    assert deltas["streaming_coalescing"] == 2


def test_measured_impact_aggregates_selected_rows() -> None:
    rows = [
        SimpleNamespace(active=True, cost=0.2, latency=50, tokens=10),
        SimpleNamespace(active=False, cost=0.9, latency=500, tokens=99),
        SimpleNamespace(active=True, cost=0.3, latency=25, tokens=5),
    ]
    result = measured_impact(
        rows,
        lambda row: row.active,
        cost_selector=lambda row: row.cost,
        latency_selector=lambda row: row.latency,
        tokens_selector=lambda row: row.tokens,
    )
    assert result["requests"] == 2
    assert result["cost_saved_usd"] == 0.5
    assert result["latency_saved_ms"] == 75
    assert result["tokens_saved"] == 15
