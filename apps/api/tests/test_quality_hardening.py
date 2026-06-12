from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import byte_api.product as product
import byte_api.services as services
import pytest
from byte_api.optimization_overview import measured_impact
from byte_api.request_metrics import build_layer_deltas, build_optimization_layers
from byte_api.schemas import ByteMessage, ChatRequest

ROOT = Path(__file__).resolve().parents[3]


def _request(text: str) -> ChatRequest:
    return ChatRequest(model="byte-model", messages=[ByteMessage(role="user", content=text)])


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


# ==========================================================================
# C0a quality-verdict honesty: required-terms quoting + evaluate_answer_quality.
# ==========================================================================
def test_required_terms_possessive_apostrophes_are_not_quotes() -> None:
    # Old code split the prompt on every "'", so a possessive/contraction pair fabricated a
    # required term like "s results, isn" that no correct answer contains -> false failed_guard
    # (the likely direct-lane failure in the incident pair).
    request = _request("Summarize the company's results, isn't that the priority?")
    assert services._required_terms_preserved(request, "The results were strong across regions.", "analysis") is True


def test_required_terms_real_single_quotes_still_enforced() -> None:
    # The fix narrows quote detection, it does not disable it: a genuinely 'quoted term'
    # (non-letter boundaries on both sides) is still required verbatim.
    request = _request("Include the term 'sprocket' in your answer.")
    assert services._required_terms_preserved(request, "No such word appears here.", "explanation") is False
    assert services._required_terms_preserved(request, "Every sprocket is accounted for.", "explanation") is True


def test_required_terms_mixed_possessive_and_quote() -> None:
    # A possessive in the same prompt must not poison the real quoted term's extraction.
    request = _request("Explain the team's policy and mention 'gadget' explicitly.")
    assert services._required_terms_preserved(request, "The policy covers every gadget.", "explanation") is True
    assert services._required_terms_preserved(request, "The policy is strict.", "explanation") is False


def test_evaluate_answer_quality_counts_every_pass_state(monkeypatch: pytest.MonkeyPatch) -> None:
    # Old code: passed = (state == "quality_held"), so the STRONGER verdicts quality_improved /
    # passed_verification (repair-ladder and verified outcomes) read as FAILURES and skewed
    # compare accuracy_lift against the lane that earned them.
    def _gate_returning(state: str):
        def _gate(**_kwargs: Any) -> dict[str, Any]:
            return {"state": state, "score": 0.9, "reasons": ["seeded"]}

        return _gate

    request = _request("What is 2+2? Show the equation.")
    for state in ("quality_held", "quality_improved", "passed_verification"):
        monkeypatch.setattr(services, "byte_quality_gate_v2", _gate_returning(state))
        verdict = services.evaluate_answer_quality(request=request, content="The answer is 2+2=4.")
        assert verdict["state"] == state
        assert verdict["passed"] is True, state
    monkeypatch.setattr(services, "byte_quality_gate_v2", _gate_returning("failed_verification"))
    failed = services.evaluate_answer_quality(request=request, content="The answer is 2+2=4.")
    assert failed["passed"] is False


def test_evaluate_answer_quality_returns_claims_and_measured(monkeypatch: pytest.MonkeyPatch) -> None:
    # The verdict must say HOW MUCH was measured: compare-lane accuracy needs claims/measured to
    # tell a verified pass from unverifiable prose instead of letting the latter outscore the former.
    request = _request("What is 2+2? Show the equation.")
    verified = services.evaluate_answer_quality(request=request, content="The answer is 2+2=4.")
    assert verified["passed"] is True
    assert verified["claims"] >= 1
    assert verified["measured"] is True

    empty = services.evaluate_answer_quality(request=request, content="")
    assert empty == {
        "state": "failed_guard", "score": 0.0, "passed": False, "verified": False,
        "verifier_failed": False, "failures": [], "claims": 0, "measured": False,
    }

    def _boom(**_kwargs: Any) -> list[Any]:
        raise RuntimeError("seeded verifier crash")

    monkeypatch.setattr(services, "_work_claims_for_response", _boom)
    crashed = services.evaluate_answer_quality(request=request, content="The answer is 2+2=4.")
    assert crashed["state"] == "review"
    assert crashed["passed"] is False
    assert crashed["claims"] == 0 and crashed["measured"] is False


def test_product_evaluate_answer_quality_carries_claims_and_measured(monkeypatch: pytest.MonkeyPatch) -> None:
    request = _request("What is 2+2? Show the equation.")
    # Shared-delegation path (services.evaluate_answer_quality available).
    shared = product._evaluate_answer_quality(request=request, content="The answer is 2+2=4.")
    assert shared["passed"] is True and shared["claims"] >= 1 and shared["measured"] is True

    # An old-shaped shared result (no claims/measured) is back-filled, never KeyErrors.
    def _legacy_shape(**_kwargs: Any) -> dict[str, Any]:
        return {"state": "quality_held", "score": 0.9, "passed": True, "verified": True, "verifier_failed": False, "failures": []}

    monkeypatch.setattr(services, "evaluate_answer_quality", _legacy_shape)
    legacy = product._evaluate_answer_quality(request=request, content="The answer is 2+2=4.")
    assert legacy["claims"] == 0 and legacy["measured"] is True  # measured falls back to verified

    # Fallback path (no shared callable): the in-place composition returns the same keys.
    # (Its thinner extract_claims keys on decimal figures, so the fixture carries one.)
    monkeypatch.setattr(services, "evaluate_answer_quality", None)
    fallback = product._evaluate_answer_quality(request=request, content="Throughput improved to 12.75 overall.")
    assert fallback["passed"] is True
    assert fallback["claims"] >= 1 and fallback["measured"] is True
    fallback_empty = product._evaluate_answer_quality(request=request, content="")
    assert fallback_empty["claims"] == 0 and fallback_empty["measured"] is False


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


def test_distill_ranks_against_the_question_and_carries_an_honest_header() -> None:
    # P2-3 (D10): units are ranked against the USER'S QUESTION (the old code ranked
    # against the content's own first eight units — header-shaped noise won), and the
    # distilled block says it was distilled.
    noise = "\n".join(
        f"Background note {index}: unrelated onboarding warehouse copy repeated for filler context lines." for index in range(60)
    )
    answer_line = "The escalation owner is byte_queue_ops and the agreed SLA window is 4 hours."
    content = f"{noise}\n{answer_line}\n" + "\n".join(
        f"Trailing remark {index}: more low-signal filler copy about nothing in particular today." for index in range(20)
    )
    distilled, metrics = services._distill_user_content(
        content,
        intent_class="analysis",
        question="Who is the escalation owner and what is the SLA window?",
    )
    assert metrics["status"] == "optimized", metrics
    assert "byte_queue_ops" in distilled
    assert distilled.startswith("[Byte distilled context:")
    assert metrics["tokens_saved"] > 0


def test_compaction_constraint_sentences_survive() -> None:
    # P2-3 (D12): short user directives ("Answer in French.") carried none of the
    # memory hints and failed the 24-char floor — they must always survive compaction.
    dropped_region = [
        {"role": "user", "content": "Answer in French. Here is a very long background story about the project setup."},
        {"role": "assistant", "content": "Compris."},
        {"role": "user", "content": "Reply as JSON with keys name and total."},
    ]
    kept = services._constraint_keep_sentences(dropped_region)
    assert "Answer in French." in kept
    assert any("JSON" in item for item in kept)


def test_intent_classifier_detects_language_plus_verb() -> None:
    # P2-5 (D7): "Write a Java method that prints two lines" carried no exact bigram
    # and classified "unknown" (the incident class) — token-level language+verb
    # detection fixes it. ("app"/"program"-style words ride their own buckets.)
    assert services._intent_class(_request("Write a Java method that prints two lines")) == "code_example"
    assert services._intent_class(_request("Make a python script that prints the date")) == "code_example"
    assert services._intent_class(_request("fix the rust module so it compiles")) == "code_edit"
    # No language token -> unchanged behavior.
    assert services._intent_class(_request("Write a thank-you note for the team")) not in {"code_example", "code_edit"}


def test_intent_classifier_long_input_defaults_to_analysis() -> None:
    long_paste = "Quarterly ledger figures and reconciliation notes follow. " * 220
    assert services._intent_class(_request(long_paste)) == "analysis"


def test_adaptive_temperature_and_window_budget_have_layer_rows() -> None:
    # P2-6 (D20): the two payload mutators that previously had NO layer row.
    layers = build_optimization_layers(
        {
            "optimizations": {
                "adaptive_temperature_metrics": {"status": "band_raised_to_floor", "applied": 0.7},
                "window_budget_metrics": {"status": "trimmed", "trimmed_messages": 3},
            }
        }
    )
    assert layers["adaptive_temperature"] == "band_raised_to_floor"
    assert layers["window_budget"] == "trimmed"
    quiet = build_optimization_layers(
        {
            "optimizations": {
                "adaptive_temperature_metrics": {"status": "band_caller"},
                "window_budget_metrics": {"status": "within_budget"},
            }
        }
    )
    from byte_api.request_metrics import _INERT_LAYER_STATUSES

    assert quiet["adaptive_temperature"] in _INERT_LAYER_STATUSES
    assert quiet["window_budget"] in _INERT_LAYER_STATUSES
