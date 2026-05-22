from __future__ import annotations

from byte_answer_change.engine import ByteChangeReport, detect_answer_changes
from byte_work_graph.engine import (
    ByteClaim,
    ByteWorkFingerprint,
    build_claim,
    build_work_graph,
)


def _make_claim(claim_type: str, content: str = "test") -> ByteClaim:
    return build_claim(
        content=content,
        claim_type=claim_type,
        source_hashes=["h1"],
        output_contract=None,
        created_at="2025-01-01T00:00:00Z",
    )


def test_detect_answer_changes_no_existing() -> None:
    new_messages = [{"role": "user", "content": "Implement a cache"}]
    fp = ByteWorkFingerprint(
        intent_hash="abc123",
        constraint_hashes=[],
        output_contract_hash="",
        model_ref="",
        alias="",
    )
    report = detect_answer_changes(
        new_messages=new_messages,
        new_intent_class="full_generation",
        new_fingerprint=fp,
        existing_graph=None,
        existing_claims=[],
    )
    assert report.same_work_class is False
    assert report.fingerprint_match_score == 0.0


def test_detect_answer_changes_different_intent() -> None:
    claims = [_make_claim("constraint", "alpha")]
    graph = build_work_graph(claims, org_id=1, alias="test")
    fp = ByteWorkFingerprint(
        intent_hash="different_hash",
        constraint_hashes=[claims[0].content_digest],
        output_contract_hash="",
        model_ref="",
        alias="",
    )
    report = detect_answer_changes(
        new_messages=[{"role": "user", "content": "Explain the system"}],
        new_intent_class="explanation",
        new_fingerprint=fp,
        existing_graph=graph,
        existing_claims=claims,
    )
    assert report.same_work_class is False


def test_detect_answer_changes_same_work_class() -> None:
    claims = [_make_claim("constraint", "alpha")]
    graph = build_work_graph(claims, org_id=1, alias="test")
    fp = ByteWorkFingerprint(
        intent_hash=graph.fingerprint,
        constraint_hashes=[claims[0].content_digest],
        output_contract_hash="",
        model_ref="",
        alias="",
    )
    report = detect_answer_changes(
        new_messages=[{"role": "user", "content": "Implement the alpha feature"}],
        new_intent_class="full_generation",
        new_fingerprint=fp,
        existing_graph=graph,
        existing_claims=claims,
    )
    assert report.same_work_class is True
    assert report.fingerprint_match_score > 0.0


def test_change_report_fields() -> None:
    report = ByteChangeReport(
        same_work_class=True,
        changed_variables=[],
        invalidated_claims=[],
        safe_to_reuse=["c1"],
        required_model_work=["c2"],
        reuse_savings_estimate=50.0,
        fingerprint_match_score=0.8,
    )
    assert report.reuse_savings_estimate == 50.0
    assert len(report.safe_to_reuse) == 1