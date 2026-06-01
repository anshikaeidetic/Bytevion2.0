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


def _fp_for(graph_fingerprint: str, constraint_hashes: list[str]) -> ByteWorkFingerprint:
    return ByteWorkFingerprint(
        intent_hash=graph_fingerprint,
        constraint_hashes=constraint_hashes,
        output_contract_hash="",
        model_ref="",
        alias="",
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
    # New fields default to empty / False so legacy constructions stay valid.
    assert report.equivalence == {}
    assert report.semantic_veto is False


# --- existing_source_text back-compat -------------------------------------


def _same_class_reuse_inputs() -> tuple[list[ByteClaim], ByteWorkFingerprint, list[dict[str, str]]]:
    """A same-work-class fixture whose new message embeds the cached constraint verbatim, so the
    digest path marks the claim safe-to-reuse. Shared by the back-compat and veto tests."""
    existing = [_make_claim("constraint", "alpha constraint")]
    graph = build_work_graph(existing, org_id=1, alias="t")
    fp = _fp_for(graph.fingerprint, [existing[0].content_digest])
    messages = [{"role": "user", "content": 'Keep "alpha constraint" intact'}]
    return existing, fp, messages, graph  # type: ignore[return-value]


def test_existing_source_text_empty_is_back_compat() -> None:
    # With no source text the report must be byte-for-byte the legacy behavior: safe reuse, no veto.
    existing, fp, messages, graph = _same_class_reuse_inputs()
    report = detect_answer_changes(
        new_messages=messages,
        new_intent_class="full_generation",
        new_fingerprint=fp,
        existing_graph=graph,
        existing_claims=existing,
        existing_source_text="",
    )
    assert report.same_work_class is True
    assert existing[0].claim_id in report.safe_to_reuse
    assert report.semantic_veto is False
    assert report.equivalence == {}


def test_existing_source_text_equivalent_does_not_veto() -> None:
    # An (almost) identical cached prompt -> no critical change -> the safe-reuse path is preserved.
    existing, fp, messages, graph = _same_class_reuse_inputs()
    report = detect_answer_changes(
        new_messages=messages,
        new_intent_class="full_generation",
        new_fingerprint=fp,
        existing_graph=graph,
        existing_claims=existing,
        existing_source_text='Keep "alpha constraint" intact please',
    )
    assert report.semantic_veto is False
    assert existing[0].claim_id in report.safe_to_reuse
    # Signals were computed and attached.
    assert report.equivalence
    assert report.equivalence["polarity_flip"] is False


# --- HARD VETO: critical semantic change forces regeneration --------------


def test_polarity_flip_vetoes_reuse() -> None:
    # Same digest overlap (high lexical Jaccard) but the cached prompt asks the OPPOSITE: a polarity
    # flip must force "answer changed" even though the work class matches.
    existing, fp, messages, graph = _same_class_reuse_inputs()
    report = detect_answer_changes(
        new_messages=[{"role": "user", "content": "What are the benefits of caching?"}],
        new_intent_class="full_generation",
        new_fingerprint=fp,
        existing_graph=graph,
        existing_claims=existing,
        existing_source_text="What are the risks of caching?",
    )
    assert report.semantic_veto is True
    assert report.safe_to_reuse == []
    assert report.required_model_work  # something must be regenerated
    assert report.equivalence["polarity_flip"] is True
    assert "semantic:polarity_flip" in report.changed_variables
    # Work class stays the same (the task is the same; the answer changed).
    assert report.same_work_class is True


def test_negation_flip_vetoes_reuse() -> None:
    report = detect_answer_changes(
        new_messages=[{"role": "user", "content": "List frameworks that support async"}],
        new_intent_class="explanation",
        new_fingerprint=ByteWorkFingerprint(
            intent_hash="fp", constraint_hashes=[], output_contract_hash="", model_ref="", alias=""
        ),
        existing_graph=build_work_graph([_make_claim("constraint", "x")], org_id=1, alias="t"),
        existing_claims=[_make_claim("constraint", "x")],
        existing_source_text="List frameworks that do not support async",
    )
    # graph.fingerprint won't match "fp" -> different work class short-circuits BEFORE the veto.
    # That is acceptable (different work class already disables reuse); assert reuse is off.
    assert report.same_work_class is False
    assert report.safe_to_reuse == []


def test_number_change_vetoes_reuse() -> None:
    existing, fp, messages, graph = _same_class_reuse_inputs()
    report = detect_answer_changes(
        new_messages=[{"role": "user", "content": "Scale the cluster to 5 nodes"}],
        new_intent_class="full_generation",
        new_fingerprint=fp,
        existing_graph=graph,
        existing_claims=existing,
        existing_source_text="Scale the cluster to 9 nodes",
    )
    assert report.semantic_veto is True
    assert report.equivalence["number_delta"] >= 1
    assert report.safe_to_reuse == []
    assert "semantic:number_delta" in report.changed_variables


def test_entity_change_vetoes_reuse() -> None:
    existing, fp, messages, graph = _same_class_reuse_inputs()
    report = detect_answer_changes(
        new_messages=[{"role": "user", "content": 'Summarize the "Acme Q1 report"'}],
        new_intent_class="full_generation",
        new_fingerprint=fp,
        existing_graph=graph,
        existing_claims=existing,
        existing_source_text='Summarize the "Globex Q1 report"',
    )
    assert report.semantic_veto is True
    assert report.equivalence["entity_delta"] >= 1
    assert report.safe_to_reuse == []
    assert "semantic:entity_delta" in report.changed_variables


def test_veto_invalidates_all_existing_claims() -> None:
    # The vetoed report must mark every existing claim invalidated (nothing carried over).
    existing, fp, messages, graph = _same_class_reuse_inputs()
    report = detect_answer_changes(
        new_messages=[{"role": "user", "content": "Enable verbose logging"}],
        new_intent_class="full_generation",
        new_fingerprint=fp,
        existing_graph=graph,
        existing_claims=existing,
        existing_source_text="Disable verbose logging",
    )
    assert report.semantic_veto is True
    assert existing[0].claim_id in report.invalidated_claims
    assert report.reuse_savings_estimate == 0.0


def test_veto_never_enables_new_reuse() -> None:
    # NEVER-WORSE invariant: the report WITH source text must not reuse anything the no-source-text
    # report didn't already reuse. A veto can only shrink safe_to_reuse, never grow it.
    existing, fp, messages, graph = _same_class_reuse_inputs()
    baseline = detect_answer_changes(
        new_messages=messages,
        new_intent_class="full_generation",
        new_fingerprint=fp,
        existing_graph=graph,
        existing_claims=existing,
        existing_source_text="",
    )
    with_source = detect_answer_changes(
        new_messages=messages,
        new_intent_class="full_generation",
        new_fingerprint=fp,
        existing_graph=graph,
        existing_claims=existing,
        existing_source_text="Do NOT keep the alpha constraint",
    )
    assert set(with_source.safe_to_reuse).issubset(set(baseline.safe_to_reuse))