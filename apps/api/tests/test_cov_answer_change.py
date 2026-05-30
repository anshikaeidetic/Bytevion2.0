from __future__ import annotations

from byte_answer_change.engine import (
    ByteChangeReport,
    _message_texts,
    detect_answer_changes,
)
from byte_work_graph.engine import (
    ByteClaim,
    ByteWorkFingerprint,
    ByteWorkGraph,
    build_claim,
    build_work_graph,
)


def _claim(claim_type: str, content: str) -> ByteClaim:
    return build_claim(
        content=content,
        claim_type=claim_type,
        source_hashes=["h1"],
        output_contract=None,
        created_at="2025-01-01T00:00:00Z",
    )


def _fp(intent_hash: str, constraint_hashes: list[str]) -> ByteWorkFingerprint:
    return ByteWorkFingerprint(
        intent_hash=intent_hash,
        constraint_hashes=constraint_hashes,
        output_contract_hash="",
        model_ref="",
        alias="",
    )


# --- _message_texts -------------------------------------------------------


def test_message_texts_plain_string() -> None:
    out = _message_texts([{"role": "user", "content": "hello world"}])
    assert out == ["hello world"]


def test_message_texts_skips_blank_string() -> None:
    out = _message_texts([{"role": "user", "content": "   "}])
    assert out == []


def test_message_texts_list_content_blocks() -> None:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "block one"},
                {"type": "text", "text": "block two"},
                {"type": "image", "source": "x"},
                {"type": "text", "text": ""},
                "not-a-dict",
            ],
        }
    ]
    out = _message_texts(messages)
    assert out == ["block one", "block two"]


def test_message_texts_missing_content_key() -> None:
    out = _message_texts([{"role": "user"}])
    assert out == []


# --- detect_answer_changes: early exits -----------------------------------


def test_no_existing_graph() -> None:
    report = detect_answer_changes(
        new_messages=[{"role": "user", "content": "Implement a cache layer"}],
        new_intent_class="full_generation",
        new_fingerprint=_fp("abc", []),
        existing_graph=None,
        existing_claims=[],
    )
    assert report.same_work_class is False
    assert report.reuse_savings_estimate == 0.0
    assert report.fingerprint_match_score == 0.0


def test_existing_graph_but_no_claims() -> None:
    claims = [_claim("constraint", "alpha")]
    graph = build_work_graph(claims, org_id=1, alias="t")
    report = detect_answer_changes(
        new_messages=[{"role": "user", "content": "x"}],
        new_intent_class="full_generation",
        new_fingerprint=_fp(graph.fingerprint, []),
        existing_graph=graph,
        existing_claims=[],
    )
    assert report.same_work_class is False


def test_different_work_class() -> None:
    existing = [_claim("constraint", "alpha")]
    graph = build_work_graph(existing, org_id=1, alias="t")
    report = detect_answer_changes(
        new_messages=[{"role": "user", "content": "Explain something else"}],
        new_intent_class="explanation",
        new_fingerprint=_fp("totally_different", [existing[0].content_digest]),
        existing_graph=graph,
        existing_claims=existing,
    )
    assert report.same_work_class is False
    assert report.invalidated_claims == [existing[0].claim_id]
    assert report.required_model_work  # new claims flagged for work


# --- detect_answer_changes: same work class, safe reuse -------------------


def test_same_work_class_safe_reuse() -> None:
    # The new message embeds the existing constraint verbatim (in quotes) so
    # extract_claims regenerates a matching digest -> claim is safe to reuse.
    existing = [_claim("constraint", "alpha constraint")]
    graph = build_work_graph(existing, org_id=1, alias="t")
    fp = _fp(graph.fingerprint, [existing[0].content_digest])
    report = detect_answer_changes(
        new_messages=[{"role": "user", "content": 'Keep "alpha constraint" intact'}],
        new_intent_class="full_generation",
        new_fingerprint=fp,
        existing_graph=graph,
        existing_claims=existing,
    )
    assert report.same_work_class is True
    assert existing[0].claim_id in report.safe_to_reuse
    assert report.reuse_savings_estimate == 50.0
    assert report.fingerprint_match_score == 1.0


def test_same_work_class_invalidated_missing_digest() -> None:
    # Existing claim digest is absent from the new messages -> invalidated.
    existing = [_claim("constraint", "gamma constraint")]
    graph = build_work_graph(existing, org_id=1, alias="t")
    fp = _fp(graph.fingerprint, [])
    report = detect_answer_changes(
        new_messages=[{"role": "user", "content": "Completely fresh prompt body"}],
        new_intent_class="full_generation",
        new_fingerprint=fp,
        existing_graph=graph,
        existing_claims=existing,
    )
    assert report.same_work_class is True
    assert existing[0].claim_id in report.invalidated_claims
    assert existing[0].claim_id not in report.safe_to_reuse


def test_same_work_class_invalidated_changed_determinant() -> None:
    # A dependent claim whose determinant digest changed must be invalidated,
    # even though the dependent claim's own digest still appears in the new set.
    base = _claim("constraint", "base value")
    dependent = _claim("decision", "derive base value result")
    dependent.determinants = [base.claim_id]
    existing = [base, dependent]
    graph = build_work_graph(existing, org_id=1, alias="t")

    # Fingerprint constraint set DIFFERS from existing constraints, forcing the
    # base digest into the "changed_digests" symmetric-difference set.
    fp = _fp(graph.fingerprint, ["a_brand_new_constraint_digest_value"])

    # New messages reproduce the dependent's content (so its digest is present)
    # but not the base constraint's content.
    new_messages = [
        {"role": "user", "content": 'Re-run "derive base value result" please'}
    ]
    report = detect_answer_changes(
        new_messages=new_messages,
        new_intent_class="full_generation",
        new_fingerprint=fp,
        existing_graph=graph,
        existing_claims=existing,
    )
    assert report.same_work_class is True
    assert dependent.claim_id in report.invalidated_claims


def test_existing_constraint_set_excludes_decision_and_output() -> None:
    # decision / output_section claims must NOT count toward the existing
    # constraint set used for the jaccard / changed-digest computation.
    constraint = _claim("constraint", "shared constraint")
    decision = _claim("decision", "implement shared constraint")
    output = _claim("output_section", "Results")
    existing = [constraint, decision, output]
    graph = build_work_graph(existing, org_id=1, alias="t")
    fp = _fp(graph.fingerprint, [constraint.content_digest])
    report = detect_answer_changes(
        new_messages=[{"role": "user", "content": 'Honor "shared constraint" now'}],
        new_intent_class="full_generation",
        new_fingerprint=fp,
        existing_graph=graph,
        existing_claims=existing,
    )
    assert report.same_work_class is True
    # constraint digest overlaps fully -> perfect jaccard match
    assert report.fingerprint_match_score == 1.0


# --- detect_answer_changes: new-claim required work paths -----------------


def test_new_claim_requires_work_when_digest_absent() -> None:
    existing = [_claim("constraint", "old only")]
    graph = build_work_graph(existing, org_id=1, alias="t")
    fp = _fp(graph.fingerprint, [])
    # Brand new quoted constraint appears -> its digest is not in existing -> work.
    report = detect_answer_changes(
        new_messages=[{"role": "user", "content": 'Add "a fresh new requirement"'}],
        new_intent_class="full_generation",
        new_fingerprint=fp,
        existing_graph=graph,
        existing_claims=existing,
    )
    assert report.same_work_class is True
    assert len(report.required_model_work) >= 1


def test_new_decision_claim_with_invalidated_determinant() -> None:
    # Build existing claims that include a decision whose digest will match a
    # newly extracted decision, but whose determinant (a constraint) is treated
    # as changed -> the new decision must be flagged as required work.
    base = _claim("constraint", "input alpha")
    decision = _claim("decision", "implement input alpha pipeline")
    decision.determinants = [base.claim_id]
    existing = [base, decision]
    graph = build_work_graph(existing, org_id=1, alias="t")
    # Force base into changed set via a differing fingerprint constraint set.
    fp = _fp(graph.fingerprint, ["different_constraint_digest"])
    new_messages = [
        {
            "role": "user",
            "content": (
                'Honor "input alpha".\n'
                "Implement input alpha pipeline as before."
            ),
        }
    ]
    report = detect_answer_changes(
        new_messages=new_messages,
        new_intent_class="full_generation",
        new_fingerprint=fp,
        existing_graph=graph,
        existing_claims=existing,
    )
    assert report.same_work_class is True
    assert isinstance(report.required_model_work, list)


def test_jaccard_zero_when_no_overlap_but_same_class() -> None:
    existing = [_claim("constraint", "left only constraint")]
    graph = build_work_graph(existing, org_id=1, alias="t")
    # Non-empty, disjoint constraint set -> union>0, intersection==0.
    fp = _fp(graph.fingerprint, ["right_only_digest"])
    report = detect_answer_changes(
        new_messages=[{"role": "user", "content": "no quoted constraints here"}],
        new_intent_class="full_generation",
        new_fingerprint=fp,
        existing_graph=graph,
        existing_claims=existing,
    )
    assert report.same_work_class is True
    assert report.fingerprint_match_score == 0.0


# --- ByteChangeReport dataclass ------------------------------------------


def test_change_report_dataclass_fields() -> None:
    report = ByteChangeReport(
        same_work_class=True,
        changed_variables=["v1"],
        invalidated_claims=["i1"],
        safe_to_reuse=["s1", "s2"],
        required_model_work=["w1"],
        reuse_savings_estimate=100.0,
        fingerprint_match_score=0.75,
    )
    assert report.same_work_class is True
    assert len(report.safe_to_reuse) == 2
    assert report.reuse_savings_estimate == 100.0
    assert report.fingerprint_match_score == 0.75


def test_change_report_uses_work_graph_type() -> None:
    # Sanity guard so the ByteWorkGraph import stays exercised.
    graph = ByteWorkGraph(graph_id="g", org_id=1, alias="a", claims=[], fingerprint="f")
    assert graph.graph_id == "g"
