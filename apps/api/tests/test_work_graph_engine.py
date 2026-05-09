from __future__ import annotations

from byte_work_graph.engine import (
    ByteClaim,
    ByteWorkGraph,
    build_claim,
    build_work_graph,
    compute_fingerprint,
    extract_claims,
    find_invalidated_claims,
    find_reusable_claims,
    ByteWorkFingerprint,
)


def _make_claim(claim_type: str, content: str = "test") -> ByteClaim:
    return build_claim(
        content=content,
        claim_type=claim_type,
        source_hashes=["h1"],
        output_contract=None,
        created_at="2025-01-01T00:00:00Z",
    )


def test_build_claim_has_consistent_id() -> None:
    claim = _make_claim("constraint", "hello world")
    same_claim = _make_claim("constraint", "hello world")
    assert claim.claim_id == same_claim.claim_id


def test_build_claim_different_type_different_id() -> None:
    a = _make_claim("constraint", "hello")
    b = _make_claim("fact", "hello")
    assert a.claim_id != b.claim_id


def test_extract_claims_finds_constraints() -> None:
    messages = ['The user said "maximize performance" in the request.']
    claims = extract_claims(messages, intent_class="analysis")
    constraint_claims = [c for c in claims if c.claim_type == "constraint"]
    assert len(constraint_claims) >= 1


def test_extract_claims_finds_facts() -> None:
    messages = ["The price is 42.99 and the date is 2024-01-15."]
    claims = extract_claims(messages, intent_class="analysis")
    fact_claims = [c for c in claims if c.claim_type == "fact"]
    assert len(fact_claims) >= 1


def test_extract_claims_finds_signatures() -> None:
    messages = ["Here is code:\n```python\ndef calculate(x):\n    return x * 2\n```"]
    claims = extract_claims(messages, intent_class="code_edit")
    sig_claims = [c for c in claims if c.claim_type == "signature"]
    assert len(sig_claims) >= 1


def test_extract_claims_finds_decisions() -> None:
    messages = ["Implement the authentication module for the system. Please write the code."]
    claims = extract_claims(messages, intent_class="full_generation")
    decision_claims = [c for c in claims if c.claim_type == "decision"]
    assert len(decision_claims) >= 1


def test_build_work_graph_produces_fingerprint() -> None:
    claims = [_make_claim("constraint", "alpha"), _make_claim("fact", "42")]
    graph = build_work_graph(claims, org_id=1, alias="test-alias")
    assert graph.fingerprint
    assert graph.graph_id
    assert len(graph.claims) == 2


def test_compute_fingerprint_deterministic() -> None:
    claims = [_make_claim("constraint", "alpha"), _make_claim("fact", "42")]
    graph = build_work_graph(claims, org_id=1, alias="test")
    fp1 = compute_fingerprint(graph)
    fp2 = compute_fingerprint(graph)
    assert fp1 == fp2


def test_find_reusable_claims_identical() -> None:
    claims = [_make_claim("constraint", "alpha")]
    graph = build_work_graph(claims, org_id=1, alias="test")
    reusable = find_reusable_claims(graph, graph)
    assert len(reusable) == 1


def test_find_invalidated_claims_changed_constraints() -> None:
    claim_a = _make_claim("constraint", "alpha")
    claim_b = _make_claim("constraint", "beta")
    fp = ByteWorkFingerprint(
        intent_hash="",
        constraint_hashes=[claim_b.content_digest],
        output_contract_hash="",
        model_ref="",
        alias="",
    )
    invalidated = find_invalidated_claims(fp, [claim_a])
    assert claim_a.claim_id in invalidated


def test_find_reusable_claims_partial() -> None:
    claim_a = _make_claim("constraint", "alpha")
    claim_b = _make_claim("constraint", "beta")
    graph_a = build_work_graph([claim_a, claim_b], org_id=1, alias="test")

    claim_c = _make_claim("constraint", "alpha")
    claim_d = _make_claim("constraint", "gamma")
    graph_b = build_work_graph([claim_c, claim_d], org_id=1, alias="test")

    reusable = find_reusable_claims(graph_b, graph_a)
    assert len(reusable) >= 1