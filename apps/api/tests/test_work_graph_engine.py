from __future__ import annotations

from byte_work_graph.engine import (
    ByteClaim,
    ByteWorkFingerprint,
    build_claim,
    build_work_graph,
    claim_salience,
    compute_fingerprint,
    extract_claims,
    find_invalidated_claims,
    find_reusable_claims,
    rank_claims_by_salience,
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


def test_extract_claims_keeps_currency_decorations_on_facts() -> None:
    # The bare \d+\.\d+ extractor stripped "$4.2M" down to "4.2"; the verifier then
    # parsed the claim as a unitless 4.2 and failed the answer's own 4.2e6 currency
    # figure (value_absent on a CORRECT answer — the incident-replay E2E's direct lane).
    messages = ["Kae Capital invests $4.2M at a pre-money valuation, closing in 1.5 weeks."]
    claims = extract_claims(messages, intent_class="analysis")
    facts = {c.content for c in claims if c.claim_type == "fact"}
    assert "$4.2M" in facts, facts
    assert "1.5" in facts, facts
    assert "4.2" not in facts, facts
    # Multiplier suffixes never swallow real words ("4.2Min" is not a money figure).
    follow = extract_claims(["Latency was 4.2Mins overall, budget €3.5bn."], intent_class="analysis")
    follow_facts = {c.content for c in follow if c.claim_type == "fact"}
    assert "€3.5bn" in follow_facts, follow_facts
    assert all(not f.endswith("M") or f == "$4.2M" for f in follow_facts), follow_facts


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


# =====================================================================================
# claim_salience / rank_claims_by_salience
# =====================================================================================


def test_claim_salience_is_positive() -> None:
    assert claim_salience(_make_claim("fact", "42")) > 0.0


def test_claim_salience_decision_outranks_fact() -> None:
    # A decision (the imperative the answer must satisfy) is more load-bearing than a bare fact of the
    # same length, so its type prior dominates.
    decision = _make_claim("decision", "implement the payment pipeline")
    fact = _make_claim("fact", "implement the payment pipeline")
    assert claim_salience(decision) > claim_salience(fact)


def test_claim_salience_output_and_signature_outrank_evidence() -> None:
    text = "the deliverable body"
    assert claim_salience(_make_claim("output_section", text)) > claim_salience(
        _make_claim("evidence", text)
    )
    assert claim_salience(_make_claim("signature", text)) > claim_salience(
        _make_claim("evidence", text)
    )


def test_claim_salience_determinant_coverage_raises_score() -> None:
    # Two identical claims; the one that depends on (is downstream of) more determinants is more
    # load-bearing. Adding determinants can only ever raise salience (never-worse on ordering).
    base = _make_claim("constraint", "shared body text")
    with_dets = _make_claim("constraint", "shared body text")
    with_dets.determinants = ["d1", "d2", "d3"]
    assert claim_salience(with_dets) > claim_salience(base)


def test_claim_salience_length_raises_score_bounded() -> None:
    short = _make_claim("fact", "x")
    long = _make_claim("fact", "y" * 400)
    s_short = claim_salience(short)
    s_long = claim_salience(long)
    assert s_long > s_short
    # Length is log-scaled + capped, so even a huge claim can't blow past a small multiple of the
    # short one (it must not crowd everything else out of the cap).
    assert s_long < s_short * 5.0


def test_claim_salience_difficulty_scales_in_band() -> None:
    claim = _make_claim("constraint", "some constraint")
    base = claim_salience(claim, difficulty=None)
    easy = claim_salience(claim, difficulty=0.0)
    hard = claim_salience(claim, difficulty=1.0)
    # difficulty=None and difficulty=0.0 are both neutral (factor 1.0); difficulty=1.0 doubles.
    assert easy == base
    assert abs(hard - 2.0 * base) < 1e-9


def test_claim_salience_difficulty_out_of_range_is_clamped() -> None:
    claim = _make_claim("fact", "n")
    # Out-of-range / garbage difficulty must not raise and must clamp into [0, 1] -> factor [1, 2].
    assert claim_salience(claim, difficulty=5.0) == claim_salience(claim, difficulty=1.0)
    assert claim_salience(claim, difficulty=-3.0) == claim_salience(claim, difficulty=0.0)
    assert claim_salience(claim, difficulty="bad") == claim_salience(claim, difficulty=0.0)  # type: ignore[arg-type]


def test_claim_salience_unknown_type_is_neutral_midpoint() -> None:
    # An unknown claim type must not crash and must not collapse to the bottom (so a future type is
    # never silently truncated away). It lands between evidence and constraint.
    unknown = _make_claim("brand_new_type", "body text body text")
    evidence = _make_claim("evidence", "body text body text")
    constraint = _make_claim("constraint", "body text body text")
    assert claim_salience(evidence) <= claim_salience(unknown) <= claim_salience(constraint)


def test_rank_is_stable_for_equal_salience() -> None:
    # NEVER-WORSE: when every claim has identical salience, ranking preserves discovery order, so the
    # pre-cap reorder is byte-identical to today's positional slice.
    claims = [_make_claim("fact", "42") for _ in range(10)]
    for i, c in enumerate(claims):
        c.claim_id = f"id-{i:02d}"  # make order observable while salience stays equal
    ranked = rank_claims_by_salience(claims)
    assert [c.claim_id for c in ranked] == [c.claim_id for c in claims]


def test_rank_does_not_mutate_input() -> None:
    claims = [_make_claim("fact", "a"), _make_claim("decision", "implement the thing")]
    original = list(claims)
    rank_claims_by_salience(claims)
    assert claims == original  # input list order untouched (pure)


def test_salience_load_bearing_late_claim_survives_cap() -> None:
    # THE headline never-worse win for truncation. Build 96 claims where the FIRST 95 are tiny
    # low-salience facts and the LAST is a long, determinant-rich decision (the load-bearing claim).
    # Positional truncation at [:64] would silently drop it; salience ranking keeps it.
    facts = [_make_claim("fact", "x") for _ in range(95)]
    for i, c in enumerate(facts):
        c.claim_id = f"fact-{i:02d}"
    late = _make_claim("decision", "implement the critical authorization gate for every request")
    late.determinants = ["a", "b", "c"]
    late.claim_id = "load-bearing-late"
    claims = [*facts, late]

    positional_64 = claims[:64]
    assert late not in positional_64  # proves the drop the old code would have made

    ranked = rank_claims_by_salience(claims)
    assert ranked[0].claim_id == "load-bearing-late"
    assert late in ranked[:64]  # the cap now keeps the most load-bearing claim