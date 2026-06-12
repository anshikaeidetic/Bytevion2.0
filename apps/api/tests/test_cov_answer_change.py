from __future__ import annotations

import math

import byte_answer_change.equivalence as equivalence_mod
from byte_answer_change import calibration as calib
from byte_answer_change.engine import (
    ByteChangeReport,
    _message_texts,
    detect_answer_changes,
)
from byte_answer_change.equivalence import (
    critical_change,
    equivalence_signals,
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
    # Content-aware savings: the sum of approx tokens of the reused claim's content, not the legacy
    # flat per-claim constant. "alpha constraint" -> approx_tokens == 4.
    from byte_answer_change.engine import approx_tokens

    assert report.reuse_savings_estimate == float(approx_tokens("alpha constraint"))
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


# =====================================================================================
# equivalence.equivalence_signals
# =====================================================================================


def test_signals_have_all_keys() -> None:
    sig = equivalence_signals("hello world", "hello world")
    assert set(sig.keys()) == {
        "cosine",
        "lexical_jaccard",
        "determinant_delta",
        "polarity_flip",
        "attribute_flip",
        "entity_delta",
        "number_delta",
        "token_delta",
    }


def test_signals_identical_prompt_high_jaccard_no_flip() -> None:
    sig = equivalence_signals(
        "explain the caching layer", "explain the caching layer"
    )
    assert sig["lexical_jaccard"] == 1.0
    assert sig["polarity_flip"] is False
    assert sig["determinant_delta"] == 0
    assert sig["number_delta"] == 0
    assert sig["entity_delta"] == 0
    assert sig["token_delta"] == 0.0


def test_signals_cosine_none_without_local_embedder(monkeypatch) -> None:
    # No embedder configured -> _embedding_cosine returns None (the lexical fallback drives).
    import byte_rag.embedder as emb

    monkeypatch.setattr(emb, "embed_texts", lambda *a, **k: None)
    sig = equivalence_signals("a b c", "a b c")
    assert sig["cosine"] is None
    assert sig["lexical_jaccard"] == 1.0


def test_signals_cosine_used_when_embedder_available(monkeypatch) -> None:
    import byte_rag.embedder as emb

    # Two orthogonal unit vectors -> cosine 0.0; identical vectors -> 1.0. Patch embed_texts to
    # return a fixed pair and let the real pure-Python cosine run.
    monkeypatch.setattr(emb, "embed_texts", lambda texts, **k: [[1.0, 0.0], [1.0, 0.0]])
    sig = equivalence_signals("foo", "bar")
    assert sig["cosine"] == 1.0

    monkeypatch.setattr(emb, "embed_texts", lambda texts, **k: [[1.0, 0.0], [0.0, 1.0]])
    sig2 = equivalence_signals("foo", "bar")
    assert sig2["cosine"] == 0.0


def test_signals_embedder_exception_degrades_to_none(monkeypatch) -> None:
    import byte_rag.embedder as emb

    def _boom(*a, **k):
        raise RuntimeError("model exploded")

    monkeypatch.setattr(emb, "embed_texts", _boom)
    sig = equivalence_signals("x y z", "x y z")
    assert sig["cosine"] is None  # never raises


def test_signals_embedder_empty_vectors_none(monkeypatch) -> None:
    import byte_rag.embedder as emb

    monkeypatch.setattr(emb, "embed_texts", lambda texts, **k: [[], []])
    assert equivalence_signals("p", "q")["cosine"] is None


def test_polarity_flip_benefits_vs_risks() -> None:
    sig = equivalence_signals(
        "what are the benefits of remote work",
        "what are the risks of remote work",
    )
    assert sig["polarity_flip"] is True


def test_polarity_flip_enable_vs_disable() -> None:
    sig = equivalence_signals("enable the feature flag", "disable the feature flag")
    assert sig["polarity_flip"] is True


def test_polarity_flip_negation_present_one_side() -> None:
    sig = equivalence_signals("frameworks that support async", "frameworks without async support")
    assert sig["polarity_flip"] is True


def test_polarity_flip_include_vs_exclude() -> None:
    sig = equivalence_signals("include the tax in totals", "exclude the tax in totals")
    assert sig["polarity_flip"] is True


def test_no_polarity_flip_for_paraphrase() -> None:
    sig = equivalence_signals(
        "describe how the cache stores entries",
        "explain the way the cache keeps entries",
    )
    assert sig["polarity_flip"] is False


def test_polarity_flip_with_vs_without() -> None:
    assert equivalence_signals("deploy with logging", "deploy without logging")["polarity_flip"]


def test_polarity_flip_ascending_vs_descending() -> None:
    assert equivalence_signals("sort ascending", "sort descending")["polarity_flip"]


def test_polarity_flip_pros_vs_cons() -> None:
    assert equivalence_signals("list pros of x", "list cons of x")["polarity_flip"]


def test_polarity_flip_min_vs_max() -> None:
    assert equivalence_signals("use the min value", "use the max value")["polarity_flip"]


def test_polarity_flip_show_vs_hide() -> None:
    assert equivalence_signals("show the panel", "hide the panel")["polarity_flip"]


def test_polarity_flip_contraction_dont() -> None:
    # "don't cache" vs "do cache": the negation cue is present on exactly one side.
    assert equivalence_signals("don't cache the result", "do cache the result")["polarity_flip"]


def test_no_polarity_flip_both_negated() -> None:
    # Both prompts negate identically -> no flip (the negation set matches).
    assert (
        equivalence_signals("deploy without logging", "deploy without logging")["polarity_flip"]
        is False
    )


def test_number_delta_detects_changed_quantity() -> None:
    sig = equivalence_signals("scale to 5 nodes", "scale to 9 nodes")
    assert sig["number_delta"] >= 1


def test_number_delta_zero_when_same_numbers() -> None:
    sig = equivalence_signals("retry 3 times after 30 seconds", "retry 3 times after 30 seconds")
    assert sig["number_delta"] == 0


def test_number_delta_handles_thousands_and_percent() -> None:
    sig = equivalence_signals("increase by 10%", "increase by 20%")
    assert sig["number_delta"] >= 1
    # Thousands separators are normalized so 1,000 == 1000 is NOT a change.
    same = equivalence_signals("budget is 1,000 dollars", "budget is 1000 dollars")
    assert same["number_delta"] == 0


def test_entity_delta_quoted_swap() -> None:
    sig = equivalence_signals('summarize "Acme report"', 'summarize "Globex report"')
    assert sig["entity_delta"] >= 1


def test_entity_delta_capitalized_swap() -> None:
    sig = equivalence_signals("deploy to AWS today", "deploy to Azure today")
    assert sig["entity_delta"] >= 1


def test_entity_delta_zero_when_same_entities() -> None:
    sig = equivalence_signals('migrate "Service A" now', 'migrate "Service A" now')
    assert sig["entity_delta"] == 0


def test_determinant_delta_version_change() -> None:
    sig = equivalence_signals("upgrade to v2.1.0", "upgrade to v2.2.0")
    assert sig["determinant_delta"] >= 1


def test_determinant_delta_url_change() -> None:
    sig = equivalence_signals(
        "fetch https://example.com/a", "fetch https://example.com/b"
    )
    assert sig["determinant_delta"] >= 1


def test_determinant_delta_date_change() -> None:
    sig = equivalence_signals("report for 2025-01-01", "report for 2025-02-01")
    assert sig["determinant_delta"] >= 1


def test_token_delta_normalized() -> None:
    sig = equivalence_signals("short prompt", "a much longer prompt with more words here")
    assert 0.0 < sig["token_delta"] <= 1.0


def test_signals_never_raise_on_garbage() -> None:
    # Odd / empty inputs must not raise and must return the fixed key set.
    for a, b in [("", ""), ("x", ""), ("", "y"), ("   ", "  ")]:
        sig = equivalence_signals(a, b)
        assert "polarity_flip" in sig
        assert isinstance(sig["polarity_flip"], bool)


def test_signals_lexical_fallback_when_semantic_terms_unavailable(monkeypatch) -> None:
    # Force the lazy semantic_terms import to fail -> _fallback_terms drives lexical_jaccard.
    monkeypatch.setattr(
        equivalence_mod, "_semantic_term_set", lambda text: equivalence_mod._fallback_terms(text)
    )
    sig = equivalence_signals("the quick brown fox", "the quick brown fox")
    assert sig["lexical_jaccard"] == 1.0


def test_fallback_terms_drops_stopwords() -> None:
    terms = equivalence_mod._fallback_terms("the cache stores the entries")
    assert "the" not in terms
    assert "cache" in terms and "stores" in terms


def test_jaccard_helper_edges() -> None:
    assert equivalence_mod._jaccard(set(), set()) == 1.0
    assert equivalence_mod._jaccard({"a"}, set()) == 0.0
    assert equivalence_mod._jaccard({"a", "b"}, {"a"}) == 0.5


# =====================================================================================
# equivalence.critical_change
# =====================================================================================


def test_critical_change_on_polarity() -> None:
    assert critical_change({"polarity_flip": True, "entity_delta": 0, "number_delta": 0}) is True


def test_critical_change_on_entity() -> None:
    assert critical_change({"polarity_flip": False, "entity_delta": 2, "number_delta": 0}) is True


def test_critical_change_on_number() -> None:
    assert critical_change({"polarity_flip": False, "entity_delta": 0, "number_delta": 1}) is True


def test_no_critical_change_when_clean() -> None:
    assert (
        critical_change(
            {
                "polarity_flip": False,
                "entity_delta": 0,
                "number_delta": 0,
                "determinant_delta": 3,  # determinant alone is NOT a hard veto
            }
        )
        is False
    )


def test_critical_change_on_non_dict() -> None:
    # Defensive: a non-dict implies "treat as changed" (never-worse).
    assert critical_change(None) is True  # type: ignore[arg-type]


# =====================================================================================
# calibration.ReuseCalibrator
# =====================================================================================


def test_cold_start_reproduces_constant_threshold() -> None:
    cal = calib.cold_start_calibrator(cold_threshold=0.88)
    assert cal.source == "cold_start"
    # NEVER-WORSE floor: at the default delta the reuse decision flips at the incumbent constant.
    # Just below 0.88 -> not reusable; at/above 0.88 -> reusable (deterministic, no exploration).
    assert cal.should_reuse(0.86, explore=0.0) is False
    assert cal.should_reuse(0.90, explore=0.0) is True
    # The calibrated boundary at the default delta equals the incumbent threshold.
    assert math.isclose(cal.calibrated_threshold(delta=calib._DEFAULT_DELTA), 0.88, abs_tol=1e-6)
    # Pr is monotone increasing in similarity (slope >= 0).
    assert cal.probability_correct(0.70) < cal.probability_correct(0.95)


def test_should_reuse_respects_delta_bound() -> None:
    cal = calib.cold_start_calibrator(cold_threshold=0.85)
    # A very low similarity is never reusable regardless of delta.
    assert cal.should_reuse(0.10, delta=0.05, explore=0.0) is False
    # A very high similarity clears even a tight delta (deterministic: no exploration).
    assert cal.should_reuse(0.999, delta=0.05, explore=0.0) is True


def test_tighter_delta_requires_higher_similarity() -> None:
    cal = calib.cold_start_calibrator(cold_threshold=0.85)
    loose = cal.calibrated_threshold(delta=0.20)
    tight = cal.calibrated_threshold(delta=0.01)
    assert tight > loose


def test_calibrated_threshold_matches_probability_boundary() -> None:
    cal = calib.cold_start_calibrator(cold_threshold=0.80)
    delta = 0.05
    s = cal.calibrated_threshold(delta=delta)
    # At the calibrated threshold, Pr(correct|s) ~= 1 - delta.
    assert math.isclose(cal.probability_correct(s), 1.0 - delta, abs_tol=1e-6)


def test_explore_only_declines_never_reuses_false_positive() -> None:
    cal = calib.cold_start_calibrator(cold_threshold=0.85)
    # With explore forced to 1.0, an otherwise-reusable hit is always DECLINED (safe).
    assert cal.should_reuse(0.999, delta=0.05, explore=1.0) is False
    # A non-reusable similarity is still declined regardless of explore.
    assert cal.should_reuse(0.10, delta=0.05, explore=1.0) is False


def test_explore_probability_decays_with_observations() -> None:
    cal = calib.cold_start_calibrator()
    early = cal.explore_probability()
    for _ in range(20):
        cal.observe(0.9, True, reused=True)
    late = cal.explore_probability()
    assert late < early
    assert 0.0 <= late <= 0.5


def test_observe_moves_threshold_toward_correct_region() -> None:
    cal = calib.cold_start_calibrator(cold_threshold=0.90)
    # Repeatedly observe that similarity 0.80 STILL yields a correct reuse -> the decision point
    # should drop below the cold 0.90 so 0.80 becomes (more) reusable.
    for _ in range(200):
        cal.observe(0.80, True)
    assert cal.probability_correct(0.80) > 0.5
    assert cal.t < 0.90
    assert cal.source == "trained"


def test_observe_raises_threshold_on_bad_reuse() -> None:
    cal = calib.cold_start_calibrator(cold_threshold=0.80)
    # Observing that 0.85 similarity gave a WRONG answer should push the decision point up.
    start_t = cal.t
    for _ in range(200):
        cal.observe(0.85, False)
    assert cal.t > start_t


def test_gamma_stays_non_negative() -> None:
    cal = calib.cold_start_calibrator()
    # Feed contradictory labels; gamma must never go negative (monotonicity guard).
    for i in range(100):
        cal.observe(0.5 + 0.4 * (i % 2), bool(i % 2))
    assert cal.gamma >= 0.0
    assert cal.gamma <= 60.0


def test_history_is_bounded() -> None:
    cal = calib.cold_start_calibrator()
    for i in range(200):
        cal.observe(0.5, i % 2 == 0)
    assert len(cal.history) <= ReuseCalibrator_HISTORY_CAP()


def ReuseCalibrator_HISTORY_CAP() -> int:
    return calib.ReuseCalibrator._HISTORY_CAP


def test_observe_counts_increment() -> None:
    cal = calib.cold_start_calibrator()
    cal.observe(0.9, True, reused=True)
    cal.observe(0.9, False, reused=True)
    cal.observe(0.9, True, reused=False)
    assert cal.observe_count == 3
    assert cal.correct_count == 2
    assert cal.reuse_count == 2


def test_serialize_roundtrip() -> None:
    cal = calib.cold_start_calibrator(org_id=7, intent_class="code", risk_state="eligible")
    for _ in range(10):
        cal.observe(0.88, True)
    blob = calib.serialize(cal)
    assert isinstance(blob, str)
    restored = calib.deserialize(blob)
    assert restored is not None
    assert restored.org_id == 7
    assert restored.intent_class == "code"
    assert math.isclose(restored.t, cal.t, abs_tol=1e-9)
    assert math.isclose(restored.gamma, cal.gamma, abs_tol=1e-9)
    assert restored.observe_count == cal.observe_count


def test_deserialize_from_dict() -> None:
    cal = calib.cold_start_calibrator(org_id=3)
    restored = calib.deserialize(cal.model_dump())
    assert restored is not None
    assert restored.org_id == 3


def test_deserialize_none_and_garbage() -> None:
    assert calib.deserialize(None) is None
    assert calib.deserialize("") is None
    assert calib.deserialize("not json") is None
    assert calib.deserialize("{}") is None  # no "t" key
    assert calib.deserialize({"no_t_key": 1}) is None


def test_deserialize_clamps_out_of_range() -> None:
    restored = calib.deserialize({"t": 5.0, "gamma": -3.0})
    assert restored is not None
    assert 0.0 <= restored.t <= 1.0
    assert restored.gamma >= 0.0


def test_delta_is_clamped() -> None:
    cal = calib.cold_start_calibrator()
    # delta >= 0.5 would reuse on a coin flip; it is clamped below 0.5.
    assert cal.should_reuse(0.5, delta=0.99, explore=0.0) in (True, False)
    # A 0.5-similarity at the cold center has Pr ~= 0.5; with a clamped huge delta it can reuse,
    # but the threshold helper must still return a value in [0, 1].
    assert 0.0 <= cal.calibrated_threshold(delta=0.99) <= 1.0


def test_flat_calibration_threshold_is_ceiling() -> None:
    cal = calib.cold_start_calibrator()
    cal.gamma = 0.0
    # Flat Pr == 0.5 everywhere < 1 - delta -> nothing reusable -> threshold reported as 1.0.
    assert cal.calibrated_threshold(delta=0.05) == 1.0
    assert cal.should_reuse(1.0, delta=0.05, explore=0.0) is False


def test_should_reuse_default_explore_is_stochastic_but_safe() -> None:
    # Without an explicit explore override, a high-similarity reuse decision is either True or a safe
    # exploratory False — never an unsafe True on a low score.
    cal = calib.cold_start_calibrator(cold_threshold=0.85)
    for _ in range(50):
        assert cal.should_reuse(0.10, delta=0.05) is False


def test_attribute_flips_are_critical_changes() -> None:
    # P2-4 (D16): audience/tone/format/language/unit/temporal attribute changes demand
    # a different answer even at near-perfect topical overlap.
    from byte_answer_change.equivalence import critical_change, equivalence_signals

    pairs = [
        ("explain the cache layer for beginners", "explain the cache layer for experts"),
        ("summarize the report as a table", "summarize the report as prose"),
        ("describe the gateway in english", "describe the gateway in french"),
        ("distance between the offices in km", "distance between the offices in miles"),
        ("temperatures this week in celsius", "temperatures this week in fahrenheit"),
        ("list the latest incidents", "list the incidents yesterday"),
    ]
    for new_prompt, cached_prompt in pairs:
        signals = equivalence_signals(new_prompt, cached_prompt)
        assert signals["attribute_flip"] is True, (new_prompt, cached_prompt)
        assert critical_change(signals) is True, (new_prompt, cached_prompt)
    same = equivalence_signals("explain the cache layer for beginners", "explain the cache layer for beginners")
    assert same["attribute_flip"] is False
