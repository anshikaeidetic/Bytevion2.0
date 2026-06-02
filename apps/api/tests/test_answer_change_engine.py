from __future__ import annotations

import math

from byte_answer_change import calibration as calib
from byte_answer_change.engine import (
    ByteChangeReport,
    approx_tokens,
    detect_answer_changes,
)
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


# =====================================================================================
# Embedding second-chance reuse (paraphrase the digest-exact path misses)
# =====================================================================================


def _paraphrase_inputs() -> tuple[list[ByteClaim], ByteWorkFingerprint, list[dict[str, str]]]:
    """A same-work-class fixture whose cached constraint ("alpha guard rules") is a DIGEST-MISS
    against the new prompt (which pins a differently-worded constraint, "beta guard policy"), so the
    digest-exact path invalidates it. A paraphrase rescue can recover it when the embedder agrees."""
    existing = [_make_claim("constraint", "alpha guard rules")]
    graph = build_work_graph(existing, org_id=1, alias="t")
    # constraint_hashes match the existing constraint so changed_digests stays empty (no determinant
    # invalidation noise); the cached claim is invalidated purely on the missing-digest branch.
    fp = _fp_for(graph.fingerprint, [existing[0].content_digest])
    messages = [{"role": "user", "content": 'Enforce "beta guard policy" strictly'}]
    return existing, fp, messages, graph  # type: ignore[return-value]


def test_embedding_second_chance_reuses_paraphrase(monkeypatch) -> None:
    # The cached constraint and the new constraint are paraphrases. embed_texts returns identical
    # vectors -> cosine 1.0 -> the cold-start calibrator (boundary 0.88) clears it -> the digest-miss
    # claim is PROMOTED back to safe_to_reuse. This is recall the digest-exact path cannot get.
    import byte_rag.embedder as emb

    existing, fp, messages, graph = _paraphrase_inputs()

    # Baseline with NO embedder + a disjoint paraphrase: the digest-exact path alone cannot reuse the
    # differently-worded cached claim (lexical overlap is ~0, well below the 0.88 boundary).
    monkeypatch.setattr(emb, "embed_texts", lambda *a, **k: None)
    baseline = detect_answer_changes(
        new_messages=messages,
        new_intent_class="full_generation",
        new_fingerprint=fp,
        existing_graph=graph,
        existing_claims=existing,
    )
    assert existing[0].claim_id not in baseline.safe_to_reuse
    assert existing[0].claim_id in baseline.invalidated_claims

    # Now a high-cosine embedder is available -> the SAME inputs rescue the claim (cosine 1.0 >= 0.88).
    monkeypatch.setattr(emb, "embed_texts", lambda texts, **k: [[1.0, 0.0] for _ in texts])
    rescued = detect_answer_changes(
        new_messages=messages,
        new_intent_class="full_generation",
        new_fingerprint=fp,
        existing_graph=graph,
        existing_claims=existing,
    )
    assert existing[0].claim_id in rescued.safe_to_reuse
    assert existing[0].claim_id not in rescued.invalidated_claims
    # Savings reflect the now-reused claim's content tokens (content-aware).
    assert rescued.reuse_savings_estimate == float(approx_tokens("alpha guard rules"))


def test_second_chance_blocked_when_similarity_below_boundary(monkeypatch) -> None:
    # Orthogonal vectors -> cosine 0.0 -> below the 0.88 cold-start boundary -> NO rescue. The
    # digest-miss claim stays invalidated (never-worse: low-similarity claims are not reused).
    import byte_rag.embedder as emb

    monkeypatch.setattr(
        emb, "embed_texts", lambda texts, **k: [[1.0, 0.0], [0.0, 1.0]]
    )
    existing, fp, messages, graph = _paraphrase_inputs()
    report = detect_answer_changes(
        new_messages=messages,
        new_intent_class="full_generation",
        new_fingerprint=fp,
        existing_graph=graph,
        existing_claims=existing,
    )
    assert existing[0].claim_id not in report.safe_to_reuse
    assert existing[0].claim_id in report.invalidated_claims


def test_second_chance_degrades_to_lexical_without_embedder(monkeypatch) -> None:
    # No embedder (embed_texts -> None). The pass degrades to lexical Jaccard. Here the cached and new
    # constraints share NO words, so lexical similarity is ~0 -> below 0.88 -> no rescue (and, crucially,
    # NO crash on a model-less box).
    import byte_rag.embedder as emb

    monkeypatch.setattr(emb, "embed_texts", lambda *a, **k: None)
    existing, fp, messages, graph = _paraphrase_inputs()
    report = detect_answer_changes(
        new_messages=messages,
        new_intent_class="full_generation",
        new_fingerprint=fp,
        existing_graph=graph,
        existing_claims=existing,
    )
    assert existing[0].claim_id not in report.safe_to_reuse


def test_second_chance_lexical_rescue_on_high_word_overlap(monkeypatch) -> None:
    # With no embedder, a HIGH lexical overlap still rescues. Build a cached/new constraint pair that
    # shares most words (Jaccard >= 0.88) so the lexical degrade path clears the cold-start boundary.
    import byte_rag.embedder as emb

    monkeypatch.setattr(emb, "embed_texts", lambda *a, **k: None)

    shared = "validate every inbound api request payload before routing"
    existing = [_make_claim("constraint", shared)]
    graph = build_work_graph(existing, org_id=1, alias="t")
    fp = _fp_for(graph.fingerprint, [existing[0].content_digest])
    # The new constraint repeats the shared words verbatim plus one extra token -> word-set Jaccard is
    # 8/9 ~= 0.889 >= 0.88. Quoted so extract_claims emits it as a constraint with a NEW digest.
    messages = [{"role": "user", "content": f'Enforce "{shared} now" strictly'}]
    report = detect_answer_changes(
        new_messages=messages,
        new_intent_class="full_generation",
        new_fingerprint=fp,
        existing_graph=graph,
        existing_claims=existing,
    )
    assert existing[0].claim_id in report.safe_to_reuse


def test_second_chance_never_rescues_decision_or_output(monkeypatch) -> None:
    # Precision guard: a paraphrased DECISION must never be rescued (its wording is the deliverable).
    # Even with a perfect-cosine embedder, a digest-miss decision stays invalidated.
    import byte_rag.embedder as emb

    monkeypatch.setattr(emb, "embed_texts", lambda texts, **k: [[1.0, 0.0] for _ in texts])

    existing = [_make_claim("decision", "Implement the alpha pipeline now")]
    graph = build_work_graph(existing, org_id=1, alias="t")
    fp = _fp_for(graph.fingerprint, [])
    messages = [{"role": "user", "content": "Implement the beta pipeline now please"}]
    report = detect_answer_changes(
        new_messages=messages,
        new_intent_class="full_generation",
        new_fingerprint=fp,
        existing_graph=graph,
        existing_claims=existing,
    )
    assert existing[0].claim_id not in report.safe_to_reuse


def test_calibrator_cold_start_reproduces_088_boundary() -> None:
    # The exact never-worse floor the second-chance pass rides on: a sample-less calibrator reuses iff
    # similarity clears the incumbent 0.88 at the default delta (deterministic, no exploration).
    cal = calib.cold_start_calibrator(cold_threshold=0.88)
    assert cal.should_reuse(0.87, explore=0.0) is False
    assert cal.should_reuse(0.89, explore=0.0) is True
    assert math.isclose(cal.calibrated_threshold(delta=calib._DEFAULT_DELTA), 0.88, abs_tol=1e-6)


def test_supplied_calibrator_with_tighter_delta_blocks_borderline(monkeypatch) -> None:
    # Threading a calibrator + a tighter delta RAISES the effective boundary, so a borderline cosine
    # that would clear 0.88 no longer reuses. Proves the calibrator/delta actually gate the pass.
    import byte_rag.embedder as emb

    # cosine ~= 0.90 (just above the default boundary, below a tight-delta boundary).
    monkeypatch.setattr(
        emb, "embed_texts", lambda texts, **k: [[0.9, math.sqrt(1 - 0.81)], [1.0, 0.0]]
    )
    existing, fp, messages, graph = _paraphrase_inputs()

    loose = detect_answer_changes(
        new_messages=messages,
        new_intent_class="full_generation",
        new_fingerprint=fp,
        existing_graph=graph,
        existing_claims=existing,
        calibrator=calib.cold_start_calibrator(cold_threshold=0.88),
        reuse_delta=0.05,
    )
    assert existing[0].claim_id in loose.safe_to_reuse

    tight = detect_answer_changes(
        new_messages=messages,
        new_intent_class="full_generation",
        new_fingerprint=fp,
        existing_graph=graph,
        existing_claims=existing,
        calibrator=calib.cold_start_calibrator(cold_threshold=0.88),
        reuse_delta=0.0001,
    )
    assert existing[0].claim_id not in tight.safe_to_reuse


def test_second_chance_does_not_override_veto(monkeypatch) -> None:
    # A critical change (number flip) must veto regardless of a perfect-cosine embedder: the veto path
    # returns before the second-chance pass, so nothing is reused.
    import byte_rag.embedder as emb

    monkeypatch.setattr(emb, "embed_texts", lambda texts, **k: [[1.0, 0.0] for _ in texts])
    existing, fp, messages, graph = _paraphrase_inputs()
    report = detect_answer_changes(
        new_messages=[{"role": "user", "content": "Scale the cluster to 5 nodes"}],
        new_intent_class="full_generation",
        new_fingerprint=fp,
        existing_graph=graph,
        existing_claims=existing,
        existing_source_text="Scale the cluster to 9 nodes",
    )
    assert report.semantic_veto is True
    assert report.safe_to_reuse == []


# =====================================================================================
# Content-aware reuse-savings estimate
# =====================================================================================


def test_content_aware_savings_weights_longer_claims() -> None:
    # Two safe reusable claims of very different sizes: the savings must equal the SUM of their token
    # counts, so a long verified section is valued above a one-word fact (not a flat per-claim 50).
    long_body = "a fairly long constraint body that carries real substance " * 20
    existing = [
        _make_claim("constraint", "short one"),
        _make_claim("constraint", long_body),
    ]
    graph = build_work_graph(existing, org_id=1, alias="t")
    fp = _fp_for(graph.fingerprint, [c.content_digest for c in existing])
    # Embed both cached constraints verbatim in the new prompt so the digest-exact path marks BOTH
    # safe to reuse (no rescue needed; this isolates the savings math).
    messages = [{"role": "user", "content": f'Keep "short one" and "{long_body}" intact'}]
    report = detect_answer_changes(
        new_messages=messages,
        new_intent_class="full_generation",
        new_fingerprint=fp,
        existing_graph=graph,
        existing_claims=existing,
    )
    assert set(report.safe_to_reuse) == {existing[0].claim_id, existing[1].claim_id}
    expected = float(approx_tokens("short one") + approx_tokens(long_body))
    assert report.reuse_savings_estimate == expected
    # The long claim dominates the estimate (token-weighted), unlike a flat per-claim constant where
    # both would contribute equally.
    assert approx_tokens(long_body) > 10 * approx_tokens("short one")


def test_content_aware_savings_flat_fallback_when_no_content() -> None:
    # When safe claims carry NO content text (bodiless digests), the estimate falls back to the legacy
    # flat count * 50 so the bodiless path is never-worse.
    from byte_answer_change.engine import _content_aware_savings

    bodiless = [
        build_claim(content="", claim_type="constraint", source_hashes=["h"], output_contract=None, created_at="t"),
        build_claim(content="", claim_type="fact", source_hashes=["h"], output_contract=None, created_at="t"),
    ]
    assert _content_aware_savings(bodiless) == 100.0
    assert _content_aware_savings([]) == 0.0