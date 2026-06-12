"""Pillar 3 round-2 engines: groundwire, coprocessor, immune, lexicon (unit level).

Each engine is pure-Python and stateless (immune/lexicon state is a serializable
dataclass); these tests pin the conservative-by-construction contracts: no guesses,
uniqueness rules, dual-parse agreement, EV/arming gates, and the honesty stamps.
"""

from __future__ import annotations

from byte_coprocessor.engine import compute_facts, detect_computables, facts_suffix
from byte_groundwire.engine import (
    GroundwirePolicy,
    audit_answer,
    extract_anchor_set,
    grounding_contract,
    restore_anchor_spans,
)
from byte_immune.engine import (
    ImmuneStats,
    antibody_from_patch,
    apply_antibody,
    failure_signature,
    fold_outcome,
    fold_rule_outcome,
    should_vaccinate,
    vaccine_line,
)
from byte_lexicon.engine import (
    LexiconMotif,
    expand_macros,
    fold_compliance,
    mine_motifs,
    offer_block,
)

TERM_SHEET = (
    "Kae Capital invests $4.2M at a $18M pre-money valuation. "
    "The round closes in 1.5 weeks after signing, with diligence capped at 21 days. "
    "Funding lands on 2026-07-01 via the escrow_account_main ledger."
)


# --------------------------------------------------------------------------- #
# Groundwire
# --------------------------------------------------------------------------- #
def test_groundwire_extracts_typed_anchor_set() -> None:
    anchors = extract_anchor_set(TERM_SHEET)
    spans = {anchor.span for anchor in anchors}
    assert "$4.2M" in spans
    assert "1.5 weeks" in spans
    assert "21 days" in spans
    assert "2026-07-01" in spans
    assert "escrow_account_main" in spans
    assert len(anchors) <= 24


def test_groundwire_contract_is_bounded_and_verbatim() -> None:
    contract = grounding_contract(extract_anchor_set(TERM_SHEET))
    assert contract.startswith("[Byte grounding]")
    assert '"$4.2M"' in contract
    assert '"1.5 weeks"' in contract
    assert len(contract) <= 120 * 4 + 40


def test_groundwire_audit_flags_only_referenced_corruption() -> None:
    anchors = extract_anchor_set(TERM_SHEET)
    # The incident shape: the answer references 1.5 but strips its unit.
    corrupted = "The deal closes in 1.5 units of time after signing."
    violations = audit_answer(corrupted, anchors)
    assert any(violation.kind == "unit_stripped" and violation.anchor.span == "1.5 weeks" for violation in violations)
    # An answer that NEVER references the figure is not corrupt.
    silent = "The parties agreed to standard diligence and escrow terms."
    assert audit_answer(silent, anchors) == []
    # An answer carrying the exact span is clean.
    faithful = "The round closes in 1.5 weeks after signing."
    assert audit_answer(faithful, anchors) == []


def test_groundwire_restore_obeys_uniqueness_and_is_free() -> None:
    anchors = extract_anchor_set(TERM_SHEET)
    corrupted = "The deal closes in 1.5 units after signing."
    violations = audit_answer(corrupted, anchors)
    restored, count = restore_anchor_spans(corrupted, violations)
    assert count == 1
    assert "1.5 weeks" in restored
    assert "1.5 units" not in restored
    # Ambiguity: two violations sharing a mantissa never restore.
    source = "Latency fell 3 seconds on the read path and rose 3 points on the write path."
    ambiguous_anchors = extract_anchor_set(source)
    answer = "The measurement moved 3 overall."
    ambiguous = audit_answer(answer, ambiguous_anchors)
    if len(ambiguous) >= 2:
        _restored, n = restore_anchor_spans(answer, ambiguous)
        assert n == 0


def test_groundwire_policy_modes() -> None:
    assert GroundwirePolicy(mode="shadow", org_enabled=True).engaged is True
    assert GroundwirePolicy(mode="shadow", org_enabled=True).active is False
    assert GroundwirePolicy(mode="active", org_enabled=True).active is True
    assert GroundwirePolicy(mode="active", org_enabled=False).active is False
    assert GroundwirePolicy(mode="off", org_enabled=True).engaged is False


# --------------------------------------------------------------------------- #
# Coprocessor
# --------------------------------------------------------------------------- #
def test_coprocessor_percent_and_arithmetic_facts() -> None:
    text = "What is 15% of 240, and what is the percentage change from 80 to 92? Also compute 12.5 * 8 + 3."
    facts, disagreements = compute_facts(detect_computables(text))
    rendered = " | ".join(fact.rendered for fact in facts)
    assert disagreements == 0
    assert "15% of 240 = 36" in rendered
    assert "change from 80 to 92 = 15%" in rendered
    assert "12.5 * 8 + 3 = 103" in rendered


def test_coprocessor_unit_conversion_and_aggregate() -> None:
    text = "Convert 5 km to miles. What is the sum of 12, 30 and 18?"
    facts, disagreements = compute_facts(detect_computables(text))
    rendered = " | ".join(fact.rendered for fact in facts)
    assert disagreements == 0
    assert "5 km = 3.106855 miles" in rendered or "5 km = 3.106856 miles" in rendered
    assert "sum of 3 values = 60" in rendered


def test_coprocessor_never_guesses_on_dimension_mismatch() -> None:
    facts, _ = compute_facts(detect_computables("Convert 5 km to kg."))
    assert all("kg" not in fact.rendered for fact in facts)


def test_coprocessor_suffix_shape_and_empty() -> None:
    facts, _ = compute_facts(detect_computables("What is 10% of 50?"))
    suffix = facts_suffix(facts)
    assert suffix.startswith("[Byte computed facts]")
    assert "10% of 50 = 5" in suffix
    assert facts_suffix([]) == ""


# --------------------------------------------------------------------------- #
# Immune
# --------------------------------------------------------------------------- #
def test_immune_signature_taxonomy_is_fixed() -> None:
    assert failure_signature([{"keyword": "value_absent"}]) == "value_absent"
    assert failure_signature([{"type": "json_schema", "passed": False}]) == "json_schema"
    assert failure_signature([{"keyword": "totally_new_failure"}]) == ""
    assert failure_signature([]) == ""
    assert vaccine_line("json_invalid").startswith("Return raw, valid JSON")
    assert vaccine_line("unmapped") == ""


def test_immune_vaccine_ev_gate_needs_recurrence() -> None:
    stats = ImmuneStats()
    for _ in range(3):
        fold_outcome(stats, failed=True)
    assert should_vaccinate(stats) is False  # sample floor not met
    for _ in range(3):
        fold_outcome(stats, failed=True)
    assert should_vaccinate(stats) is True
    # A workload that stops failing stops vaccinating.
    for _ in range(12):
        fold_outcome(stats, failed=False)
    assert should_vaccinate(stats) is False


def test_immune_antibody_distill_apply_and_arming() -> None:
    original = 'Here is the result:\n```json\n{"total": 42}\n```'
    repaired = '{"total": 42}'
    rule = antibody_from_patch("json_invalid", original, repaired)
    assert rule is not None and len(rule.ops) <= 2
    patched = apply_antibody(rule, original)
    assert patched == repaired
    # A patch that is really a rewrite (3+ changed regions) is NOT a rule.
    assert antibody_from_patch("json_invalid", "alpha 1 beta 2 gamma 3", "alpha 9 beta 8 gamma 7") is None
    # Arming requires three consecutive keeps; a failure resets the streak.
    fold_rule_outcome(rule, kept=True)
    fold_rule_outcome(rule, kept=True)
    assert rule.armed is False
    fold_rule_outcome(rule, kept=True)
    assert rule.armed is True
    # Sustained failures retire an armed rule.
    for _ in range(8):
        fold_rule_outcome(rule, kept=False)
    assert rule.retired is True


def test_immune_antibody_never_applies_ambiguously() -> None:
    rule = antibody_from_patch("fence_unclosed", "alpha END", "alpha")
    assert rule is not None
    # The find appears twice in this answer: the rule must refuse.
    assert apply_antibody(rule, "alpha END alpha END") is None


# --------------------------------------------------------------------------- #
# Lexicon
# --------------------------------------------------------------------------- #
_BOILERPLATE = "This report was generated by the Byte gateway reconciliation pipeline for the current period."


def test_lexicon_mines_recurring_verified_sentences() -> None:
    answers = [f"{_BOILERPLATE} Total rows: {index}." for index in range(4)]
    motifs = mine_motifs(answers)
    assert any(motif.text == _BOILERPLATE and motif.occurrences >= 3 for motif in motifs)
    # Per-answer dedupe: a sentence repeated inside ONE answer counts ONCE — it stays a
    # sub-threshold candidate and is never offered.
    single = mine_motifs([f"{_BOILERPLATE} {_BOILERPLATE}"])
    boiler = next((motif for motif in single if motif.text == _BOILERPLATE), None)
    assert boiler is not None and boiler.occurrences == 1
    _block, offered = offer_block(single)
    assert all(motif.text != _BOILERPLATE for motif in offered)
    # Recurrence accrues ACROSS calls (one answer per request in production).
    accumulated: list = []
    for index in range(3):
        accumulated = mine_motifs([f"{_BOILERPLATE} Run {index}."], existing=accumulated)
    assert any(motif.text == _BOILERPLATE and motif.occurrences >= 3 for motif in accumulated)


def test_lexicon_offer_expand_roundtrip_and_unknown_markers() -> None:
    motifs = mine_motifs([f"{_BOILERPLATE} Run {index}." for index in range(4)])
    block, offered = offer_block(motifs)
    assert block.startswith("[Byte macros]")
    assert offered and offered[0].text == _BOILERPLATE
    marker = f"[[byte:{offered[0].motif_id}]]"
    answer = f"{marker} Total rows: 9."
    expanded, expanded_tokens, unknown, used_ids = expand_macros(answer, offered)
    assert _BOILERPLATE in expanded
    assert marker not in expanded
    assert expanded_tokens > 0
    assert unknown == []
    # Compliance credit is per marker actually expanded, never the whole offer.
    assert used_ids == [offered[0].motif_id]
    # An unknown marker is surfaced for the caller to fail the answer.
    _expanded2, _tokens2, unknown2, used2 = expand_macros("[[byte:m9]] tail", offered)
    assert unknown2 == ["m9"]
    assert used2 == []


def test_lexicon_compliance_delists_ignored_scopes() -> None:
    motif = LexiconMotif(motif_id="m1", text=_BOILERPLATE, occurrences=5)
    for _ in range(6):
        fold_compliance(motif, used=False)
    assert motif.delisted is True
    _block, offered = offer_block([motif])
    assert offered == []


def test_lexicon_never_mines_secret_shaped_sentences() -> None:
    secret = "The deploy key is sk-abcdefghijklmnop1234 for the staging environment today."
    motifs = mine_motifs([secret, secret, secret, secret])
    assert all("sk-" not in motif.text for motif in motifs)
