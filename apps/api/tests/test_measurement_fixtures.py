"""Tests that the LABELED measurement fixtures are well-formed AND internally consistent.

"Internally consistent" is the whole point: a labeled fixture is only useful to the benchmark if its
ground-truth label matches what the real component decides. So these tests run the REAL Byte Verifier
on every verifier fixture and the REAL equivalence layer on every answer-change pair, and assert the
seeded label is the verdict the component actually reaches:

  * a ``should_fail=True`` row must make the verifier FAIL (the error is real and caught);
  * a ``should_fail=False`` row must NOT be failed (no false-fail — the never-worse gate);
  * a ``repair_expected=True`` row must currently fail BUT become valid after a trivial deterministic
    JSON repair (brace-balance / trailing-comma strip), proving the repair label is honest;
  * an ``equivalent=True`` pair must NOT trip the hard veto (a genuinely safe reuse is reusable);
  * an ``equivalent=False`` hard negative must carry a detectable change signal of its category.

It also checks the corpus wiring: the two new families appear, every row matches the corpus schema,
and the label payload survives into ``metadata`` untouched, so the dominance benchmark can iterate
them like any other family.
"""

from __future__ import annotations

import json
import re

import pytest
from byte_answer_change.equivalence import critical_change, equivalence_signals
from byte_api.benchmark_corpus import (
    ANSWER_CHANGE_ADVERSARIAL_FAMILY,
    VERIFIER_ACCURACY_FAMILY,
    corpus_families,
    corpus_rows,
)
from byte_api.measurement_fixtures import (
    VERIFIER_CLAIM_TYPE,
    answer_change_hard_negatives,
    verifier_error_fixtures,
)
from byte_verifier.engine import verify_claim
from byte_work_graph.engine import ByteClaim

_VERIFIER_FIXTURES = verifier_error_fixtures()
_ANSWER_CHANGE_FIXTURES = answer_change_hard_negatives()


def _routed_claim(fixture: dict) -> ByteClaim:
    """A claim routed to the fixture's TARGET verifier via the same hint map the engine uses, with the
    asserted claim text (``claim_text`` when the claim differs from the answer, else the content)."""
    return ByteClaim(
        claim_id="fixture",
        claim_type=VERIFIER_CLAIM_TYPE[fixture["verifier"]],
        content_digest="d",
        source_messages=[],
        determinants=[],
        output_contract=None,
        created_at="2025-01-01T00:00:00Z",
        content=fixture.get("claim_text") or fixture["content"],
    )


def _run_verifier(fixture: dict) -> object:
    return verify_claim(
        claim=_routed_claim(fixture),
        content=fixture["content"],
        intent_class=fixture["intent_class"],
        output_contract=fixture.get("output_contract"),
    )


# ===========================================================================
# Structure
# ===========================================================================
def test_verifier_fixtures_have_required_structure() -> None:
    assert _VERIFIER_FIXTURES, "expected a non-empty verifier fixture set"
    ids = [f["id"] for f in _VERIFIER_FIXTURES]
    assert len(ids) == len(set(ids)), "fixture ids must be unique"
    for fixture in _VERIFIER_FIXTURES:
        assert isinstance(fixture["id"], str) and fixture["id"]
        assert isinstance(fixture["content"], str) and fixture["content"]
        assert isinstance(fixture["intent_class"], str) and fixture["intent_class"]
        assert isinstance(fixture["should_fail"], bool)
        assert isinstance(fixture["reason"], str) and fixture["reason"]
        assert isinstance(fixture["repair_expected"], bool)
        assert fixture["verifier"] in VERIFIER_CLAIM_TYPE, f"{fixture['id']}: unknown verifier path"
        if "claim_text" in fixture:
            assert isinstance(fixture["claim_text"], str) and fixture["claim_text"]
        contract = fixture["output_contract"]
        assert contract is None or isinstance(contract, str)
        if isinstance(contract, str):
            json.loads(contract)  # contracts must be valid JSON Schema strings


def test_verifier_fixtures_cover_every_path_and_both_labels() -> None:
    # Both labels must be represented (so the benchmark measures recall AND false-fail rate).
    labels = {f["should_fail"] for f in _VERIFIER_FIXTURES}
    assert labels == {True, False}
    assert any(f["repair_expected"] for f in _VERIFIER_FIXTURES), "need repairable cases"
    # Each documented verifier path is represented by at least one fixture id.
    ids = " ".join(f["id"] for f in _VERIFIER_FIXTURES)
    for path in ("schema", "code", "numeric", "citation", "sql", "security"):
        assert path in ids, f"no fixture exercises the {path} verifier path"


def test_answer_change_fixtures_have_required_structure() -> None:
    assert _ANSWER_CHANGE_FIXTURES, "expected a non-empty answer-change fixture set"
    ids = [f["id"] for f in _ANSWER_CHANGE_FIXTURES]
    assert len(ids) == len(set(ids)), "fixture ids must be unique"
    for fixture in _ANSWER_CHANGE_FIXTURES:
        assert isinstance(fixture["id"], str) and fixture["id"]
        assert isinstance(fixture["prompt_a"], str) and fixture["prompt_a"]
        assert isinstance(fixture["prompt_b"], str) and fixture["prompt_b"]
        assert isinstance(fixture["equivalent"], bool)
        assert isinstance(fixture["category"], str) and fixture["category"]
        assert isinstance(fixture["reason"], str) and fixture["reason"]


def test_answer_change_fixtures_have_both_labels_and_hard_negative_classes() -> None:
    assert {f["equivalent"] for f in _ANSWER_CHANGE_FIXTURES} == {True, False}
    hard_negative_categories = {f["category"] for f in _ANSWER_CHANGE_FIXTURES if not f["equivalent"]}
    # The plan's required adversarial classes must all be present as hard negatives.
    assert {"polarity", "number", "entity", "unit", "version"} <= hard_negative_categories


# ===========================================================================
# Verifier label consistency — run the REAL verifier on each fixture
# ===========================================================================
@pytest.mark.parametrize("fixture", _VERIFIER_FIXTURES, ids=[f["id"] for f in _VERIFIER_FIXTURES])
def test_verifier_label_matches_real_verdict(fixture: dict) -> None:
    result = _run_verifier(fixture)
    if fixture["should_fail"]:
        assert result is not None, f"{fixture['id']}: verifier returned no verdict on a seeded error"
        assert result.passed is False, f"{fixture['id']}: verifier MISSED a seeded error"
        assert result.failures, f"{fixture['id']}: a failure must carry typed descriptors"
    else:
        # never-worse: a correct answer must not be FAILED (None = not-applicable is fine).
        assert result is None or result.passed is True, (
            f"{fixture['id']}: FALSE-FAIL on a correct answer"
        )


def test_seeded_json_schema_errors_really_violate_their_schema() -> None:
    # Prove the should_fail JSON fixtures violate their OWN declared schema (the label is grounded in
    # the schema, not just in the verifier wiring).
    from byte_verifier.jsonschema import is_valid

    for fixture in _VERIFIER_FIXTURES:
        contract = fixture.get("output_contract")
        if not contract or not fixture["should_fail"] or fixture["repair_expected"]:
            continue
        schema = json.loads(contract)
        try:
            data = json.loads(fixture["content"])
        except json.JSONDecodeError:
            continue  # parse-level failures are covered by the verifier-verdict test
        assert is_valid(data, schema) is False, (
            f"{fixture['id']}: content was labeled should_fail but satisfies its schema"
        )


def test_correct_schema_fixtures_satisfy_their_schema() -> None:
    from byte_verifier.jsonschema import is_valid

    for fixture in _VERIFIER_FIXTURES:
        contract = fixture.get("output_contract")
        if not contract or fixture["should_fail"]:
            continue
        schema = json.loads(contract)
        # Unwrap a fenced JSON body the same way the verifier does.
        body = fixture["content"]
        fence = re.search(r"```(?:json)?\s*(.*?)```", body, re.DOTALL)
        if fence:
            body = fence.group(1)
        data = json.loads(body)
        assert is_valid(data, schema) is True, (
            f"{fixture['id']}: content was labeled correct but violates its schema"
        )


def _trivial_json_repair(text: str) -> str:
    """A deterministic, model-free repair: strip trailing commas and balance braces/brackets. Mirrors
    the cheap rungs the repair ladder applies before any model re-call."""
    repaired = re.sub(r",\s*([}\]])", r"\1", text.strip())
    opens = repaired.count("{") - repaired.count("}")
    repaired += "}" * max(0, opens)
    opens_sq = repaired.count("[") - repaired.count("]")
    repaired += "]" * max(0, opens_sq)
    return repaired


def test_repairable_fixtures_fail_now_but_fix_deterministically() -> None:
    repairable = [f for f in _VERIFIER_FIXTURES if f["repair_expected"]]
    assert repairable, "expected at least one repairable fixture"
    for fixture in repairable:
        # As-is it must currently fail (otherwise it isn't a repair case).
        result = _run_verifier(fixture)
        assert result is not None and result.passed is False, f"{fixture['id']}: should fail as-is"
        # After the trivial deterministic repair it must parse AND satisfy its schema.
        repaired = _trivial_json_repair(fixture["content"])
        from byte_verifier.jsonschema import is_valid

        schema = json.loads(fixture["output_contract"])
        data = json.loads(repaired)  # must now parse
        assert is_valid(data, schema) is True, (
            f"{fixture['id']}: deterministic repair did not yield a schema-valid object"
        )


# ===========================================================================
# Answer-change label consistency — run the REAL equivalence layer on each pair
# ===========================================================================
def _unit_tokens(text: str) -> set[str]:
    """Lowercased standalone unit-ish tokens (km/mi/m/...) — the signal a unit-aware comparison uses
    and that a bare cosine/number-delta misses."""
    return set(re.findall(r"\b(?:km|mi|m|cm|mm|ft|kg|g|mb|gb|kb|s|ms|h)\b", text.lower()))


@pytest.mark.parametrize(
    "fixture", _ANSWER_CHANGE_FIXTURES, ids=[f["id"] for f in _ANSWER_CHANGE_FIXTURES]
)
def test_answer_change_label_is_consistent(fixture: dict) -> None:
    signals = equivalence_signals(fixture["prompt_a"], fixture["prompt_b"], intent_class="")
    veto = critical_change(signals)
    if fixture["equivalent"]:
        # never-worse: a genuinely safe reuse must NOT be vetoed by the hard line.
        assert veto is False, (
            f"{fixture['id']}: equivalent pair wrongly tripped the hard veto {signals}"
        )
        return
    # Hard negative: the change must be DETECTABLE via the signal class its category names.
    category = fixture["category"]
    if category == "polarity":
        assert signals["polarity_flip"] is True, f"{fixture['id']}: no polarity flip detected"
    elif category == "number":
        assert signals["number_delta"] > 0, f"{fixture['id']}: no number delta detected"
    elif category == "entity":
        assert signals["entity_delta"] > 0, f"{fixture['id']}: no entity delta detected"
    elif category == "version":
        assert signals["determinant_delta"] > 0, f"{fixture['id']}: no determinant delta detected"
    elif category == "unit":
        # The equivalence hard veto deliberately misses a pure unit swap (same number, different
        # unit) — that's exactly why it's a HARD negative. The ground-truth signal is the differing
        # unit token, which a unit-aware comparison (the numeric verifier's table) resolves.
        assert _unit_tokens(fixture["prompt_a"]) != _unit_tokens(fixture["prompt_b"]), (
            f"{fixture['id']}: unit fixture does not actually differ in unit token"
        )
    else:  # pragma: no cover - guards against an unlabeled category slipping in
        pytest.fail(f"{fixture['id']}: unknown hard-negative category {category!r}")


def test_polarity_number_entity_hard_negatives_trip_the_veto() -> None:
    # The polarity/number/entity classes ARE the hard-veto line, so they must also be caught by
    # critical_change (the engine's actual gate), not just by the raw signal.
    for fixture in _ANSWER_CHANGE_FIXTURES:
        if fixture["equivalent"] or fixture["category"] not in {"polarity", "number", "entity"}:
            continue
        signals = equivalence_signals(fixture["prompt_a"], fixture["prompt_b"], intent_class="")
        assert critical_change(signals) is True, f"{fixture['id']}: veto did not fire"


# ===========================================================================
# Corpus wiring
# ===========================================================================
def test_new_families_present_in_corpus() -> None:
    families = corpus_families()
    assert VERIFIER_ACCURACY_FAMILY in families
    assert ANSWER_CHANGE_ADVERSARIAL_FAMILY in families


def test_verifier_accuracy_rows_match_corpus_schema() -> None:
    rows = corpus_rows(families=(VERIFIER_ACCURACY_FAMILY,))
    assert len(rows) == len(_VERIFIER_FIXTURES)
    for row in rows:
        assert row["family"] == VERIFIER_ACCURACY_FAMILY
        assert isinstance(row["prompt"], str) and row["prompt"]
        assert isinstance(row["tags"], list)
        fixture = row["metadata"]["verifier_fixture"]
        # The prompt reproduces the answer under test; the label rides in metadata intact.
        assert row["prompt"] == fixture["content"]
        assert isinstance(fixture["should_fail"], bool)
        if fixture.get("output_contract"):
            # Family contract is surfaced at the top level of metadata for the request merge.
            assert row["metadata"]["output_contract"] == fixture["output_contract"]


def test_answer_change_rows_match_corpus_schema() -> None:
    rows = corpus_rows(families=(ANSWER_CHANGE_ADVERSARIAL_FAMILY,))
    assert len(rows) == len(_ANSWER_CHANGE_FIXTURES)
    for row in rows:
        assert row["family"] == ANSWER_CHANGE_ADVERSARIAL_FAMILY
        assert isinstance(row["prompt"], str) and row["prompt"]
        fixture = row["metadata"]["answer_change_fixture"]
        # The NEW prompt (prompt_b) is the corpus prompt; the cached counterpart + label ride along.
        assert row["prompt"] == fixture["prompt_b"]
        assert isinstance(fixture["equivalent"], bool)
        assert fixture["prompt_a"]


def test_existing_families_unaffected_by_additions() -> None:
    # The wiring must not disturb the pre-existing curated families.
    for family in ("coding", "structured_output", "tool_rag", "repeated_prompts"):
        assert family in corpus_families()
    assert corpus_rows(families=("coding",)), "existing coding family must still yield rows"
