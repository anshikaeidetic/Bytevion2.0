"""C0a verifier-truth regressions (byte_verifier.engine): precision-aware equation
tolerance, currency magnitudes, and normalized citation grounding.

Each test encodes a FALSE verdict the old verifier minted on the incident class:
- equations compared with rel_tol=1e-9, so every legitimately ROUNDED division in
  prose ("10/3 = 3.33") false-failed and produced bogus failed_verification states;
- "$2.5M" parsed its suffix through the physical-unit table as 2.5 METRES, so a
  correct financial answer false-failed against its own source while a genuinely
  wrong "2.5 m" answer false-passed;
- citations were verbatim-substring matched, so a cosmetically different but
  identical URL (scheme/host case, trailing slash) read as citation_ungrounded.
"""
from __future__ import annotations

from byte_verifier.engine import verify_claim
from byte_work_graph.engine import ByteClaim


def _claim(claim_type: str, content: str) -> ByteClaim:
    return ByteClaim(
        claim_id="c1",
        claim_type=claim_type,
        content_digest="d",
        source_messages=[],
        determinants=[],
        output_contract=None,
        created_at="2025-01-01T00:00:00Z",
        content=content,
    )


def _fact(content: str) -> ByteClaim:
    return _claim("fact", content)


def _evidence(content: str) -> ByteClaim:
    return _claim("evidence", content)


# ==========================================================================
# Equation recompute — tolerance is half an ulp of the CLAIM's printed precision.
# ==========================================================================
def test_equation_rounded_division_passes() -> None:
    # Old rel_tol=1e-9 failed this correct, normally-rounded claim (|3.3333-3.33| >> 1e-9).
    result = verify_claim(claim=_fact("10 / 3 = 3.33"), content="irrelevant", intent_class="analysis")
    assert result is not None and result.verifier_type == "numeric"
    assert result.passed is True
    assert result.failures == []


def test_equation_two_decimal_rounding_passes() -> None:
    result = verify_claim(claim=_fact("100 / 7 = 14.29"), content="irrelevant", intent_class="analysis")
    assert result is not None and result.passed is True


def test_equation_wrong_arithmetic_still_fails() -> None:
    # The honest bar stays: at integer precision the tolerance is 0.5, and |4 - 5| = 1.
    result = verify_claim(claim=_fact("2 + 2 = 5"), content="irrelevant", intent_class="analysis")
    assert result is not None and result.verifier_type == "numeric"
    assert result.passed is False
    assert result.failures and result.failures[0]["keyword"] == "arithmetic"


def test_equation_misrounded_division_still_fails() -> None:
    # Precision-aware does not mean lenient: 10/3 printed to one decimal must be 3.3, not 3.4
    # (|3.3333 - 3.4| = 0.0667 > half an ulp = 0.05).
    result = verify_claim(claim=_fact("10 / 3 = 3.4"), content="irrelevant", intent_class="analysis")
    assert result is not None and result.passed is False


# ==========================================================================
# Currency-led figures — money multipliers, never the physical-unit table.
# ==========================================================================
def test_currency_suffix_matches_expanded_magnitude() -> None:
    # Old code: "$2.5M" -> 2.5 metres, which can never equal 2,500,000 -> false-fail on a
    # CORRECT financial answer (the term-sheet incident class).
    result = verify_claim(
        claim=_fact("the raise was $2.5M"),
        content="they wired $2,500,000 in total",
        intent_class="analysis",
    )
    assert result is not None and result.verifier_type == "numeric"
    assert result.passed is True


def test_currency_never_matches_metres() -> None:
    # Old code FALSE-PASSED this: "$2.5M" (2.5 "metres") == "2.5 m". Currency and length are
    # different dimensions; a money claim must never be satisfied by a length measurement.
    result = verify_claim(
        claim=_fact("the raise was $2.5M"),
        content="the rope is 2.5 m long",
        intent_class="analysis",
    )
    assert result is not None and result.passed is False
    assert result.failures and result.failures[0]["keyword"] == "value_absent"


def test_bare_currency_never_cross_matches_lengths() -> None:
    # "$5" carries the currency dimension even without a multiplier suffix, so neither an
    # equal-magnitude length ("5 m") nor a converted one ("5 km") can satisfy it.
    for answer in ("the rod is 5 m", "the route is 5 km"):
        result = verify_claim(claim=_fact("the fee is $5"), content=answer, intent_class="analysis")
        assert result is not None and result.passed is False, answer


def test_currency_multiplier_table_covers_billions() -> None:
    # "bn" is a money multiplier (1e9); the magnitude matches the expanded figure.
    result = verify_claim(
        claim=_fact("a €3bn fund"),
        content="the fund totals €3,000,000,000 overall",
        intent_class="analysis",
    )
    assert result is not None and result.passed is True


# ==========================================================================
# Citation grounding — normalized URLs (case-insensitive scheme/host, trailing slash).
# ==========================================================================
def test_citation_grounds_normalized_url() -> None:
    # Old verbatim-substring matching read this as citation_ungrounded: "HTTPS://Example.com/doc/"
    # and "https://example.com/doc" are the SAME resource (scheme/host case-insensitive, the
    # trailing slash cosmetic). The uppercase scheme must also still be EXTRACTED as a URL.
    result = verify_claim(
        claim=_evidence("see HTTPS://Example.com/doc/ for details"),
        content="cited above",
        intent_class="analysis",
        context_messages=[{"role": "user", "content": "read https://example.com/doc please"}],
    )
    assert result is not None and result.verifier_type == "citation"
    assert result.passed is True
    assert result.details["cited_found"] == 1


def test_citation_trailing_slash_in_context_grounds() -> None:
    # Normalization applies to BOTH sides: a slashless citation grounds against a slashed source.
    result = verify_claim(
        claim=_evidence("see https://example.com/doc for details"),
        content="cited above",
        intent_class="analysis",
        context_messages=[{"role": "user", "content": "source: https://example.com/doc/ here"}],
    )
    assert result is not None and result.passed is True


def test_citation_path_case_still_enforced() -> None:
    # Paths are case-SENSITIVE on the web; normalization must not over-ground /DOC onto /doc.
    result = verify_claim(
        claim=_evidence("see https://example.com/DOC for details"),
        content="cited above",
        intent_class="analysis",
        context_messages=[{"role": "user", "content": "read https://example.com/doc please"}],
    )
    assert result is not None and result.passed is False
    assert result.failures and result.failures[0]["keyword"] == "citation_ungrounded"


def test_citation_truly_ungrounded_still_fails() -> None:
    # The fix removes COSMETIC false-fails only; a URL absent from the context stays a failure.
    result = verify_claim(
        claim=_evidence("see https://example.com/other for details"),
        content="cited above",
        intent_class="analysis",
        context_messages=[{"role": "user", "content": "read https://example.com/doc please"}],
    )
    assert result is not None and result.passed is False
    assert result.failures[0]["expected"] == "https://example.com/other"
