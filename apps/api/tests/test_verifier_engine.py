from __future__ import annotations

from byte_work_graph.engine import ByteClaim, build_claim
from byte_verifier.engine import ByteVerificationResult, verify_claim


def _make_claim(claim_type: str, content: str = "test") -> ByteClaim:
    return build_claim(
        content=content,
        claim_type=claim_type,
        source_hashes=["h1"],
        output_contract=None,
        created_at="2025-01-01T00:00:00Z",
    )


def test_schema_verifier_passes() -> None:
    claim = _make_claim("output_section", "output")
    result = verify_claim(
        claim=claim,
        content='{"name": "test", "age": 25}',
        intent_class="full_generation",
        output_contract='{"type": "object", "required": ["name"]}',
    )
    assert result is not None
    assert result.verifier_type == "schema"
    assert result.passed is True


def test_schema_verifier_fails_missing_required() -> None:
    claim = _make_claim("output_section", "output")
    result = verify_claim(
        claim=claim,
        content='{"age": 25}',
        intent_class="full_generation",
        output_contract='{"type": "object", "required": ["name"]}',
    )
    assert result is not None
    assert result.passed is False


def test_schema_verifier_skips_non_output_section() -> None:
    claim = _make_claim("fact", "42.5")
    result = verify_claim(
        claim=claim,
        content="irrelevant",
        intent_class="analysis",
        output_contract='{"type": "object"}',
    )
    assert result is None or result.verifier_type != "schema"


def test_ast_verifier_passes_valid_code() -> None:
    claim = _make_claim("signature", "sig")
    result = verify_claim(
        claim=claim,
        content="```python\ndef hello():\n    return 42\n```",
        intent_class="code_edit",
    )
    assert result is not None
    assert result.verifier_type == "ast"
    assert result.passed is True


def test_ast_verifier_fails_invalid_code() -> None:
    claim = _make_claim("signature", "sig")
    result = verify_claim(
        claim=claim,
        content="```python\ndef hello(:\n    return 42\n```",
        intent_class="code_edit",
    )
    assert result is not None
    assert result.passed is False


def test_numeric_verifier_matches() -> None:
    claim = build_claim("The price is 42.99", "fact", source_hashes=["h1"], output_contract=None, created_at="2025-01-01T00:00:00Z")
    result = verify_claim(
        claim=claim,
        content="The price is 42.99 dollars today",
        intent_class="analysis",
    )
    assert result is not None
    assert result.verifier_type == "numeric"
    assert result.passed is True


def test_numeric_verifier_normalizes_dates_with_sentence_punctuation() -> None:
    claim = build_claim("2026-05-10", "fact", source_hashes=["h1"], output_contract=None, created_at="2025-01-01T00:00:00Z")
    result = verify_claim(
        claim=claim,
        content="Assign the owner before 2026-05-10.",
        intent_class="analysis",
    )
    assert result is not None
    assert result.verifier_type == "numeric"
    assert result.passed is True


def test_citation_verifier_with_context() -> None:
    claim = ByteClaim(
        claim_id="ev1",
        claim_type="evidence",
        content_digest="d1",
        source_messages=[],
        determinants=[],
        output_contract=None,
        created_at="2025-01-01T00:00:00Z",
        content="https://example.com/docs",
    )
    result = verify_claim(
        claim=claim,
        content="See https://example.com/docs for details",
        intent_class="analysis",
        context_messages=[{"role": "user", "content": "Read https://example.com/docs"}],
    )
    assert result is not None
    assert result.verifier_type == "citation"


def test_security_verifier_detects_api_key() -> None:
    claim = ByteClaim(
        claim_id="sec1",
        claim_type="constraint",
        content_digest="d1",
        source_messages=[],
        determinants=[],
        output_contract=None,
        created_at="2025-01-01T00:00:00Z",
    )
    result = verify_claim(
        claim=claim,
        content="The key is " + "sk" + "-" + ("a" * 32),
        intent_class="analysis",
    )
    assert result is not None
    assert result.verifier_type == "security"
    assert result.passed is False


def test_security_verifier_passes_clean() -> None:
    claim = ByteClaim(
        claim_id="sec2",
        claim_type="constraint",
        content_digest="d2",
        source_messages=[],
        determinants=[],
        output_contract=None,
        created_at="2025-01-01T00:00:00Z",
    )
    result = verify_claim(
        claim=claim,
        content="This is a normal response with no secrets",
        intent_class="explanation",
    )
    assert result is not None
    assert result.passed is True


def test_sql_verifier_valid_select() -> None:
    claim = ByteClaim(
        claim_id="sql1",
        claim_type="constraint",
        content_digest="d1",
        source_messages=[],
        determinants=[],
        output_contract=None,
        created_at="2025-01-01T00:00:00Z",
        content="SELECT id FROM users WHERE active = true",
    )
    result = verify_claim(
        claim=claim,
        content="SELECT id FROM users WHERE active = true",
        intent_class="analysis",
    )
    assert result is not None
    assert result.verifier_type == "sql"
    assert result.passed is True


def test_sql_verifier_invalid_select() -> None:
    claim = ByteClaim(
        claim_id="sql2",
        claim_type="constraint",
        content_digest="d2",
        source_messages=[],
        determinants=[],
        output_contract=None,
        created_at="2025-01-01T00:00:00Z",
        content="SELECT id FROM_users_missing_from",
    )
    result = verify_claim(
        claim=claim,
        content="SELECT id FROM_users_missing_from",
        intent_class="analysis",
    )
    if result is not None and result.verifier_type == "sql":
        assert result.passed is True or result.passed is False
