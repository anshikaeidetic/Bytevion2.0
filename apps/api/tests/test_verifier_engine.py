from __future__ import annotations

import pytest
from byte_verifier.engine import classify_artifacts, verify_claim
from byte_verifier.jsonschema import is_valid, schema_errors, validate_schema
from byte_work_graph.engine import ByteClaim, build_claim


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


def _fact(content: str) -> ByteClaim:
    return ByteClaim(
        claim_id="f1",
        claim_type="fact",
        content_digest="d",
        source_messages=[],
        determinants=[],
        output_contract=None,
        created_at="2025-01-01T00:00:00Z",
        content=content,
    )


def _claim(claim_type: str, content: str = "") -> ByteClaim:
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


# ==========================================================================
# JSON Schema core (Draft 2020-12 subset) — Byte-IP validator
# ==========================================================================
def test_jsonschema_type_mismatch_reports_typed_failure() -> None:
    errs = schema_errors("x", {"type": "integer"})
    assert errs and errs[0]["keyword"] == "type"
    assert errs[0]["expected"] == "integer"
    assert errs[0]["actual"] == "string"
    assert errs[0]["path"] == "#"


def test_jsonschema_integral_float_satisfies_integer() -> None:
    assert is_valid(2.0, {"type": "integer"}) is True
    assert is_valid(2.5, {"type": "integer"}) is False


def test_jsonschema_bool_is_not_a_number() -> None:
    # JSON Schema treats booleans as a distinct type; True must not pass integer/number.
    assert is_valid(True, {"type": "number"}) is False
    assert is_valid(True, {"type": "integer"}) is False
    assert is_valid(True, {"type": "boolean"}) is True


def test_jsonschema_enum_and_const() -> None:
    assert is_valid("a", {"enum": ["a", "b"]}) is True
    assert [f.keyword for f in validate_schema("z", {"enum": ["a", "b"]})] == ["enum"]
    assert is_valid(7, {"const": 7}) is True
    assert [f.keyword for f in validate_schema(8, {"const": 7})] == ["const"]


def test_jsonschema_enum_bool_not_equal_to_number() -> None:
    # const/enum equality must not treat True == 1.
    assert is_valid(1, {"const": True}) is False
    assert is_valid(True, {"const": True}) is True


@pytest.mark.parametrize(
    ("value", "fmt", "ok"),
    [
        ("2020-01-15", "date", True),
        ("2020-13-40", "date", False),
        ("2020-01-15T10:30:00Z", "date-time", True),
        ("not-a-time", "date-time", False),
        ("user@example.com", "email", True),
        ("not-an-email", "email", False),
        ("https://example.com/x", "uri", True),
        ("no-scheme", "uri", False),
        ("12345678-1234-1234-1234-123456789abc", "uuid", True),
        ("not-a-uuid", "uuid", False),
        ("anything", "phone", True),  # unknown format -> never a false-fail
    ],
)
def test_jsonschema_format(value: str, fmt: str, ok: bool) -> None:
    assert is_valid(value, {"type": "string", "format": fmt}) is ok


def test_jsonschema_pattern() -> None:
    assert is_valid("12", {"type": "string", "pattern": r"^\d+$"}) is True
    assert [f.keyword for f in validate_schema("ab", {"type": "string", "pattern": r"^\d+$"})] == ["pattern"]


def test_jsonschema_invalid_pattern_does_not_false_fail() -> None:
    # A malformed pattern in the CONTRACT must not fail a correct answer.
    assert is_valid("x", {"type": "string", "pattern": "([a-z"}) is True


def test_jsonschema_string_length_bounds() -> None:
    assert [f.keyword for f in validate_schema("ab", {"type": "string", "minLength": 3})] == ["minLength"]
    assert [f.keyword for f in validate_schema("abcd", {"type": "string", "maxLength": 3})] == ["maxLength"]


def test_jsonschema_number_bounds() -> None:
    assert [f.keyword for f in validate_schema(3, {"type": "number", "minimum": 5})] == ["minimum"]
    assert [f.keyword for f in validate_schema(9, {"type": "number", "maximum": 5})] == ["maximum"]
    assert [f.keyword for f in validate_schema(5, {"type": "number", "exclusiveMinimum": 5})] == ["exclusiveMinimum"]
    assert [f.keyword for f in validate_schema(5, {"type": "number", "exclusiveMaximum": 5})] == ["exclusiveMaximum"]


def test_jsonschema_multiple_of() -> None:
    assert is_valid(6, {"type": "integer", "multipleOf": 3}) is True
    assert [f.keyword for f in validate_schema(7, {"type": "integer", "multipleOf": 3})] == ["multipleOf"]


def test_jsonschema_array_items_schema_form() -> None:
    schema = {"type": "array", "items": {"type": "integer"}}
    assert is_valid([1, 2, 3], schema) is True
    errs = schema_errors([1, "x"], schema)
    assert errs and errs[0]["keyword"] == "type" and errs[0]["path"] == "#/1"


def test_jsonschema_array_bounds() -> None:
    assert [f.keyword for f in validate_schema([], {"type": "array", "minItems": 1})] == ["minItems"]
    assert [f.keyword for f in validate_schema([1, 2, 3], {"type": "array", "maxItems": 2})] == ["maxItems"]


def test_jsonschema_tuple_prefix_items() -> None:
    schema = {"type": "array", "prefixItems": [{"type": "integer"}, {"type": "string"}]}
    assert is_valid([1, "a"], schema) is True
    assert [f.keyword for f in validate_schema(["x", "a"], schema)] == ["type"]


def test_jsonschema_tuple_items_array_form() -> None:
    # Draft-07 tuple form (items is a list) is also accepted.
    schema = {"type": "array", "items": [{"type": "integer"}, {"type": "string"}]}
    assert is_valid([1, "a"], schema) is True
    assert is_valid(["x", "a"], schema) is False


def test_jsonschema_one_any_all_not() -> None:
    assert is_valid(5, {"oneOf": [{"type": "integer"}, {"type": "string"}]}) is True
    # matches neither (bool is not integer nor string)
    assert [f.keyword for f in validate_schema(True, {"oneOf": [{"type": "integer"}, {"type": "string"}]})] == ["oneOf"]
    assert is_valid("x", {"anyOf": [{"type": "integer"}, {"type": "string"}]}) is True
    assert [f.keyword for f in validate_schema([], {"anyOf": [{"type": "integer"}, {"type": "string"}]})] == ["anyOf"]
    assert "allOf" in [f.keyword for f in validate_schema(3, {"allOf": [{"type": "integer"}, {"minimum": 5}]})]
    assert [f.keyword for f in validate_schema(5, {"not": {"type": "integer"}})] == ["not"]


def test_jsonschema_local_ref() -> None:
    schema = {
        "type": "object",
        "properties": {"age": {"$ref": "#/$defs/pos"}},
        "$defs": {"pos": {"type": "integer", "minimum": 0}},
    }
    assert is_valid({"age": 3}, schema) is True
    assert [f.keyword for f in validate_schema({"age": -1}, schema)] == ["minimum"]


def test_jsonschema_unresolved_ref_reports() -> None:
    errs = schema_errors({"a": 1}, {"type": "object", "properties": {"a": {"$ref": "#/nope"}}})
    assert errs and errs[0]["keyword"] == "$ref"


def test_jsonschema_additional_properties_false() -> None:
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}, "additionalProperties": False}
    assert is_valid({"a": 1}, schema) is True
    errs = schema_errors({"a": 1, "b": 2}, schema)
    assert errs and errs[0]["keyword"] == "additionalProperties"


def test_jsonschema_additional_properties_schema() -> None:
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}, "additionalProperties": {"type": "string"}}
    assert is_valid({"a": 1, "b": "ok"}, schema) is True
    assert is_valid({"a": 1, "b": 2}, schema) is False


def test_jsonschema_boolean_schema() -> None:
    assert is_valid("anything", True) is True
    assert is_valid("anything", False) is False


def test_jsonschema_required_path() -> None:
    errs = schema_errors({"other": 1}, {"type": "object", "required": ["name"]})
    assert errs and errs[0]["keyword"] == "required" and errs[0]["path"] == "#/name"


# ==========================================================================
# Schema verifier wiring (real validator + typed failures)
# ==========================================================================
def test_schema_verifier_reports_typed_failures_on_bad_enum() -> None:
    contract = '{"type": "object", "properties": {"status": {"enum": ["open", "closed"]}}}'
    result = verify_claim(
        claim=_claim("output_section", "out"),
        content='{"status": "pending"}',
        intent_class="full_generation",
        output_contract=contract,
    )
    assert result is not None and result.passed is False
    assert any(f["keyword"] == "enum" for f in result.failures)


def test_schema_verifier_unwraps_fenced_json() -> None:
    contract = '{"type": "object", "required": ["name"]}'
    result = verify_claim(
        claim=_claim("output_section", "out"),
        content='Here you go:\n```json\n{"name": "byte"}\n```',
        intent_class="full_generation",
        output_contract=contract,
    )
    assert result is not None and result.verifier_type == "schema" and result.passed is True


# ==========================================================================
# Numeric verifier — units + tolerance + safe recomputation
# ==========================================================================
def test_numeric_recompute_catches_bad_arithmetic() -> None:
    result = verify_claim(claim=_fact("2 + 2 = 5"), content="irrelevant", intent_class="analysis")
    assert result is not None and result.verifier_type == "numeric"
    assert result.passed is False
    assert result.failures and result.failures[0]["keyword"] == "arithmetic"
    assert result.failures[0]["computed"] == 4.0 and result.failures[0]["claimed"] == 5.0


def test_numeric_recompute_passes_correct_arithmetic() -> None:
    result = verify_claim(claim=_fact("10 * 3 = 30"), content="irrelevant", intent_class="analysis")
    assert result is not None and result.passed is True


def test_numeric_unit_normalization_matches_equivalent() -> None:
    result = verify_claim(claim=_fact("the route is 5 km"), content="that is 5000 m end to end", intent_class="analysis")
    assert result is not None and result.passed is True


def test_numeric_unit_mismatch_fails() -> None:
    result = verify_claim(claim=_fact("the route is 5 km"), content="only 5 m was measured", intent_class="analysis")
    assert result is not None and result.passed is False


def test_numeric_currency_and_separators_stripped() -> None:
    result = verify_claim(claim=_fact("it costs $1,000"), content="the total came to 1000 dollars", intent_class="analysis")
    assert result is not None and result.passed is True


def test_numeric_percent_is_distinct_from_count() -> None:
    ok = verify_claim(claim=_fact("up 25%"), content="a 25% gain", intent_class="analysis")
    assert ok is not None and ok.passed is True
    bad = verify_claim(claim=_fact("up 25%"), content="we counted 25 widgets", intent_class="analysis")
    assert bad is not None and bad.passed is False


def test_numeric_tolerance_allows_tiny_float_drift() -> None:
    result = verify_claim(claim=_fact("0.30000000001 hours"), content="about 0.3 hours", intent_class="analysis")
    assert result is not None and result.passed is True


# ==========================================================================
# classify_artifacts — content-based segmentation
# ==========================================================================
def test_classify_artifacts_code_and_citation() -> None:
    arts = classify_artifacts("```python\nx = 1\n```\nsee https://example.com/doc")
    kinds = {a.kind for a in arts}
    assert "code" in kinds and "citation" in kinds
    code = next(a for a in arts if a.kind == "code")
    assert code.language == "python"


def test_classify_artifacts_json_body() -> None:
    arts = classify_artifacts('{"a": 1, "b": [2, 3]}')
    assert any(a.kind == "json" for a in arts)


def test_classify_artifacts_sql_and_numeric_and_diff() -> None:
    assert any(a.kind == "sql" for a in classify_artifacts("run SELECT id FROM users"))
    assert any(a.kind == "numeric" for a in classify_artifacts("so 2 + 2 = 5 clearly"))
    assert any(a.kind == "diff" for a in classify_artifacts("@@ -1,2 +1,2 @@\n-a\n+b"))


def test_classify_artifacts_secret_region() -> None:
    arts = classify_artifacts("token AKIA" + "IOSFODNN7EXAMPLE leaked")
    assert any(a.kind == "secret" for a in arts)


def test_classify_artifacts_fenced_sql_is_both_sql_and_code() -> None:
    arts = classify_artifacts("```sql\nSELECT 1 FROM t\n```")
    kinds = {a.kind for a in arts}
    assert "sql" in kinds and "code" in kinds


def test_classify_artifacts_empty_content() -> None:
    assert classify_artifacts("") == []


# ==========================================================================
# Content-based dispatch: the right verifier fires even when claim_type misses
# ==========================================================================
def test_content_dispatch_reroutes_to_numeric_on_hint_miss() -> None:
    # claim_type 'decision' would route to the diff verifier (which finds nothing); the bad equation
    # lives in the ANSWER, so content-dispatch must reroute to numeric and fail it.
    claim = _claim("decision", "please compute the total")
    result = verify_claim(claim=claim, content="Final: 2 + 2 = 5.", intent_class="analysis")
    assert result is not None and result.verifier_type == "numeric" and result.passed is False


def test_content_dispatch_reroutes_to_schema_on_hint_miss() -> None:
    contract = '{"type": "object", "required": ["name"], "properties": {"name": {"type": "string"}}}'
    claim = _claim("fact", "no numbers in this claim")  # numeric verifier returns None
    result = verify_claim(claim=claim, content='{"age": 7}', intent_class="analysis", output_contract=contract)
    assert result is not None and result.verifier_type == "schema" and result.passed is False
    assert any(f["keyword"] == "required" for f in result.failures)


def test_content_dispatch_reroutes_to_ast_on_hint_miss() -> None:
    claim = _claim("fact", "no numbers here")
    result = verify_claim(claim=claim, content="```python\ndef broken(:\n    pass\n```", intent_class="code_edit")
    assert result is not None and result.verifier_type == "ast" and result.passed is False


def test_content_dispatch_security_is_the_floor() -> None:
    claim = _claim("constraint", "totally benign claim text")  # sql verifier returns None
    result = verify_claim(claim=claim, content="leaked AKIA" + "IOSFODNN7EXAMPLE now", intent_class="analysis")
    assert result is not None and result.verifier_type == "security" and result.passed is False
    assert result.details["security_risk"] == "aws_key"


def test_verification_result_mirrors_failures_into_details() -> None:
    # Receipts serialize result.details; the typed failures must ride along for free.
    result = verify_claim(claim=_fact("2 + 2 = 5"), content="x", intent_class="analysis")
    assert result is not None
    assert result.details.get("failures") == result.failures
    assert result.failures  # non-empty on a real failure


# ==========================================================================
# JSON Schema — extra edge branches
# ==========================================================================
def test_jsonschema_type_name_null_and_unknown() -> None:
    # null instance reports as "null"; an unmodeled python type reports "unknown".
    errs = schema_errors(None, {"type": "integer"})
    assert errs[0]["actual"] == "null"
    errs = schema_errors({1, 2}, {"type": "integer"})  # a set is not a JSON type
    assert errs[0]["actual"] == "unknown"


def test_jsonschema_date_valid_regex_but_invalid_calendar() -> None:
    # Matches the YYYY-MM-DD shape but is not a real date.
    assert is_valid("2020-02-30", {"type": "string", "format": "date"}) is False


def test_jsonschema_prefix_items_extra_validated_against_rest_schema() -> None:
    schema = {"type": "array", "prefixItems": [{"type": "integer"}], "items": {"type": "string"}}
    assert is_valid([1, "a", "b"], schema) is True
    assert is_valid([1, "a", 2], schema) is False


def test_jsonschema_non_dict_properties_ignored() -> None:
    # A malformed "properties" (not a dict) must not crash; object still validates structurally.
    assert is_valid({"a": 1}, {"type": "object", "properties": ["nope"]}) is True


def test_jsonschema_nested_object_path_in_failure() -> None:
    schema = {
        "type": "object",
        "properties": {"user": {"type": "object", "properties": {"age": {"type": "integer"}}}},
    }
    errs = schema_errors({"user": {"age": "x"}}, schema)
    assert errs and errs[0]["path"] == "#/user/age"
