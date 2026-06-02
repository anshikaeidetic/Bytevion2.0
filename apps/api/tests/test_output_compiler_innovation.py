"""Innovation-layer tests for the Byte Output Compiler.

Covers the B1 safe JSON compaction (never-worse), the B6/L6 intent-preservation fix,
the canonical JSON-Schema-2020-12 grammar IR, per-provider-family enforcement
selection, and the byte_verifier-delegated compliance verification + repair.

The central invariant under test is NEVER-WORSE: a valid answer is never corrupted or
degraded, malformed input is returned untouched, and a deterministic repair is kept
ONLY when the result then validates against the contract schema.
"""

from __future__ import annotations

import json

from byte_output_compiler.engine import (
    ByteOutputContract,
    compile_output_contract,
    compile_output_grammar,
    expand_compiled_output,
    output_compiler_metrics,
    repair,
    select_enforcement,
    verify_contract_compliance,
)


def _messages(user_text: str) -> list[dict]:
    return [{"role": "user", "content": user_text}]


def _json_contract(*, schema: dict | None = None) -> ByteOutputContract:
    return ByteOutputContract(
        intent_class="structured_output",
        contract_text="Output the structured data only.",
        estimated_savings_pct=0.25,
        status="compiled",
        json_compact=True,
        schema=schema,
    )


# ---------------------------------------------------------------------------
# B1 - SAFE JSON compaction (P0 never-worse).
# ---------------------------------------------------------------------------
def test_compaction_preserves_string_contents_with_comma() -> None:
    # The exact historical corruption case: the old whitespace regex stripped the
    # space after the comma INSIDE the string value. Parse -> re-emit must preserve
    # the value byte-for-byte while still removing the insignificant whitespace
    # between the key and the value.
    contract = _json_contract()
    out, info = expand_compiled_output('{"note": "a, b"}', contract)
    assert out == '{"note":"a, b"}'
    assert json.loads(out)["note"] == "a, b"
    assert info["json_compacted"] is True


def test_compaction_preserves_colons_braces_brackets_inside_strings() -> None:
    contract = _json_contract()
    payload = '{ "url": "http://x/y", "expr": "{a: [b, c]}", "ratio": "1 : 2" }'
    out, _ = expand_compiled_output(payload, contract)
    reparsed = json.loads(out)
    assert reparsed["url"] == "http://x/y"
    assert reparsed["expr"] == "{a: [b, c]}"
    assert reparsed["ratio"] == "1 : 2"


def test_compaction_minifies_valid_json() -> None:
    contract = _json_contract()
    payload = '{\n  "a": 1,\n  "b": [1, 2, 3],\n  "c": {"d": true}\n}'
    out, info = expand_compiled_output(payload, contract)
    assert out == '{"a":1,"b":[1,2,3],"c":{"d":true}}'
    assert info["chars_after"] < info["chars_before"]
    assert info["tokens_saved"] >= 0


def test_compaction_returns_malformed_input_unchanged() -> None:
    contract = _json_contract()
    malformed = '{"a": 1, "b": '  # truncated / invalid
    out, info = expand_compiled_output(malformed, contract)
    assert out == malformed
    assert info["status"] == "json_not_parsed"
    assert info["json_compacted"] is False
    assert info["tokens_saved"] == 0


def test_compaction_returns_non_json_prose_unchanged() -> None:
    # A json_compact contract must NEVER feed a non-JSON body to the prose strippers
    # (which would corrupt it). Non-JSON content is returned exactly as received.
    contract = _json_contract()
    prose = "Sure! Here is the answer. It's worth noting this matters.\n\nIn summary, done."
    out, info = expand_compiled_output(prose, contract)
    assert out == prose
    assert info["status"] == "json_not_parsed"


def test_compaction_preserves_unicode_in_strings() -> None:
    contract = _json_contract()
    out, _ = expand_compiled_output('{"text": "café ñandú 数据", "n": 1}', contract)
    assert json.loads(out)["text"] == "café ñandú 数据"


def test_non_json_intent_still_strips_prose_under_guard() -> None:
    # A non-json_compact contract keeps the existing preamble/trailing strips.
    contract = ByteOutputContract(
        intent_class="explanation",
        contract_text="Answer directly.",
        estimated_savings_pct=0.2,
        status="compiled",
        json_compact=False,
        strip_preamble=True,
        strip_trailing=False,
        strip_hedging=False,
    )
    out, _ = expand_compiled_output("Sure! The deploy runs in two ordered steps to keep it safe.", contract)
    assert not out.startswith("Sure!")
    assert "two ordered steps" in out


# ---------------------------------------------------------------------------
# B6/L6 - stop overwriting the intent.
# ---------------------------------------------------------------------------
def test_intent_not_overwritten_by_response_format() -> None:
    contract = compile_output_contract(
        messages=_messages("Explain the algorithm"),
        intent_class="explanation",
        preset="balanced",
        has_response_format=True,
        context_kind="chat",
    )
    assert contract.intent_class == "explanation"
    assert contract.has_response_format is True
    # The structured-output guidance text is still injected even though the intent
    # is preserved.
    assert "data only" in contract.contract_text.lower()
    assert contract.json_compact is True


def test_code_edit_intent_preserved_with_response_format() -> None:
    contract = compile_output_contract(
        messages=_messages("Refactor this function"),
        intent_class="code_edit",
        preset="balanced",
        has_response_format=True,
        context_kind="code",
    )
    assert contract.intent_class == "code_edit"
    assert contract.has_response_format is True


def test_intent_without_response_format_unchanged() -> None:
    contract = compile_output_contract(
        messages=_messages("Summarize the analysis"),
        intent_class="analysis",
        preset="balanced",
        has_response_format=False,
        context_kind="chat",
    )
    assert contract.intent_class == "analysis"
    assert contract.has_response_format is False


def test_json_output_disables_trailing_stop_truncation() -> None:
    # Never-worse: with JSON expected we must not arm a stop sequence that could cut a
    # value mid-string, even though the real intent is now (e.g.) "explanation".
    contract = compile_output_contract(
        messages=_messages("List the items"),
        intent_class="explanation",
        preset="balanced",
        has_response_format=True,
        context_kind="chat",
    )
    assert contract.strip_trailing is False


def test_metrics_expose_new_fields() -> None:
    contract = compile_output_contract(
        messages=_messages("Explain"),
        intent_class="explanation",
        preset="balanced",
        has_response_format=True,
        context_kind="chat",
    )
    metrics = output_compiler_metrics(contract, {"status": "pending"})
    assert metrics["intent_class"] == "explanation"
    assert metrics["has_response_format"] is True
    assert metrics["enforcement"] == "prompt"
    assert metrics["schema_present"] is False


# ---------------------------------------------------------------------------
# compile_output_grammar - canonical JSON-Schema-2020-12 IR.
# ---------------------------------------------------------------------------
def _contract(intent: str = "structured_output") -> ByteOutputContract:
    return ByteOutputContract(
        intent_class=intent,
        contract_text="x",
        estimated_savings_pct=0.2,
        status="compiled",
    )


def test_grammar_default_carries_2020_12_dialect() -> None:
    schema = compile_output_grammar(_contract())
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert schema["type"] == "object"


def test_grammar_derives_from_caller_response_format() -> None:
    rf = {
        "type": "json_schema",
        "json_schema": {
            "name": "result",
            "schema": {
                "type": "object",
                "properties": {"count": {"type": "integer"}},
                "required": ["count"],
            },
        },
    }
    schema = compile_output_grammar(_contract(), caller_response_format=rf)
    assert schema["properties"] == {"count": {"type": "integer"}}
    assert schema["required"] == ["count"]
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"


def test_grammar_derives_from_single_tool_parameters() -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "extract",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]
    schema = compile_output_grammar(_contract(), tools=tools)
    assert schema["properties"] == {"city": {"type": "string"}}


def test_grammar_intent_default_for_classification() -> None:
    schema = compile_output_grammar(_contract("classification"))
    assert schema["type"] == "object"
    assert "label" in schema.get("properties", {})


def test_grammar_response_format_wins_over_tools() -> None:
    rf = {"type": "json_schema", "json_schema": {"schema": {"type": "object", "properties": {"a": {"type": "string"}}}}}
    tools = [{"function": {"name": "t", "parameters": {"type": "object", "properties": {"b": {"type": "string"}}}}}]
    schema = compile_output_grammar(_contract(), caller_response_format=rf, tools=tools)
    assert schema["properties"] == {"a": {"type": "string"}}


def test_grammar_is_pure_does_not_mutate_inputs() -> None:
    inner = {"type": "object", "properties": {"a": {"type": "string"}}}
    rf = {"type": "json_schema", "json_schema": {"schema": inner}}
    compile_output_grammar(_contract(), caller_response_format=rf)
    assert "$schema" not in inner  # the caller's schema object is left untouched


def test_grammar_validates_as_a_real_schema_dialect() -> None:
    # The produced default schema is itself a usable Draft-2020-12 schema: validating
    # a conforming instance through byte_verifier yields zero failures.
    from byte_verifier.jsonschema import validate_schema

    schema = compile_output_grammar(_contract("classification"))
    assert validate_schema({"label": "spam"}, schema) == []
    assert validate_schema({"label": 5}, schema)  # wrong type -> a failure


# ---------------------------------------------------------------------------
# select_enforcement - per provider family.
# ---------------------------------------------------------------------------
_SCHEMA = {"type": "object", "properties": {"x": {"type": "integer"}}}


def test_enforcement_openai_strict() -> None:
    cap = {"family": "compatible", "supports_json_schema_strict": True, "supports_json_object": True}
    assert select_enforcement(cap, _SCHEMA) == "openai_strict"


def test_enforcement_json_object_when_no_strict() -> None:
    cap = {"family": "compatible", "supports_json_schema_strict": False, "supports_json_object": True}
    assert select_enforcement(cap, _SCHEMA) == "json_object"


def test_enforcement_anthropic_tool_for_messages_family() -> None:
    assert select_enforcement({"family": "messages"}, _SCHEMA) == "anthropic_tool"


def test_enforcement_gemini_schema_for_generative_family() -> None:
    cap = {"family": "generative", "supports_structured_output": True}
    assert select_enforcement(cap, _SCHEMA) == "gemini_schema"


def test_enforcement_prompt_when_no_schema() -> None:
    # Never-worse: no schema -> today's instruction-only behavior.
    cap = {"family": "compatible", "supports_json_schema_strict": True}
    assert select_enforcement(cap, None) == "prompt"
    assert select_enforcement(cap, {}) == "prompt"


def test_enforcement_prompt_when_no_capability() -> None:
    assert select_enforcement({}, _SCHEMA) == "prompt"
    assert select_enforcement({"family": ""}, _SCHEMA) == "prompt"


def test_enforcement_prompt_for_compatible_without_any_json_support() -> None:
    cap = {"family": "compatible", "supports_json_schema_strict": False, "supports_json_object": False}
    assert select_enforcement(cap, _SCHEMA) == "prompt"


def test_enforcement_prompt_for_reasoning_family() -> None:
    # The reasoning family has no reliable schema channel -> prompt (never-worse).
    cap = {"family": "reasoning", "supports_json_object": True}
    assert select_enforcement(cap, _SCHEMA) == "prompt"


def test_enforcement_gemini_falls_back_to_prompt_without_structured_support() -> None:
    assert select_enforcement({"family": "generative"}, _SCHEMA) == "prompt"


# ---------------------------------------------------------------------------
# verify_contract_compliance - pass / fail (delegating to byte_verifier).
# ---------------------------------------------------------------------------
_STRICT_SCHEMA = {
    "type": "object",
    "properties": {"x": {"type": "integer"}},
    "required": ["x"],
    "additionalProperties": False,
}


def _schema_contract(schema: dict | None) -> ByteOutputContract:
    return ByteOutputContract(
        intent_class="structured_output",
        contract_text="x",
        estimated_savings_pct=0.2,
        status="compiled",
        schema=schema,
    )


def test_verify_pass_on_conforming_json() -> None:
    result = verify_contract_compliance('{"x": 7}', _schema_contract(_STRICT_SCHEMA))
    assert result == {"valid_json": True, "contract_compliant": True, "failures": []}


def test_verify_fail_on_non_conforming_json() -> None:
    result = verify_contract_compliance('{"x": "seven"}', _schema_contract(_STRICT_SCHEMA))
    assert result["valid_json"] is True
    assert result["contract_compliant"] is False
    assert any(f["keyword"] == "type" for f in result["failures"])


def test_verify_fail_on_missing_required() -> None:
    result = verify_contract_compliance('{"y": 1}', _schema_contract(_STRICT_SCHEMA))
    assert result["contract_compliant"] is False
    assert any(f["keyword"] in {"required", "additionalProperties"} for f in result["failures"])


def test_verify_invalid_json_reports_parse_failure() -> None:
    result = verify_contract_compliance('{"x": 1,}', _schema_contract(_STRICT_SCHEMA))
    assert result["valid_json"] is False
    assert result["contract_compliant"] is False
    assert result["failures"][0]["keyword"] == "parse"


def test_verify_unwraps_json_fence() -> None:
    result = verify_contract_compliance('```json\n{"x": 3}\n```', _schema_contract(_STRICT_SCHEMA))
    assert result["contract_compliant"] is True


def test_verify_vacuous_pass_without_schema() -> None:
    # No schema -> nothing to enforce -> compliant by construction.
    result = verify_contract_compliance("anything at all", _schema_contract(None))
    assert result == {"valid_json": True, "contract_compliant": True, "failures": []}


# ---------------------------------------------------------------------------
# repair - kept ONLY if it then validates (never-worse).
# ---------------------------------------------------------------------------
def test_repair_fixes_trailing_comma_and_validates() -> None:
    text, info = repair('{"x": 1,}', _schema_contract(_STRICT_SCHEMA))
    assert info["repaired"] is True
    assert json.loads(text) == {"x": 1}
    assert verify_contract_compliance(text, _schema_contract(_STRICT_SCHEMA))["contract_compliant"]


def test_repair_unwraps_fence_and_validates() -> None:
    text, info = repair('```json\n{"x": 2,}\n```', _schema_contract(_STRICT_SCHEMA))
    assert info["repaired"] is True
    assert json.loads(text) == {"x": 2}


def test_repair_kept_only_if_valid_discards_unrepairable() -> None:
    # A type mismatch is NOT deterministically repairable (we never fabricate a value).
    # The repair ladder finds no safe fix, so the original is returned unchanged.
    original = '{"x": "not_an_int"}'
    text, info = repair(original, _schema_contract(_STRICT_SCHEMA))
    assert text == original
    assert info["repaired"] is False


def test_repair_does_not_touch_already_compliant() -> None:
    original = '{"x": 9}'
    text, info = repair(original, _schema_contract(_STRICT_SCHEMA))
    assert text == original
    assert info["repaired"] is False
    assert info["status"] == "already_compliant"


def test_repair_skipped_without_schema() -> None:
    text, info = repair("free-form text", _schema_contract(None))
    assert text == "free-form text"
    assert info["repaired"] is False
    assert info["status"] == "skipped_no_schema"


def test_repair_rejects_a_repair_that_still_fails_schema() -> None:
    # A body that is fence-wrapped + missing a required field: unwrapping the fence
    # makes it parse, but it still violates the schema, so the repair is rejected and
    # the ORIGINAL is preserved (never-worse).
    original = '```json\n{"y": 1,}\n```'
    text, info = repair(original, _schema_contract(_STRICT_SCHEMA))
    assert text == original
    assert info["repaired"] is False
    assert info["status"] in {"repair_rejected", "no_safe_repair"}


# ---------------------------------------------------------------------------
# Cross-cutting never-worse invariants.
# ---------------------------------------------------------------------------
def test_reliability_first_disables_everything() -> None:
    contract = compile_output_contract(
        messages=_messages("Return JSON"),
        intent_class="structured_output",
        preset="reliability_first",
        has_response_format=True,
        context_kind="chat",
    )
    assert contract.status == "disabled_preset"
    assert contract.enforcement == "prompt"
    assert contract.schema is None
    # Expansion is a no-op for a disabled contract, even on JSON-looking content.
    out, info = expand_compiled_output('{"a": 1}', contract)
    assert out == '{"a": 1}'
    assert info["status"] == "skipped"


def test_disabled_contract_select_enforcement_stays_prompt() -> None:
    contract = compile_output_contract(
        messages=_messages("Return JSON"),
        intent_class="structured_output",
        preset="reliability_first",
        has_response_format=True,
        context_kind="chat",
    )
    cap = {"family": "compatible", "supports_json_schema_strict": True}
    # A disabled contract never carries a schema, so enforcement resolves to prompt.
    assert select_enforcement(cap, contract.schema) == "prompt"


def test_compaction_never_enlarges_output() -> None:
    contract = _json_contract()
    payload = '{"already":"compact"}'
    out, info = expand_compiled_output(payload, contract)
    assert len(out) <= len(payload)
    assert info["tokens_saved"] >= 0
