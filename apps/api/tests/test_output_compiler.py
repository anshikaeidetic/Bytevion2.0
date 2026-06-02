from __future__ import annotations

from byte_output_compiler.engine import (
    ByteOutputContract,
    _strip_preamble,
    compile_output_contract,
    expand_compiled_output,
    inject_output_contract,
    output_compiler_metrics,
)


def test_strip_preamble_only_strips_leading_not_midtext() -> None:
    # A genuine leading preamble is removed.
    assert _strip_preamble("Sure! The answer is 42 and it matters here.") == "The answer is 42 and it matters here."
    # A preamble phrase that merely starts a mid-response line must be left intact —
    # re.MULTILINE previously let ^ match mid-text and corrupted the answer.
    body = "The deploy runs in two ordered steps to stay safe.\nSure, then it restarts the service."
    assert _strip_preamble(body) == body


def _messages(user_text: str) -> list[dict]:
    return [{"role": "user", "content": user_text}]


def _messages_with_system(system_text: str, user_text: str) -> list[dict]:
    return [
        {"role": "system", "content": system_text},
        {"role": "user", "content": user_text},
    ]


def test_compile_code_edit_contract() -> None:
    contract = compile_output_contract(
        messages=_messages("Fix the bug in this function"),
        intent_class="code_edit",
        preset="balanced",
        has_response_format=False,
        context_kind="code",
    )
    assert contract.intent_class == "code_edit"
    assert contract.status == "compiled"
    assert "changed code" in contract.contract_text.lower()
    assert contract.estimated_savings_pct > 0.30


def test_compile_code_example_contract() -> None:
    contract = compile_output_contract(
        messages=_messages("Show me how to use asyncio"),
        intent_class="code_example",
        preset="balanced",
        has_response_format=False,
        context_kind="code",
    )
    assert contract.status == "compiled"
    assert "preamble" in contract.contract_text.lower()
    assert contract.estimated_savings_pct >= 0.25


def test_compile_short_answer_contract() -> None:
    contract = compile_output_contract(
        messages=_messages("What is Python?"),
        intent_class="short_answer",
        preset="balanced",
        has_response_format=False,
        context_kind="chat",
    )
    assert contract.status == "compiled"
    assert "one sentence" in contract.contract_text.lower()


def test_compile_explanation_contract() -> None:
    contract = compile_output_contract(
        messages=_messages("Explain dependency injection"),
        intent_class="explanation",
        preset="balanced",
        has_response_format=False,
        context_kind="chat",
    )
    assert contract.status == "compiled"
    assert contract.estimated_savings_pct >= 0.15


def test_compile_analysis_contract() -> None:
    contract = compile_output_contract(
        messages=_messages("Analyze the performance of this algorithm"),
        intent_class="analysis",
        preset="balanced",
        has_response_format=False,
        context_kind="chat",
    )
    assert contract.status == "compiled"
    assert "conclusion" in contract.contract_text.lower()


def test_compile_conversation_contract() -> None:
    contract = compile_output_contract(
        messages=_messages("How should I approach this?"),
        intent_class="conversation",
        preset="balanced",
        has_response_format=False,
        context_kind="chat",
    )
    assert contract.status == "compiled"


def test_compile_full_generation_protected() -> None:
    contract = compile_output_contract(
        messages=_messages("Generate the complete file verbatim"),
        intent_class="full_generation",
        preset="balanced",
        has_response_format=False,
        context_kind="code",
    )
    assert contract.status == "preserved_artifact"
    assert contract.contract_text == ""
    assert contract.estimated_savings_pct == 0.0


def test_compile_full_generation_not_protected() -> None:
    contract = compile_output_contract(
        messages=_messages("Generate a poem about cats"),
        intent_class="full_generation",
        preset="balanced",
        has_response_format=False,
        context_kind="chat",
    )
    assert contract.status in {"compiled", "skipped"}


def test_compile_disabled_for_reliability_preset() -> None:
    contract = compile_output_contract(
        messages=_messages("Fix the bug"),
        intent_class="code_edit",
        preset="reliability_first",
        has_response_format=False,
        context_kind="code",
    )
    assert contract.status == "disabled_preset"


def test_compile_structured_output_with_response_format() -> None:
    contract = compile_output_contract(
        messages=_messages("List the items"),
        intent_class="explanation",
        preset="balanced",
        has_response_format=True,
        context_kind="chat",
    )
    # B6/L6 fix: a response_format no longer overwrites the real intent. The intent
    # is preserved and the response_format presence is tracked separately, while the
    # structured-output guidance text is still injected.
    assert contract.intent_class == "explanation"
    assert contract.has_response_format is True
    assert "data only" in contract.contract_text.lower()


def test_compile_json_compact_detection() -> None:
    contract = compile_output_contract(
        messages=_messages("Return the result as JSON"),
        intent_class="explanation",
        preset="balanced",
        has_response_format=False,
        context_kind="chat",
    )
    assert contract.json_compact is True


def test_compile_max_savings_preset_boosts_savings() -> None:
    balanced = compile_output_contract(
        messages=_messages("Fix the bug"),
        intent_class="code_edit",
        preset="balanced",
        has_response_format=False,
        context_kind="code",
    )
    max_savings = compile_output_contract(
        messages=_messages("Fix the bug"),
        intent_class="code_edit",
        preset="max_savings",
        has_response_format=False,
        context_kind="code",
    )
    assert max_savings.estimated_savings_pct >= balanced.estimated_savings_pct


def test_inject_appends_to_existing_system() -> None:
    messages = _messages_with_system("You are helpful.", "Fix this code")
    contract = compile_output_contract(
        messages=messages,
        intent_class="code_edit",
        preset="balanced",
        has_response_format=False,
        context_kind="code",
    )
    result = inject_output_contract(messages, contract)
    assert len(result) == 2
    assert "[Output format]" in result[0]["content"]
    assert "You are helpful." in result[0]["content"]


def test_inject_creates_system_when_missing() -> None:
    messages = _messages("Fix this code")
    contract = compile_output_contract(
        messages=messages,
        intent_class="code_edit",
        preset="balanced",
        has_response_format=False,
        context_kind="code",
    )
    result = inject_output_contract(messages, contract)
    assert result[0]["role"] == "system"
    assert "[Output format]" in result[0]["content"]


def test_inject_skipped_when_disabled() -> None:
    messages = _messages("Fix this code")
    contract = ByteOutputContract(
        intent_class="code_edit",
        contract_text="",
        estimated_savings_pct=0.0,
        status="disabled_preset",
    )
    result = inject_output_contract(messages, contract)
    assert result == messages


def test_expand_strips_preamble() -> None:
    contract = ByteOutputContract(
        intent_class="code_edit",
        contract_text="test",
        estimated_savings_pct=0.3,
        status="compiled",
        strip_preamble=True,
        strip_trailing=False,
        strip_hedging=False,
    )
    content = "Sure! Here is the fixed code:\n```python\ndef fixed():\n    pass\n```"
    expanded, info = expand_compiled_output(content, contract)
    assert not expanded.startswith("Sure!")
    assert "```python" in expanded


def test_expand_strips_trailing_summary() -> None:
    contract = ByteOutputContract(
        intent_class="explanation",
        contract_text="test",
        estimated_savings_pct=0.2,
        status="compiled",
        strip_preamble=False,
        strip_trailing=True,
        strip_hedging=False,
    )
    content = "The answer is 42. This works because of quantum mechanics. The underlying principle involves wave-particle duality and the observer effect. When we consider the full implications, the measurement problem becomes apparent and the solution follows from first principles of quantum field theory.\n\nIn summary, the answer is 42."
    expanded, info = expand_compiled_output(content, contract)
    assert "In summary" not in expanded


def test_expand_strips_hedging() -> None:
    contract = ByteOutputContract(
        intent_class="analysis",
        contract_text="test",
        estimated_savings_pct=0.2,
        status="compiled",
        strip_preamble=False,
        strip_trailing=False,
        strip_hedging=True,
    )
    content = "The result is clear. It's worth noting that we should also consider X."
    expanded, info = expand_compiled_output(content, contract)
    assert "worth noting" not in expanded


def test_expand_preserves_code_blocks_from_hedging() -> None:
    contract = ByteOutputContract(
        intent_class="code_edit",
        contract_text="test",
        estimated_savings_pct=0.3,
        status="compiled",
        strip_preamble=False,
        strip_trailing=False,
        strip_hedging=True,
    )
    content = "Result:\n```python\n# It's worth noting this is important\ndef example():\n    pass\n```"
    expanded, info = expand_compiled_output(content, contract)
    assert "def example():" in expanded


def test_expand_skipped_when_disabled() -> None:
    contract = ByteOutputContract(
        intent_class="code_edit",
        contract_text="",
        estimated_savings_pct=0.0,
        status="disabled_preset",
    )
    content = "Sure! Here is the answer."
    expanded, info = expand_compiled_output(content, contract)
    assert expanded == content
    assert info["status"] == "skipped"


def test_expand_empty_content() -> None:
    contract = ByteOutputContract(
        intent_class="code_edit",
        contract_text="test",
        estimated_savings_pct=0.3,
        status="compiled",
    )
    expanded, info = expand_compiled_output("", contract)
    assert expanded == ""
    assert info["status"] == "skipped"


def test_metrics_structure() -> None:
    contract = ByteOutputContract(
        intent_class="code_edit",
        contract_text="test",
        estimated_savings_pct=0.3,
        status="compiled",
        json_compact=False,
    )
    expansion = {"status": "expanded", "tokens_saved": 15}
    metrics = output_compiler_metrics(contract, expansion)
    assert metrics["status"] == "compiled"
    assert metrics["intent_class"] == "code_edit"
    assert metrics["estimated_savings_pct"] == 0.3
    assert metrics["contract_injected"] is True
    assert metrics["expansion_status"] == "expanded"
    assert metrics["tokens_saved"] == 15


def test_code_context_appends_code_instructions() -> None:
    contract = compile_output_contract(
        messages=_messages("Explain this algorithm"),
        intent_class="explanation",
        preset="balanced",
        has_response_format=False,
        context_kind="code",
    )
    assert "modified sections" in contract.contract_text.lower()
