from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

_PREAMBLE_PATTERNS: re.Pattern[str] = re.compile(
    r"^(?:Sure[!,.]|Of course[!,.]|Certainly[!,.]|Absolutely[!,.]|Great question[!,.]|"
    r"I'd be happy to|I can help|Let me help|Here(?:'s| is) (?:the|a|an|my)|"
    r"I understand|Thank you for|Good question|No problem)\s*",
    re.IGNORECASE | re.MULTILINE,
)

_TRAILING_SUMMARY_PATTERNS: re.Pattern[str] = re.compile(
    r"(?:\n\n|^)(?:In (?:summary|conclusion)|To (?:summarize|sum up|recap)|"
    r"Overall[,.]|In short[,.]|The key takeaway|To wrap up|"
    r"(?:Let me know|Feel free|Don't hesitate) if (?:you (?:have|need)|there))"
    r".*$",
    re.IGNORECASE | re.DOTALL,
)

_HEDGING_PATTERNS: re.Pattern[str] = re.compile(
    r"(?:It(?:'s| is) (?:worth noting|important to note|worth mentioning)|"
    r"(?:Please )?(?:note|keep in mind|bear in mind) that|"
    r"It(?:'s| is) also (?:worth|important)|However, it(?:'s| is) important|"
    r"That (?:being )?said[,.]|Having said that[,.])\s*",
    re.IGNORECASE,
)

_CODE_FENCE_RE: re.Pattern[str] = re.compile(r"```[\s\S]*?```", re.MULTILINE)

_JSON_WHITESPACE_RE: re.Pattern[str] = re.compile(r'(?<=[:,\[{])\s+|\s+(?=[}\]:])')

_INTENT_CONTRACTS: dict[str, str] = {
    "code_edit": (
        "Output ONLY the changed code. No explanations before or after the code block. "
        "No 'Here is the updated code' preamble. No summary of changes after the code. "
        "If showing a partial file, include only the modified function or block with "
        "enough context lines to locate it."
    ),
    "code_example": (
        "Output the code directly. No preamble, no trailing explanation. "
        "Minimal inline comments only where logic is non-obvious."
    ),
    "short_answer": (
        "Answer in one sentence. No preamble, no caveats, no elaboration, "
        "no trailing offer to help further."
    ),
    "explanation": (
        "Answer directly. No preamble ('Sure, I can help'). No trailing summary. "
        "No 'Let me know if you have questions.' Use dense prose over bullet lists "
        "when the content is sequential."
    ),
    "analysis": (
        "Lead with the conclusion. Support with evidence. No preamble. "
        "No hedging phrases ('It is worth noting'). No trailing summary or recap."
    ),
    "conversation": (
        "Be direct. Skip acknowledgments, pleasantries, and offers for further help."
    ),
    "structured_output": (
        "Output the structured data only. No surrounding prose. "
        "No markdown wrapping around JSON output."
    ),
}

_CONTRACT_SAVINGS_ESTIMATE: dict[str, float] = {
    "code_edit": 0.40,
    "code_example": 0.30,
    "short_answer": 0.35,
    "explanation": 0.20,
    "analysis": 0.20,
    "conversation": 0.15,
    "structured_output": 0.25,
    "full_generation": 0.0,
    "other": 0.10,
}


@dataclass(frozen=True)
class ByteOutputContract:
    intent_class: str
    contract_text: str
    estimated_savings_pct: float
    status: str
    json_compact: bool = False
    strip_preamble: bool = True
    strip_trailing: bool = True
    strip_hedging: bool = True


def compile_output_contract(
    *,
    messages: list[dict[str, Any]],
    intent_class: str,
    preset: str,
    has_response_format: bool,
    context_kind: str,
) -> ByteOutputContract:
    if preset == "reliability_first":
        return ByteOutputContract(
            intent_class=intent_class,
            contract_text="",
            estimated_savings_pct=0.0,
            status="disabled_preset",
        )

    if intent_class == "full_generation":
        prompt = _combined_text(messages)
        if _is_protected_generation(prompt):
            return ByteOutputContract(
                intent_class=intent_class,
                contract_text="",
                estimated_savings_pct=0.0,
                status="preserved_artifact",
            )

    effective_intent = "structured_output" if has_response_format else intent_class
    contract_text = _INTENT_CONTRACTS.get(effective_intent, "")

    if not contract_text and intent_class not in {"full_generation"}:
        contract_text = (
            "Be direct and concise. No preamble, no trailing summary, "
            "no offers for further help."
        )

    json_compact = has_response_format or _expects_json(messages)
    if json_compact and "structured" not in contract_text.lower():
        contract_text += " Minimize whitespace in JSON output."

    if context_kind == "code" and effective_intent not in {"code_edit", "code_example"}:
        contract_text += " For code output: omit unchanged code, show only modified sections."

    savings = _CONTRACT_SAVINGS_ESTIMATE.get(effective_intent, 0.10)
    if preset == "max_savings":
        savings = min(0.55, savings * 1.3)
    elif preset == "lowest_latency":
        savings = min(0.50, savings * 1.2)

    status = "compiled" if contract_text else "skipped"
    return ByteOutputContract(
        intent_class=effective_intent,
        contract_text=contract_text.strip(),
        estimated_savings_pct=round(savings, 4),
        status=status,
        json_compact=json_compact,
        strip_preamble=effective_intent != "full_generation",
        strip_trailing=effective_intent not in {"full_generation", "creative"},
        strip_hedging=preset in {"max_savings", "lowest_latency", "balanced"},
    )


def inject_output_contract(
    messages: list[dict[str, Any]],
    contract: ByteOutputContract,
) -> list[dict[str, Any]]:
    if contract.status in {"disabled_preset", "preserved_artifact", "skipped"} or not contract.contract_text:
        return messages

    injection = f"[Output format] {contract.contract_text}"

    result: list[dict[str, Any]] = []
    injected = False
    for message in messages:
        if not injected and str(message.get("role") or "") == "system":
            existing = _message_text(message)
            result.append({**message, "content": f"{existing}\n\n{injection}"})
            injected = True
        else:
            result.append(message)

    if not injected:
        result.insert(0, {"role": "system", "content": injection})

    return result


# Conservative stop sequences per intent. Each must be a string that, if it
# appears in the wild, indicates the model is about to add throat-clearing /
# trailing summary / "let me know if you have questions" filler. Capped to a
# small set so we never exhaust a provider's max-stop-sequence quota
# (OpenAI 4, Anthropic 4, Gemini 5).
_STOP_SEQUENCES_BY_INTENT: dict[str, tuple[str, ...]] = {
    "short_answer": ("\n\nWould you like", "\n\nLet me know if"),
    "explanation": ("\n\nWould you like", "\n\nLet me know if"),
    "structured_output": (),  # JSON content can be arbitrary -- never truncate.
    "code_edit": (),
    "code_example": (),
    "creative": (),
    "full_generation": (),
}


def derive_stop_sequences(contract: ByteOutputContract) -> list[str]:
    """Return a small list of safe server-side stop sequences for this contract.
    Returns [] when stripping is disabled or the intent is unsafe to truncate."""
    if contract.status in {"disabled_preset", "preserved_artifact", "skipped"}:
        return []
    if not contract.strip_trailing:
        return []
    return list(_STOP_SEQUENCES_BY_INTENT.get(contract.intent_class, ()))


def expand_compiled_output(
    content: str,
    contract: ByteOutputContract,
) -> tuple[str, dict[str, Any]]:
    if contract.status in {"disabled_preset", "preserved_artifact", "skipped"} or not content:
        return content, {"status": "skipped", "tokens_saved": 0}

    original_len = len(content)
    expanded = content

    if contract.strip_preamble:
        expanded = _strip_preamble(expanded)

    if contract.strip_trailing:
        expanded = _strip_trailing_summary(expanded)

    if contract.strip_hedging:
        code_blocks = list(_CODE_FENCE_RE.finditer(expanded))
        expanded = _strip_hedging_outside_code(expanded, code_blocks) if code_blocks else _HEDGING_PATTERNS.sub("", expanded)

    expanded = _normalize_whitespace(expanded)
    chars_saved = max(0, original_len - len(expanded))
    tokens_saved = max(0, chars_saved // 4)

    return expanded.strip(), {
        "status": "expanded" if tokens_saved > 0 else "no_change",
        "tokens_saved": tokens_saved,
        "chars_before": original_len,
        "chars_after": len(expanded.strip()),
        "preamble_stripped": contract.strip_preamble,
        "trailing_stripped": contract.strip_trailing,
        "hedging_stripped": contract.strip_hedging,
    }


def output_compiler_metrics(contract: ByteOutputContract, expansion: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": contract.status,
        "intent_class": contract.intent_class,
        "estimated_savings_pct": contract.estimated_savings_pct,
        "contract_injected": contract.status == "compiled",
        "json_compact": contract.json_compact,
        "expansion_status": str(expansion.get("status") or "pending"),
        "tokens_saved": int(expansion.get("tokens_saved") or 0),
    }


def _strip_preamble(text: str) -> str:
    stripped = _PREAMBLE_PATTERNS.sub("", text, count=1).lstrip()
    if len(stripped) > len(text) * 0.5:
        return stripped
    return text


def _strip_trailing_summary(text: str) -> str:
    match = _TRAILING_SUMMARY_PATTERNS.search(text)
    if match and match.start() > len(text) * 0.6:
        candidate = text[:match.start()].rstrip()
        if len(candidate) > len(text) * 0.5:
            return candidate
    return text


def _strip_hedging_outside_code(text: str, code_blocks: list[re.Match[str]]) -> str:
    parts: list[str] = []
    last_end = 0
    for block in code_blocks:
        before = text[last_end:block.start()]
        cleaned = _HEDGING_PATTERNS.sub("", before)
        parts.append(cleaned)
        parts.append(block.group())
        last_end = block.end()

    after = text[last_end:]
    parts.append(_HEDGING_PATTERNS.sub("", after))
    return "".join(parts)


def _normalize_whitespace(text: str) -> str:
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    return text


def _combined_text(messages: list[dict[str, Any]]) -> str:
    return " ".join(_message_text(m) for m in messages if _message_text(m).strip())


def _message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(item.get("text") or "") for item in content if isinstance(item, dict))
    return str(content or "")


def _is_protected_generation(prompt: str) -> bool:
    lowered = prompt.lower()
    return any(term in lowered for term in (
        "complete file", "full code", "entire code", "do not shorten",
        "verbatim", "word for word", "exact copy", "do not modify",
        "do not change the format",
    ))


def _expects_json(messages: list[dict[str, Any]]) -> bool:
    combined = _combined_text(messages).lower()
    return any(term in combined for term in (
        "respond in json", "return json", "output json", "json format",
        "json response", "as json", "json object", "json array",
    ))
