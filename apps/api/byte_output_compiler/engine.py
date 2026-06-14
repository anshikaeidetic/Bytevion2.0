from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

# Byte verifier is the single source of truth for JSON-Schema validation and the
# value-preserving deterministic repair ladder. The compiler delegates to it so
# compliance checking and repair share the exact Draft-2020-12 semantics the
# verifier already runs on the hot path -- we never reimplement either here.
from byte_verifier.engine import repair_deterministic
from byte_verifier.jsonschema import validate_schema

_PREAMBLE_PATTERNS: re.Pattern[str] = re.compile(
    r"^(?:Sure[!,.]|Of course[!,.]|Certainly[!,.]|Absolutely[!,.]|Great question[!,.]|"
    r"I'd be happy to|I can help|Let me help|Here(?:'s| is) (?:the|a|an|my)|"
    r"I understand|Thank you for|Good question|No problem)\s*",
    re.IGNORECASE,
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

_INTENT_CONTRACTS: dict[str, str] = {
    # P2-2 (D4): the code contracts no longer FORBID explanation — banning it outright
    # produced the incident's degraded Java answer (code with its explanation cut).
    # Code leads; a brief explanation after is allowed unless the user said code-only.
    "code_edit": (
        "Lead with the changed code. A brief explanation after the code block is fine "
        "when it adds information the code does not show; never restate the code in prose. "
        "If showing a partial file, include only the modified function or block with "
        "enough context lines to locate it."
    ),
    "code_example": (
        "Lead with the code. A brief explanation after the code block is fine unless "
        "the request asked for code only. Minimal inline comments only where logic is "
        "non-obvious."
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
    # B6/L6: the caller's response_format presence is tracked SEPARATELY from the
    # intent so a JSON-shaped request no longer collapses code_edit/analysis into
    # "structured_output". The real intent_class is preserved above.
    has_response_format: bool = False
    # Canonical JSON-Schema-2020-12 IR for this contract (None when the output is
    # not schema-constrained). Populated by ``compile_output_grammar``.
    schema: dict[str, Any] | None = None
    # The provider-family enforcement channel selected for this contract. "prompt"
    # is today's behavior (instruction-only) and the safe default when no schema or
    # capability flag is available.
    enforcement: str = "prompt"
    # Tri-state compliance verdict: None = not yet verified, True/False = verified.
    compliant: bool | None = None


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

    json_compact = has_response_format or _expects_json(messages)

    # B6/L6 fix: keep the REAL intent_class on the contract. A response_format only
    # selects the structured-output *guidance text* and savings band; it no longer
    # rewrites the intent (which downstream telemetry, stop-sequence safety, and the
    # verifier route off of). ``text_intent`` is a local choice for prompt text only.
    text_intent = "structured_output" if has_response_format else intent_class
    contract_text = _INTENT_CONTRACTS.get(text_intent, "")

    # P2-2 (D4): an UNKNOWN intent gets NO contract. The old fallback injected
    # "Be direct and concise. No preamble, no trailing summary..." on every request
    # the classifier could not place — the incident's Java request classified
    # "unknown" and was style-clamped into a degraded answer by a contract that was
    # never meant for it. No classification, no shaping.

    if json_compact and contract_text and "structured" not in contract_text.lower():
        contract_text += " Minimize whitespace in JSON output."

    if contract_text and context_kind == "code" and intent_class not in {"code_edit", "code_example"}:
        contract_text += " For code output: omit unchanged code, show only modified sections."

    savings = _CONTRACT_SAVINGS_ESTIMATE.get(text_intent, 0.10)
    if preset == "max_savings":
        savings = min(0.55, savings * 1.3)
    elif preset == "lowest_latency":
        savings = min(0.50, savings * 1.2)

    # Never truncate JSON/structured output: a stop sequence could cut a value mid
    # string. ``derive_stop_sequences`` gates on ``strip_trailing``, so disabling it
    # here (when JSON is expected) keeps structured output safe even though the real
    # intent_class is no longer the always-empty "structured_output" bucket.
    strip_trailing = (
        intent_class not in {"full_generation", "creative"} and not json_compact
    )

    status = "compiled" if contract_text else "skipped"
    return ByteOutputContract(
        intent_class=intent_class,
        contract_text=contract_text.strip(),
        estimated_savings_pct=round(savings, 4),
        status=status,
        json_compact=json_compact,
        strip_preamble=intent_class != "full_generation",
        strip_trailing=strip_trailing,
        strip_hedging=preset in {"max_savings", "lowest_latency", "balanced"},
        has_response_format=has_response_format,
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
    allow_compaction: bool = True,
) -> tuple[str, dict[str, Any]]:
    # org_disabled: the org's toggle must leave the delivered answer byte-identical.
    if contract.status in {"disabled_preset", "preserved_artifact", "skipped", "org_disabled"} or not content:
        return content, {"status": "skipped", "tokens_saved": 0}

    # Learned back-off (never-worse): when the parent's trained output-compiler model predicts this
    # (intent, family) pair does NOT comply with the injected contract, ``allow_compaction`` is False and
    # we leave the model's raw bytes UNTOUCHED -- no prose-strip, no JSON-minify. Skipping a transform can
    # only ever do LESS than today, so a low-compliance pair is strictly safer than blindly compacting
    # output the model never shaped. The default True preserves both call sites exactly.
    if not allow_compaction:
        return content, {"status": "compaction_skipped", "tokens_saved": 0}

    # B1 (P0 never-worse): when the contract expects JSON, compact ONLY by a real
    # parse -> re-emit round trip. The old regex path stripped whitespace inside
    # string literals (e.g. {"note":"a, b"} -> {"note":"a,b"}), corrupting values.
    # json.dumps(separators=(",",":")) removes only INSIGNIFICANT whitespace, so
    # every byte inside a string is preserved exactly. On ANY parse failure we
    # return the ORIGINAL text untouched -- a non-JSON or malformed body is never
    # transformed (and is never fed to the prose strippers, which would corrupt it).
    if contract.json_compact:
        return _safe_compact_json(content, original_len=len(content))

    original_len = len(content)
    expanded = content
    # P2-2: style_mutations records what ACTUALLY changed (the legacy *_stripped
    # booleans only echoed which transforms were enabled, so a reader could never
    # tell whether the answer was touched).
    mutations: list[str] = []

    if contract.strip_preamble:
        next_text = _strip_preamble(expanded)
        if next_text != expanded:
            mutations.append("preamble_stripped")
        expanded = next_text

    if contract.strip_trailing:
        next_text = _strip_trailing_summary(expanded)
        if next_text != expanded:
            mutations.append("trailing_summary_stripped")
        expanded = next_text

    if contract.strip_hedging:
        code_blocks = list(_CODE_FENCE_RE.finditer(expanded))
        next_text = _strip_hedging_outside_code(expanded, code_blocks) if code_blocks else _HEDGING_PATTERNS.sub("", expanded)
        if next_text != expanded:
            mutations.append("hedging_stripped")
        expanded = next_text

    expanded = _normalize_whitespace(expanded)
    chars_saved = max(0, original_len - len(expanded))
    # The provider already generated and BILLED every one of these output tokens; stripping
    # preamble/summary/hedging from the delivered text saves the customer nothing on this
    # request, so it books NO tokens_saved (a post-hoc prose strip is a delivered-quality
    # transform, not a saving). chars_saved stays for telemetry; the win is cleaner output.
    return expanded.strip(), {
        "status": "shaped" if chars_saved > 0 else "no_change",
        "tokens_saved": 0,
        "chars_saved": chars_saved,
        "chars_before": original_len,
        "chars_after": len(expanded.strip()),
        "preamble_stripped": contract.strip_preamble,
        "trailing_stripped": contract.strip_trailing,
        "hedging_stripped": contract.strip_hedging,
        "style_mutations": mutations,
    }


def output_compiler_metrics(contract: ByteOutputContract, expansion: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": contract.status,
        "intent_class": contract.intent_class,
        "estimated_savings_pct": contract.estimated_savings_pct,
        "contract_injected": contract.status == "compiled",
        "json_compact": contract.json_compact,
        "has_response_format": contract.has_response_format,
        "enforcement": contract.enforcement,
        "schema_present": contract.schema is not None,
        "contract_compliant": contract.compliant,
        "expansion_status": str(expansion.get("status") or "pending"),
        "tokens_saved": int(expansion.get("tokens_saved") or 0),
    }


# ---------------------------------------------------------------------------
# B1: safe JSON compaction (parse -> canonical re-emit, never corrupting values).
# ---------------------------------------------------------------------------
def _safe_compact_json(content: str, *, original_len: int) -> tuple[str, dict[str, Any]]:
    """Minify a JSON body by ``json.loads`` then ``json.dumps`` with the tightest
    separators. Returns ``(text, info)``. On any parse failure (non-JSON / malformed
    / JSON wrapped in prose), returns the ORIGINAL ``content`` untouched -- this layer
    is strictly never-worse: a valid value is byte-for-byte preserved inside its
    string literals, and an unparseable body is returned exactly as received."""
    try:
        obj = json.loads(content)
    except (json.JSONDecodeError, ValueError, TypeError):
        return content, {
            "status": "json_not_parsed",
            "tokens_saved": 0,
            "chars_before": original_len,
            "chars_after": original_len,
            "json_compacted": False,
        }
    compacted = json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
    # Re-emitting can never produce a larger document than the original whitespace
    # form, but clamp savings at 0 defensively so metrics are never negative.
    chars_saved = max(0, original_len - len(compacted))
    return compacted, {
        "status": "json_compacted" if chars_saved > 0 else "no_change",
        "tokens_saved": chars_saved // 4,
        "chars_before": original_len,
        "chars_after": len(compacted),
        "json_compacted": True,
    }


# ---------------------------------------------------------------------------
# Contract grammar (canonical JSON-Schema-2020-12 IR) + enforcement selection.
# ---------------------------------------------------------------------------
_SCHEMA_DIALECT = "https://json-schema.org/draft/2020-12/schema"

# Byte default per-intent schemas. Deliberately permissive object envelopes: they
# constrain the SHAPE (object, no stray top-level scalars) without inventing
# required fields a caller never asked for -- never-worse, the model keeps full
# latitude over content. ``additionalProperties`` is left open so a default schema
# is a floor, not a cage.
_BYTE_DEFAULT_SCHEMAS: dict[str, dict[str, Any]] = {
    "classification": {
        "type": "object",
        "properties": {"label": {"type": "string"}},
        "required": ["label"],
    },
}
_BYTE_DEFAULT_OBJECT_SCHEMA: dict[str, Any] = {"type": "object"}


def compile_output_grammar(
    contract: ByteOutputContract,
    caller_response_format: dict[str, Any] | None = None,
    tools: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Derive the ONE canonical JSON-Schema-2020-12 IR for ``contract``.

    Resolution order (highest fidelity first):
      1. A caller ``response_format`` of type ``json_schema`` -> its ``json_schema.schema``.
      2. A single forced tool's ``function.parameters`` (the schema the model fills).
      3. A Byte default object schema keyed by the contract's intent.

    The returned schema always carries the 2020-12 ``$schema`` dialect tag and is a
    plain dict (safe to embed in any provider payload). Pure function -- no mutation
    of the inputs."""
    derived = _schema_from_response_format(caller_response_format)
    if derived is None:
        derived = _schema_from_tools(tools)
    if derived is None:
        derived = _default_schema_for_intent(contract.intent_class)
    schema = dict(derived)
    schema.setdefault("$schema", _SCHEMA_DIALECT)
    return schema


def _schema_from_response_format(response_format: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(response_format, dict):
        return None
    if response_format.get("type") != "json_schema":
        return None
    json_schema = response_format.get("json_schema")
    if not isinstance(json_schema, dict):
        return None
    inner = json_schema.get("schema")
    if isinstance(inner, dict):
        return inner
    return None


def _schema_from_tools(tools: list[dict[str, Any]] | None) -> dict[str, Any] | None:
    """If exactly one tool is supplied, use its function ``parameters`` as the schema
    (this is the object the model emits as the tool call arguments). With zero or
    multiple tools the choice is ambiguous, so we defer to the intent default."""
    if not isinstance(tools, list) or len(tools) != 1:
        return None
    tool = tools[0]
    if not isinstance(tool, dict):
        return None
    fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
    if not isinstance(fn, dict):
        return None
    params = fn.get("parameters")
    if isinstance(params, dict) and params:
        return params
    return None


def _default_schema_for_intent(intent_class: str) -> dict[str, Any]:
    return dict(_BYTE_DEFAULT_SCHEMAS.get(intent_class, _BYTE_DEFAULT_OBJECT_SCHEMA))


def select_enforcement(capability: dict[str, Any], schema: dict[str, Any] | None) -> str:
    """Choose the best available structured-output enforcement channel for the target
    provider family. Returns one of: ``openai_strict``, ``anthropic_tool``,
    ``gemini_schema``, ``json_object``, ``prompt``.

    Never-worse: with no schema OR no usable capability dict, returns ``prompt`` --
    exactly today's instruction-only behavior. We only escalate to a hard channel
    when both a schema and a capability flag attest support."""
    if not schema or not isinstance(capability, dict):
        return "prompt"
    family = str(capability.get("family") or "")
    if family == "compatible":
        if capability.get("supports_json_schema_strict"):
            return "openai_strict"
        if capability.get("supports_json_object"):
            return "json_object"
        return "prompt"
    if family == "messages":
        # Anthropic has no response_format; a forced single-tool whose input_schema is
        # the contract schema is the strict channel.
        return "anthropic_tool"
    if family == "generative":
        # Gemini enforces via generationConfig.responseSchema (+ responseMimeType).
        if capability.get("supports_structured_output"):
            return "gemini_schema"
        return "prompt"
    return "prompt"


# ---------------------------------------------------------------------------
# B2: compliance verification + repair (delegated to byte_verifier).
# ---------------------------------------------------------------------------
def verify_contract_compliance(content: str, contract: ByteOutputContract) -> dict[str, Any]:
    """Verify ``content`` against the contract's schema using byte_verifier's
    Draft-2020-12 validator. Returns ``{valid_json, contract_compliant, failures}``.

    When the contract carries no schema there is nothing to enforce, so the result is
    a vacuous pass (``contract_compliant=True``, ``failures=[]``). When a schema is
    present we (1) extract a JSON payload (unwrapping a single ```json fence), (2)
    parse it, and (3) validate. A non-parsing body is ``valid_json=False`` with a
    typed ``parse`` failure; a parsing-but-non-conforming body carries the verifier's
    typed schema failures so a downstream repair can act on the WHY."""
    schema = contract.schema
    if not isinstance(schema, dict) or not schema:
        return {"valid_json": True, "contract_compliant": True, "failures": []}

    json_text = _extract_json_text(content)
    try:
        data = json.loads(json_text)
    except (json.JSONDecodeError, ValueError, TypeError):
        return {
            "valid_json": False,
            "contract_compliant": False,
            "failures": [{"keyword": "parse", "path": "#", "message": "content is not valid JSON"}],
        }
    failures = [failure.as_dict() for failure in validate_schema(data, schema)]
    return {
        "valid_json": True,
        "contract_compliant": not failures,
        "failures": failures,
    }


def repair(content: str, contract: ByteOutputContract) -> tuple[str, dict[str, Any]]:
    """Attempt a value-preserving repair of a schema-non-compliant ``content`` by
    delegating to byte_verifier's ``repair_deterministic`` (unwrap a fence, brace-match
    the first complete document, drop trailing commas, balance code fences). The
    repaired text is RETURNED ONLY IF it then parses AND validates against the
    contract schema; otherwise the ORIGINAL content is returned unchanged.

    This is strictly never-worse: a repair can only be kept when it produces a valid,
    compliant document, so a valid answer is never degraded and a malformed answer is
    never replaced by a differently-broken one. Returns ``(text, info)``."""
    schema = contract.schema
    pre = verify_contract_compliance(content, contract)
    if not isinstance(schema, dict) or not schema:
        return content, {"status": "skipped_no_schema", "repaired": False, "applied": []}
    if pre.get("contract_compliant"):
        return content, {"status": "already_compliant", "repaired": False, "applied": []}

    failures = list(pre.get("failures") or [])
    repaired_text, applied = repair_deterministic(content, failures)
    if not applied or repaired_text == content:
        return content, {"status": "no_safe_repair", "repaired": False, "applied": []}

    post = verify_contract_compliance(repaired_text, contract)
    if post.get("valid_json") and post.get("contract_compliant"):
        return repaired_text, {"status": "repaired", "repaired": True, "applied": applied}
    # The mechanical fix did not yield a compliant document -> discard it (never-worse).
    return content, {"status": "repair_rejected", "repaired": False, "applied": applied}


def _extract_json_text(content: str) -> str:
    """Pull a JSON payload out of ``content``: if it is wrapped in a single ```json
    (or bare ```) fence, return the fenced body; otherwise the stripped whole. Mirrors
    byte_verifier's payload extraction so compliance verification reads the same bytes
    the verifier would."""
    text = str(content or "")
    fence = re.search(r"```(?:json)?\s*\n?(.*?)```", text, re.DOTALL)
    if fence:
        body = fence.group(1).strip()
        if body:
            return body
    return text.strip()


def _strip_preamble(text: str) -> str:
    stripped = _PREAMBLE_PATTERNS.sub("", text, count=1).lstrip()
    if len(stripped) > len(text) * 0.5:
        return stripped
    return text


_SUBSTANTIVE_TAIL_RE = re.compile(r"\d|```|^[ \t]*(?:[-*#]|\d+\.)\s", re.MULTILINE)


def _strip_trailing_summary(text: str) -> str:
    # P2-2 (D19): only a SHORT tail (<15% of the answer) with no substantive content
    # (numbers, code, lists, headings) is a removable sign-off. The old 40% window
    # could amputate a real closing section that began "In summary, ...".
    match = _TRAILING_SUMMARY_PATTERNS.search(text)
    if match and match.start() >= len(text) * 0.85:
        tail = text[match.start():]
        if not _SUBSTANTIVE_TAIL_RE.search(tail):
            candidate = text[:match.start()].rstrip()
            if candidate:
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
