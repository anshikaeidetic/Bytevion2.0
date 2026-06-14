"""Byte token economics: decides, per request, whether an assistant-prefill, a Predicted-Outputs
injection, or a provider structured-decoding pass earns its keep, and (after the call) measures
what each one ACTUALLY saved from provider usage.

Three never-worse guarantees underpin every strategy:
  * a prefill only commits a syntactic opener the model would emit anyway ("{", a code fence, ...);
  * a prediction is verified token-by-token by the provider, and rejected predicted tokens are
    billed as output, so a low-acceptance prediction is a NET LOSS that we surface, never hide;
  * the unified planner applies a hard floor: if the best strategy's expected NET dollars are <= 0,
    it picks ``none``.

Token counts flow through a guarded shim onto ``byte_api.byte_tokenizer.count_text_tokens`` when a
``model_ref`` is supplied (the real tokenizer); with the default empty ``model_ref`` the shim falls
back to the legacy char//4 estimate, so existing callers are byte-identical. The learned per-org
acceptance model lives in ``learned.py`` and is consulted only via the ``expected_acceptance``
argument the parent threads in; the engine itself stays pure and import-light on the hot path.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

# Static acceptance ratios (the saved output/input fraction) the engine assumed before the learned
# model. Mirrored in learned.cold_start_model so a new org is byte-identical. Kept here too so the
# planner has a default when the parent passes no expected_acceptance.
_STATIC_PREDICTION_ACCEPTANCE = 0.9375  # 1 - 0.0625 output cost ratio
_STATIC_PREFILL_ACCEPTANCE = 0.8        # 1 - 0.2 input cost ratio (recovered framing)
_STATIC_STRUCTURED_ACCEPTANCE = 0.8     # schema-constrained decoding trims roughly the framing
# Legacy provider-quoted ratio surfaced in ``estimated_output_cost_ratio`` for prediction plans.
# It does NOT enter the expected-dollar math: like ``realized_token_economics``, the planner
# credits accepted predicted tokens zero dollars (providers bill them at the normal completion
# price — prediction is a latency feature), so only the rejected-token penalty is priced.
_PREDICTION_ACCEPTED_OUTPUT_RATIO = 0.0625
# Cache economics: a cache CREATION (write) is ~1.25x input price. The cache READ ratio is sourced
# from the gateway settings (``provider_cached_input_price_ratio``, env default 0.5) so realized
# savings use the SAME ratio the billing path applies; this constant is only the guarded fallback
# for standalone use when the settings import is unavailable.
_DEFAULT_CACHE_READ_PRICE_RATIO = 0.5
_CACHE_WRITE_PRICE_RATIO = 1.25


def _cache_read_price_ratio() -> float:
    """The provider cached-read price ratio (a cache read bills this fraction of the base input
    price). Reads the authoritative gateway setting lazily so the engine stays import-light and
    usable standalone; any failure falls back to the same default the setting carries."""
    try:
        from byte_api.config import get_settings
        return max(0.0, min(1.0, float(get_settings().provider_cached_input_price_ratio)))
    except Exception:
        return _DEFAULT_CACHE_READ_PRICE_RATIO
# Below this token-set Jaccard overlap vs the latest user instruction, a prediction is unlikely to
# be accepted and would be a net loss, so the prediction source is dropped entirely.
_PREDICTION_OVERLAP_FLOOR = 0.12


@dataclass(frozen=True)
class TokenEconomicsResult:
    status: str
    strategy: str
    prefill_tokens: int
    predicted_tokens: int
    estimated_input_cost_ratio: float
    estimated_output_cost_ratio: float
    estimated_savings_pct: float
    expected_net_savings_usd: float = 0.0
    expected_acceptance: float = 0.0


# ---------------------------------------------------------------------------
# Tokenizer shim (R1)
# ---------------------------------------------------------------------------

def _fallback_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


def _approx_tokens(text: str, model_ref: str = "", adapter_profile: str = "") -> int:
    """Count tokens for a raw string. With a non-empty ``model_ref`` this dispatches to the real
    per-model tokenizer (``byte_api.byte_tokenizer.count_text_tokens``); with the default empty
    ``model_ref`` it returns the legacy char//4 estimate so existing callers are byte-identical.
    The import is guarded so the engine never hard-depends on byte_api (tests / standalone use)."""
    if not text:
        return 0 if model_ref else 1
    if not model_ref:
        return _fallback_tokens(text)
    try:
        from byte_api.byte_tokenizer import count_text_tokens
    except Exception:
        return _fallback_tokens(text)
    try:
        return max(1, int(count_text_tokens(text, model_ref=model_ref, adapter_profile=adapter_profile)))
    except Exception:
        return _fallback_tokens(text)


def _message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(item.get("text") or "") for item in content if isinstance(item, dict))
    return str(content or "")


# ---------------------------------------------------------------------------
# Format detection & prefill builders
# ---------------------------------------------------------------------------

def _detect_expected_format(messages: list[dict[str, Any]], intent_class: str, has_response_format: bool) -> str:
    if has_response_format:
        return "json"
    prompt = "\n".join(_message_text(m) for m in messages if str(m.get("role") or "") != "system")
    lowered = prompt.lower()
    if any(term in lowered for term in ("json", "return as json", "json format", "json object", "json response")):
        return "json"
    if intent_class in ("code_edit", "code_example"):
        return "code"
    system_text = "\n".join(_message_text(m) for m in messages if str(m.get("role") or "") == "system").lower()
    if "json" in system_text or "respond with json" in system_text:
        return "json"
    if any(term in lowered for term in ("```", "write a function", "implement", "code")):
        return "code"
    if intent_class == "structured_output":
        return "structured"
    return "text"


def _build_json_prefill() -> str:
    return "{"


def _build_code_prefill(messages: list[dict[str, Any]]) -> str:
    prompt = "\n".join(_message_text(m) for m in messages if str(m.get("role") or "") == "user")
    lang_match = re.search(r"```(\w+)", prompt)
    if lang_match:
        return f"```{lang_match.group(1)}\n"
    lowered = prompt.lower()
    if "python" in lowered or "def " in lowered:
        return "```python\n"
    if "javascript" in lowered or "typescript" in lowered or "function " in lowered:
        return "```typescript\n"
    if "rust" in lowered or "fn " in lowered:
        return "```rust\n"
    if "go" in lowered or "func " in lowered:
        return "```go\n"
    return "```\n"


def _build_structured_prefill() -> str:
    return "**"


def _prefill_for_format(expected_format: str, messages: list[dict[str, Any]]) -> str:
    if expected_format == "json":
        return _build_json_prefill()
    if expected_format == "code":
        return _build_code_prefill(messages)
    if expected_format == "structured":
        return _build_structured_prefill()
    return ""


# ---------------------------------------------------------------------------
# Prediction source (R4)
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def _token_set(text: str) -> set[str]:
    return {tok.lower() for tok in _TOKEN_RE.findall(text or "")}


def jaccard_overlap(a: str, b: str) -> float:
    """Token-set Jaccard overlap of two strings in [0,1]. Used to gate predictions: a prediction
    source that shares few tokens with the latest user instruction is unlikely to be accepted."""
    set_a = _token_set(a)
    set_b = _token_set(b)
    if not set_a or not set_b:
        return 0.0
    inter = len(set_a & set_b)
    union = len(set_a | set_b)
    return inter / union if union else 0.0


def _latest_user_instruction(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages):
        if str(message.get("role") or "") == "user":
            return _message_text(message)
    return ""


def _last_assistant_text(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages):
        if str(message.get("role") or "") == "assistant":
            return _message_text(message)
    return ""


def _build_prediction_content(
    messages: list[dict[str, Any]],
    intent_class: str,
    *,
    active_content: str = "",
    model_ref: str = "",
    adapter_profile: str = "",
    token_cap: int = 16000,
) -> str:
    """Pick the best prediction source by intent, gate prose reuse on overlap with the latest user
    instruction (returns "" below the floor, which kills net-negative predictions), and token-cap
    via the R1 tokenizer.

    Source preference:
      * code edits: a caller-supplied ``active_content`` (the file/buffer being edited) is the
        strongest signal; fall back to the prior assistant answer's largest code block, then the
        whole prior answer.
      * refine / explanation: the prior FULL assistant answer (the user is iterating on it).
      * otherwise: the prior assistant answer if it is substantial.

    The overlap gate applies to the PROSE-reuse intents (refine / explanation / other), where a low
    token overlap between the prior answer and the new instruction means the user pivoted topics and
    re-emitting the old answer would mostly be rejected (net loss). Code edits are exempt: a terse
    edit directive ("rename foo", "now update it") rarely shares tokens with the source it edits,
    yet that source is exactly what should be re-emitted, and the provider verifies the prediction
    token-by-token so the never-worse property holds regardless of textual overlap.
    """
    user_instruction = _latest_user_instruction(messages)
    last_assistant = _last_assistant_text(messages)

    candidate = ""
    is_code_intent = intent_class in ("code_edit", "code_example")
    if is_code_intent:
        if active_content and len(active_content) >= 120:
            candidate = active_content
        elif last_assistant:
            code_blocks = re.findall(r"```\w*\n(.*?)```", last_assistant, re.DOTALL)
            if code_blocks:
                candidate = max(code_blocks, key=len)
            elif len(last_assistant) >= 60:
                candidate = last_assistant
    elif intent_class in ("refine", "explanation"):
        if last_assistant and len(last_assistant) >= 60:
            candidate = last_assistant
    else:
        if last_assistant and len(last_assistant) >= 60:
            candidate = last_assistant

    if not candidate:
        return ""

    if not is_code_intent and user_instruction:
        if jaccard_overlap(candidate, user_instruction) < _PREDICTION_OVERLAP_FLOOR:
            return ""

    return _token_cap_text(candidate, token_cap, model_ref=model_ref, adapter_profile=adapter_profile)


def _token_cap_text(text: str, token_cap: int, *, model_ref: str = "", adapter_profile: str = "") -> str:
    if token_cap <= 0:
        return ""
    if _approx_tokens(text, model_ref, adapter_profile) <= token_cap:
        return text
    # Binary-search the longest prefix whose token count fits the cap (the tokenizer is monot[onic]
    # in prefix length). Cheap: ~log2(len) tokenizations, and only on the rare oversized source.
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _approx_tokens(text[:mid], model_ref, adapter_profile) <= token_cap:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo]


# ---------------------------------------------------------------------------
# Realized savings (R2): pure, fully measured from provider usage
# ---------------------------------------------------------------------------

def realized_token_economics(
    usage: dict[str, Any],
    *,
    input_price_per_million: float,
    output_price_per_million: float,
) -> dict[str, Any]:
    """Compute REALIZED dollars saved from a provider usage block. Pure (the cached-read price
    ratio is read from settings via a guarded lazy import; everything else is arithmetic).

    Prediction (provider predicted-outputs): a LATENCY feature, not a dollar discount — the
    provider bills accepted predicted tokens at the normal completion price, so accepted tokens
    are credited ZERO realized dollars (the win is time-to-first-token, surfaced separately via
    ``prediction_acceptance_rate`` / ``output_token_reduction``). Rejected predicted tokens are
    billed as completion output ON TOP of the final answer, so each one COSTS ``out_price``::

        prediction_savings_usd = -(rejected * out_price)

    A prediction therefore never books positive realized dollars; a rejection-heavy one is a real
    loss we surface in ``realized_savings_usd`` and flag ``net_negative`` rather than clamping to 0.

    Cache: a cache READ of ``cached_input_tokens`` saves ``(1 - ratio) * in_price`` per token,
    where ``ratio`` is the authoritative ``provider_cached_input_price_ratio`` setting (the same
    one the billing path uses); a cache CREATION of ``cache_creation_tokens`` costs the
    ``(_CACHE_WRITE_PRICE_RATIO - 1) * in_price`` write premium per token (booked as a negative
    saving, so a write that earned no read this request correctly shows a loss).
    """
    out_price = max(0.0, float(output_price_per_million or 0.0)) / 1_000_000.0
    in_price = max(0.0, float(input_price_per_million or 0.0)) / 1_000_000.0

    accepted = _usage_int(usage, "prediction_accepted_tokens", "accepted_prediction_tokens")
    rejected = _usage_int(usage, "prediction_rejected_tokens", "rejected_prediction_tokens")
    # Latency-only minus the rejection penalty: accepted predicted tokens bill at full completion
    # price (no dollar credit); rejected ones bill on top of the regenerated output.
    prediction_savings = -(rejected * out_price)

    cached_read = _usage_int(usage, "cached_input_tokens", "cache_read_input_tokens", "cached_tokens")
    cache_read_savings = cached_read * in_price * (1.0 - _cache_read_price_ratio())

    cache_write = _usage_int(usage, "cache_creation_tokens", "cache_creation_input_tokens", "cache_write_tokens")
    cache_write_premium = cache_write * in_price * (_CACHE_WRITE_PRICE_RATIO - 1.0)

    realized = prediction_savings + cache_read_savings - cache_write_premium

    predicted_total = accepted + rejected
    acceptance_rate = (accepted / predicted_total) if predicted_total else 0.0
    completion = _usage_int(usage, "completion_tokens", "output_tokens")
    # Output token reduction: provider completion_tokens ALREADY includes the accepted predicted
    # tokens, so the emitted output is `completion`, not completion+accepted. Adding accepted again
    # double-counted the denominator and understated the reduction. The fraction of the emitted
    # output the prediction supplied is accepted / completion.
    output_token_reduction = (accepted / completion) if completion else 0.0

    return {
        "realized_savings_usd": realized,
        "prediction_acceptance_rate": acceptance_rate,
        "output_token_reduction": output_token_reduction,
        "net_negative": realized < 0.0,
        "prediction_accepted_tokens": accepted,
        "prediction_rejected_tokens": rejected,
        "cache_read_tokens": cached_read,
        "cache_creation_tokens": cache_write,
        "prediction_savings_usd": prediction_savings,
        "cache_read_savings_usd": cache_read_savings,
        "cache_write_premium_usd": cache_write_premium,
    }


def _usage_int(usage: dict[str, Any], *keys: str) -> int:
    for key in keys:
        value = usage.get(key)
        if value is None:
            continue
        try:
            return max(0, int(value))
        except (TypeError, ValueError):
            continue
    return 0


# ---------------------------------------------------------------------------
# Unified spend planner (R3) + response_format fallback (R7)
# ---------------------------------------------------------------------------

def _unsupported_result(status: str = "unsupported") -> TokenEconomicsResult:
    return TokenEconomicsResult(
        status=status,
        strategy="none",
        prefill_tokens=0,
        predicted_tokens=0,
        estimated_input_cost_ratio=1.0,
        estimated_output_cost_ratio=1.0,
        estimated_savings_pct=0.0,
        expected_net_savings_usd=0.0,
        expected_acceptance=0.0,
    )


def plan_spend(
    messages: list[dict[str, Any]],
    *,
    capability: dict[str, Any] | None = None,
    intent_class: str = "",
    preset: str = "balanced",
    has_response_format: bool = False,
    model_ref: str = "",
    adapter_profile: str = "",
    active_content: str = "",
    input_price: float = 0.0,
    output_price: float = 0.0,
    expected_acceptance: float | dict[str, float | None] | None = None,
    schema_token_estimate: int = 0,
) -> TokenEconomicsResult:
    """Estimate expected NET dollars for each candidate strategy and pick the argmax, with a hard
    ``best_net <= 0 -> none`` floor. Candidates: ``assistant_prefill``, ``prediction_injection``,
    ``structured_decoding``, ``none``.

    response_format never dead-ends (R7): a messages-family model with response_format routes to
    ``assistant_prefill`` ("{"), and a compatible model with response_format routes to
    ``structured_decoding`` (the schema is kept by the parent and itself saves output framing). The
    legacy status/strategy/cost-ratio fields are preserved so ``compute_token_economics`` callers
    and the existing test contract are byte-identical; the new ``expected_net_savings_usd`` /
    ``expected_acceptance`` and the ``structured_decoding`` strategy are additive.
    """
    capability = capability or {}
    supports_prefill = capability.get("family") == "messages"
    supports_prediction = bool(capability.get("supports_prediction", False))
    supports_structured = bool(
        capability.get("supports_structured_output", capability.get("supports_response_schema", False))
    )

    if not supports_prefill and not supports_prediction and not supports_structured:
        return _unsupported_result("unsupported")

    if intent_class == "full_generation" and preset != "max_savings":
        return _unsupported_result("protected")

    expected_format = _detect_expected_format(messages, intent_class, has_response_format)
    out_price_per_tok = max(0.0, float(output_price or 0.0)) / 1_000_000.0
    in_price_per_tok = max(0.0, float(input_price or 0.0)) / 1_000_000.0

    candidates: list[TokenEconomicsResult] = []

    # --- assistant_prefill -------------------------------------------------
    if supports_prefill:
        prefill = _prefill_for_format(expected_format, messages)
        # response_format with a messages-family model must NOT dead-end: force a JSON opener.
        if not prefill and has_response_format:
            prefill = _build_json_prefill()
        if prefill:
            prefill_tokens = _approx_tokens(prefill, model_ref, adapter_profile)
            acc = _acceptance_for("assistant_prefill", expected_acceptance, _STATIC_PREFILL_ACCEPTANCE)
            # The prefill commits `prefill_tokens` of framing the model would have emitted anyway;
            # the saved value is recovering that framing's input-side cost share. Conservative and
            # always >= 0 (the opener is free), so prefill is never-worse by construction.
            net = acc * prefill_tokens * in_price_per_tok
            candidates.append(TokenEconomicsResult(
                status="prefill_ready",
                strategy="assistant_prefill",
                prefill_tokens=prefill_tokens,
                predicted_tokens=0,
                estimated_input_cost_ratio=0.2,
                estimated_output_cost_ratio=1.0,
                estimated_savings_pct=0.0,
                expected_net_savings_usd=net,
                expected_acceptance=acc,
            ))

    # --- structured_decoding (R7) -----------------------------------------
    # A compatible/other model that can take a strict schema keeps the schema and lets the provider
    # constrain decoding. The schema itself trims output framing; we never strip it, so it cannot be
    # worse than sending the schema with no economics awareness.
    if supports_structured and (has_response_format or expected_format in ("json", "structured")):
        schema_tokens = max(0, int(schema_token_estimate))
        acc = _acceptance_for("structured_decoding", expected_acceptance, _STATIC_STRUCTURED_ACCEPTANCE)
        # Saved output framing scales with the schema size (more fields => more framing the
        # constrained decode emits deterministically rather than the model paying to generate it).
        # With no schema size known we have nothing to base a saving on, so book ZERO rather than
        # inventing one token of framing — a positive expected saving on an unknown schema is a
        # phantom that could win the argmax over a real strategy.
        framing_tokens = max(0, schema_tokens // 2)
        net = acc * framing_tokens * out_price_per_tok
        candidates.append(TokenEconomicsResult(
            status="structured_ready",
            strategy="structured_decoding",
            prefill_tokens=0,
            predicted_tokens=0,
            estimated_input_cost_ratio=1.0,
            estimated_output_cost_ratio=0.85,
            estimated_savings_pct=0.0,
            expected_net_savings_usd=net,
            expected_acceptance=acc,
        ))

    # --- prediction_injection ---------------------------------------------
    if supports_prediction:
        if has_response_format:
            # Predicted Outputs cannot coexist with response_format on OpenAI. The prefill /
            # structured paths above already handle structured output, so prediction stays out.
            if not candidates:
                return _unsupported_result("response_format_conflict")
        else:
            prediction_content = _build_prediction_content(
                messages, intent_class,
                active_content=active_content, model_ref=model_ref, adapter_profile=adapter_profile,
            )
            if prediction_content:
                predicted_tokens = _approx_tokens(prediction_content, model_ref, adapter_profile)
                acc = _acceptance_for("prediction_injection", expected_acceptance, _STATIC_PREDICTION_ACCEPTANCE)
                # Same dollar model as realized_token_economics: accepted predicted tokens bill at
                # the normal completion price (prediction is a LATENCY feature, no dollar credit);
                # rejected ones bill on top of the regenerated output. Expected dollars are
                # therefore <= 0 by construction, so the <=0 floor below keeps a net-negative
                # prediction out of the priced argmax — its latency upside is not a dollar and
                # must not compete as one.
                net = -(1.0 - acc) * predicted_tokens * out_price_per_tok
                candidates.append(TokenEconomicsResult(
                    status="prediction_ready",
                    strategy="prediction_injection",
                    prefill_tokens=0,
                    predicted_tokens=predicted_tokens,
                    estimated_input_cost_ratio=1.0,
                    estimated_output_cost_ratio=_PREDICTION_ACCEPTED_OUTPUT_RATIO,
                    estimated_savings_pct=0.0,
                    expected_net_savings_usd=net,
                    expected_acceptance=acc,
                ))
            elif not candidates:
                return _unsupported_result("no_prediction_source")

    if not candidates:
        # Eligible engine but nothing applicable (e.g. prefill-only model, text format, no schema).
        return _unsupported_result("no_eligible_format")

    # Argmax on expected net dollars. When prices are unknown (0.0) every net is 0.0 and the floor
    # below would zero everything, so we fall back to a strategy PRIORITY that mirrors the legacy
    # decision order (prefill > structured > prediction) to stay byte-identical for price-less callers.
    if out_price_per_tok <= 0.0 and in_price_per_tok <= 0.0:
        priority = {"assistant_prefill": 0, "structured_decoding": 1, "prediction_injection": 2}
        best = min(candidates, key=lambda c: priority.get(c.strategy, 9))
        return best

    best = max(candidates, key=lambda c: c.expected_net_savings_usd)
    # Hard never-worse floor: if even the best strategy is not expected to save money, do nothing.
    if best.expected_net_savings_usd <= 0.0:
        return TokenEconomicsResult(
            status="not_worth_it",
            strategy="none",
            prefill_tokens=0,
            predicted_tokens=0,
            estimated_input_cost_ratio=1.0,
            estimated_output_cost_ratio=1.0,
            estimated_savings_pct=0.0,
            expected_net_savings_usd=best.expected_net_savings_usd,
            expected_acceptance=best.expected_acceptance,
        )
    return best


def _clamp01(value: float) -> float:
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def _acceptance_for(
    strategy: str,
    expected_acceptance: float | dict[str, float | None] | None,
    static_ratio: float,
) -> float:
    """Resolve the expected acceptance for one strategy. A dict conditions only the strategies it
    names (a missing/None entry keeps the static ratio, so a model trained only on prediction
    leaves prefill/structured cold-start byte-identical); a bare float keeps the legacy
    applies-to-all behaviour; None keeps every strategy on its static ratio."""
    if isinstance(expected_acceptance, dict):
        value = expected_acceptance.get(strategy)
        if value is None:
            return static_ratio
        return _clamp01(float(value))
    if expected_acceptance is None:
        return static_ratio
    return _clamp01(float(expected_acceptance))


# ---------------------------------------------------------------------------
# Back-compat wrapper (R3): preserves the legacy contract exactly
# ---------------------------------------------------------------------------

def compute_token_economics(
    messages: list[dict[str, Any]],
    *,
    adapter_profile: str = "",
    capability: dict[str, Any] | None = None,
    intent_class: str = "",
    preset: str = "balanced",
    has_response_format: bool = False,
    model_ref: str = "",
    active_content: str = "",
    input_price: float = 0.0,
    output_price: float = 0.0,
    expected_acceptance: float | dict[str, float | None] | None = None,
) -> TokenEconomicsResult:
    """Thin wrapper over :func:`plan_spend`. Defaults (empty ``model_ref``, zero prices) keep the
    return byte-identical to the pre-innovation behaviour: char//4 token counts and the legacy
    priority-ordered strategy pick. Pass ``model_ref`` / prices / ``expected_acceptance`` to engage
    the real tokenizer and the expected-net-dollars argmax with the <=0 floor."""
    return plan_spend(
        messages,
        capability=capability,
        intent_class=intent_class,
        preset=preset,
        has_response_format=has_response_format,
        model_ref=model_ref,
        adapter_profile=adapter_profile,
        active_content=active_content,
        input_price=input_price,
        output_price=output_price,
        expected_acceptance=expected_acceptance,
    )


# ---------------------------------------------------------------------------
# Payload mutators (unchanged contract; threaded model_ref for the token cap)
# ---------------------------------------------------------------------------

def inject_prefill(
    messages: list[dict[str, Any]],
    result: TokenEconomicsResult,
    expected_format: str,
) -> list[dict[str, Any]]:
    if result.status != "prefill_ready" or result.strategy != "assistant_prefill":
        return messages

    prefill = _prefill_for_format(expected_format, messages)
    if not prefill:
        # response_format fallback path produced a JSON opener with a non-json detected format; the
        # planner already chose prefill, so honour it with the JSON opener rather than dropping it.
        prefill = _build_json_prefill()

    injected = list(messages)
    injected.append({"role": "assistant", "content": prefill})
    return injected


def inject_prediction(
    payload: dict[str, Any],
    result: TokenEconomicsResult,
    messages: list[dict[str, Any]],
    intent_class: str,
    *,
    active_content: str = "",
    model_ref: str = "",
    adapter_profile: str = "",
) -> dict[str, Any]:
    if result.status != "prediction_ready" or result.strategy != "prediction_injection":
        return payload
    if "response_format" in payload:
        return payload

    prediction_content = _build_prediction_content(
        messages, intent_class,
        active_content=active_content,
        model_ref=model_ref or str(payload.get("model_ref") or ""),
        adapter_profile=adapter_profile or str(payload.get("adapter_profile") or ""),
    )
    if not prediction_content:
        return payload

    next_payload = dict(payload)
    next_payload["prediction"] = {"type": "content", "content": prediction_content}
    return next_payload


def token_economics_metrics(result: TokenEconomicsResult) -> dict[str, Any]:
    return {
        "status": result.status,
        "strategy": result.strategy,
        "prefill_tokens": result.prefill_tokens,
        "predicted_tokens": result.predicted_tokens,
        "estimated_input_cost_ratio": result.estimated_input_cost_ratio,
        "estimated_output_cost_ratio": result.estimated_output_cost_ratio,
        "estimated_savings_pct": result.estimated_savings_pct,
        "expected_net_savings_usd": result.expected_net_savings_usd,
        "expected_acceptance": result.expected_acceptance,
    }


def economics_feature_vector(
    messages: list[dict[str, Any]],
    *,
    capability: dict[str, Any] | None = None,
    intent_class: str = "",
    model_ref: str = "",
    adapter_profile: str = "",
    active_content: str = "",
) -> dict[str, float]:
    """Build the feature dict the learned acceptance model (``learned.FEATURE_ORDER``) consumes.
    Pure; mirrors the planner's eligibility logic so a shadow model scores the same request the
    planner sees. The parent persists this alongside the realized label for offline training."""
    import math as _math

    capability = capability or {}
    family = capability.get("family") or "other"
    supports_prediction = bool(capability.get("supports_prediction", False))

    intent_keys = {
        "code_edit": "intent_code_edit",
        "code_example": "intent_code_example",
        "refine": "intent_refine",
        "explanation": "intent_explanation",
        "short_answer": "intent_short_answer",
        "full_generation": "intent_full_generation",
    }
    features: dict[str, float] = {key: 0.0 for key in (
        "intent_code_edit", "intent_code_example", "intent_refine", "intent_explanation",
        "intent_short_answer", "intent_full_generation", "intent_other",
        "family_messages", "family_compatible", "family_other",
        "prefill_eligible", "prediction_eligible",
        "prompt_tokens_log", "predicted_tokens_log", "overlap",
    )}
    features[intent_keys.get(intent_class, "intent_other")] = 1.0
    features["family_messages"] = 1.0 if family == "messages" else 0.0
    features["family_compatible"] = 1.0 if family == "compatible" else 0.0
    features["family_other"] = 1.0 if family not in ("messages", "compatible") else 0.0
    features["prefill_eligible"] = 1.0 if family == "messages" else 0.0
    features["prediction_eligible"] = 1.0 if supports_prediction else 0.0

    prompt_text = "\n".join(_message_text(m) for m in messages)
    features["prompt_tokens_log"] = _math.log1p(_approx_tokens(prompt_text, model_ref, adapter_profile))

    prediction_content = _build_prediction_content(
        messages, intent_class,
        active_content=active_content, model_ref=model_ref, adapter_profile=adapter_profile,
    )
    features["predicted_tokens_log"] = _math.log1p(_approx_tokens(prediction_content, model_ref, adapter_profile)) if prediction_content else 0.0
    user_instruction = _latest_user_instruction(messages)
    source_for_overlap = active_content or prediction_content or _last_assistant_text(messages)
    features["overlap"] = jaccard_overlap(source_for_overlap, user_instruction)
    return features


__all__ = [
    "TokenEconomicsResult",
    "compute_token_economics",
    "economics_feature_vector",
    "inject_prediction",
    "inject_prefill",
    "jaccard_overlap",
    "plan_spend",
    "realized_token_economics",
    "token_economics_metrics",
]
