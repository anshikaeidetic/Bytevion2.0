"""Per-intent temperature policy.

A single fixed temperature per request leaves accuracy on the table:
- Reasoning / math / code-edit benefit from low temperature (deterministic).
- Creative / brainstorm benefit from higher temperature (diverse sampling).
- Chat is fine at the model default.

This module derives a per-intent target and clamps the user's caller-supplied
temperature to a safe band for that intent. The user's explicit value still
wins when it's inside the band; only out-of-band values get nudged.
"""

from __future__ import annotations

# (floor, ceiling, default) per intent class. Numbers chosen from public
# OpenAI/Anthropic guidance + observed Bytevion routing telemetry.
_INTENT_BANDS: dict[str, tuple[float, float, float]] = {
    "math_problem": (0.0, 0.3, 0.0),
    "reasoning": (0.0, 0.4, 0.1),
    "structured_output": (0.0, 0.2, 0.0),
    "json_object": (0.0, 0.2, 0.0),
    "classification": (0.0, 0.2, 0.0),
    "code_edit": (0.0, 0.3, 0.0),
    "code_example": (0.1, 0.5, 0.2),
    "code_generation_long": (0.0, 0.4, 0.1),
    "short_answer": (0.0, 0.6, 0.2),
    "analysis": (0.0, 0.5, 0.3),
    "explanation": (0.2, 0.8, 0.5),
    "chat": (0.4, 1.0, 0.7),
    "creative": (0.7, 1.4, 1.0),
    "brainstorm": (0.7, 1.4, 1.0),
}


def intent_temperature_floor_ceiling(intent_class: str) -> tuple[float, float, float]:
    """Return (floor, ceiling, default) for the intent. Unknown intents get
    a permissive band so we don't accidentally narrow caller behavior."""
    return _INTENT_BANDS.get(intent_class, (0.0, 1.2, 0.7))


def adaptive_temperature(
    *,
    intent_class: str,
    caller_temperature: float | None,
    cascade_confidence: float | None = None,
    is_retry: bool = False,
    provider_max: float | None = None,
) -> tuple[float, dict[str, str | float | bool]]:
    """Return the temperature to actually send to the provider, plus a metrics
    dict explaining the choice. Honors caller-supplied values inside the band;
    clamps out-of-band; lowers further on a low-confidence retry.

    ``provider_max`` is the highest temperature the target provider's API
    accepts (Anthropic Messages = 1.0, OpenAI-compatible / generative /
    reasoning = 2.0; see ``single_model_governor.provider_temperature_max``).
    The intent band's ceiling/default and the final emitted value are
    range-clamped DOWN to ``min(ceiling, provider_max)`` so an in-repo band
    can never emit a value the provider rejects (the P0 never-worse fix: the
    creative/brainstorm 1.4 ceiling exceeds Anthropic's 0..1 range and would
    otherwise 4xx). Clamping is one-directional — the floor and caller-wins-
    in-band semantics are unchanged — so this only ever removes a failure mode.
    """
    floor, ceiling, default = intent_temperature_floor_ceiling(intent_class)
    # Range-clamp the band ceiling (and, defensively, the default) DOWN to the
    # provider's accepted maximum before any band logic runs, so every emission
    # path below — caller-above-ceiling, intent default, retry-toward-floor —
    # inherits a provider-safe upper bound. The floor stays put (clamp DOWN
    # only); if a provider_max were ever below the floor we keep the floor as
    # the single emitted value rather than invert the band.
    provider_clamped = False
    if provider_max is not None:
        capped_ceiling = min(ceiling, float(provider_max))
        if capped_ceiling < ceiling:
            provider_clamped = True
        ceiling = capped_ceiling
        if default > ceiling:
            default = ceiling
    metrics: dict[str, str | float | bool] = {
        "intent_class": intent_class,
        "floor": floor,
        "ceiling": ceiling,
        "default": default,
        "caller_value": float(caller_temperature) if caller_temperature is not None else -1.0,
        "is_retry": is_retry,
        "provider_max": float(provider_max) if provider_max is not None else -1.0,
        "provider_clamped": provider_clamped,
        "reason": "",
    }
    base = float(caller_temperature) if caller_temperature is not None else default
    metrics["reason"] = "caller" if caller_temperature is not None else "intent_default"
    if base < floor:
        base = floor
        metrics["reason"] = "raised_to_floor"
    elif base > ceiling:
        base = ceiling
        metrics["reason"] = "clamped_to_ceiling"
    # On a low-confidence retry, drop another 25% toward the floor so the
    # second pass has a better shot at convergent reasoning.
    if is_retry and cascade_confidence is not None and cascade_confidence < 0.5:
        retry_value = base - (base - floor) * 0.25
        if retry_value < base:
            base = max(floor, retry_value)
            metrics["reason"] = "retry_lower_temp"
    # Final hard guard: never emit above the provider ceiling regardless of the
    # path taken above (belt-and-suspenders for the P0 emission-safety contract).
    if provider_max is not None and base > ceiling:
        base = ceiling
    metrics["applied"] = round(base, 4)
    return round(base, 4), metrics


__all__ = ["adaptive_temperature", "intent_temperature_floor_ceiling"]
