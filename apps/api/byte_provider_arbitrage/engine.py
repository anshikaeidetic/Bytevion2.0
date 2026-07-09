from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from byte_api.native_adapters import breaker_is_open

from byte_provider_arbitrage.viability import (
    ChannelHealth,
    effective_price,
    never_worse,
    viability_score,
)

_PROVIDER_HINTS: dict[str, str] = {
    "anthropic": "anthropic_direct",
    "bedrock": "aws_bedrock",
    "vertex": "gcp_vertex",
    "openai": "openai_direct",
    "azure": "azure_openai",
    "deepseek": "deepseek_direct",
    "google": "google_direct",
    "together": "together_ai",
    "fireworks": "fireworks_ai",
    "groq": "groq",
    "anyscale": "anyscale",
    "perplexity": "perplexity",
}

_CANONICAL_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"claude[- _]?4[- _.]?7[- _]?opus", re.I), "claude-4.7-opus"),
    (re.compile(r"claude[- _]?opus[- _.]?4[- _.]?7", re.I), "claude-4.7-opus"),
    (re.compile(r"claude[- _]?4[- _.]?6[- _]?sonnet", re.I), "claude-4.6-sonnet"),
    (re.compile(r"claude[- _]?sonnet[- _.]?4[- _.]?6", re.I), "claude-4.6-sonnet"),
    (re.compile(r"claude[- _]?4[- _.]?5[- _]?haiku", re.I), "claude-4.5-haiku"),
    (re.compile(r"claude[- _]?haiku[- _.]?4[- _.]?5", re.I), "claude-4.5-haiku"),
    (re.compile(r"claude[- _]?3[- _.]?5[- _]?sonnet", re.I), "claude-3.5-sonnet"),
    (re.compile(r"claude[- _]?3[- _.]?5[- _]?haiku", re.I), "claude-3.5-haiku"),
    (re.compile(r"claude[- _]?3[- _]?opus", re.I), "claude-3-opus"),
    (re.compile(r"gpt[- _]?5", re.I), "gpt-5"),
    (re.compile(r"gpt[- _]?4\.?1[- _]?mini", re.I), "gpt-4.1-mini"),
    (re.compile(r"gpt[- _]?4\.?1[- _]?nano", re.I), "gpt-4.1-nano"),
    (re.compile(r"gpt[- _]?4\.?1", re.I), "gpt-4.1"),
    (re.compile(r"gpt[- _]?4o[- _]?mini", re.I), "gpt-4o-mini"),
    (re.compile(r"gpt[- _]?4o", re.I), "gpt-4o"),
    (re.compile(r"o4[- _]?mini", re.I), "o4-mini"),
    (re.compile(r"o3[- _]?mini", re.I), "o3-mini"),
    (re.compile(r"o3[- _]?pro", re.I), "o3-pro"),
    (re.compile(r"\bo3\b", re.I), "o3"),
    (re.compile(r"\bo1\b", re.I), "o1"),
    (re.compile(r"gemini[- _]?2[- _.]?5[- _]?pro", re.I), "gemini-2.5-pro"),
    (re.compile(r"gemini[- _]?2[- _.]?5[- _]?flash", re.I), "gemini-2.5-flash"),
    (re.compile(r"gemini[- _]?2[- _.]?0[- _]?flash", re.I), "gemini-2.0-flash"),
    (re.compile(r"gemini[- _]?1[- _.]?5[- _]?pro", re.I), "gemini-1.5-pro"),
    (re.compile(r"gemini[- _]?1[- _.]?5[- _]?flash", re.I), "gemini-1.5-flash"),
    (re.compile(r"deepseek[- _]?v4[- _]?flash", re.I), "deepseek-v4-flash"),
    (re.compile(r"deepseek[- _]?v4[- _]?pro", re.I), "deepseek-v4-pro"),
    (re.compile(r"deepseek[- _]?v4", re.I), "deepseek-v4"),
    (re.compile(r"deepseek[- _]?v3", re.I), "deepseek-v3"),
    (re.compile(r"deepseek[- _]?r1", re.I), "deepseek-r1"),
    (re.compile(r"deepseek[- _]?chat", re.I), "deepseek-chat"),
    (re.compile(r"llama[- _]?4[- _]?maverick", re.I), "llama-4-maverick"),
    (re.compile(r"llama[- _]?4[- _]?scout", re.I), "llama-4-scout"),
    (re.compile(r"llama[- _]?3[- _.]?3[- _]?70b", re.I), "llama-3.3-70b"),
    (re.compile(r"llama[- _]?3[- _.]?1[- _]?405b", re.I), "llama-3.1-405b"),
    (re.compile(r"mistral[- _]?large", re.I), "mistral-large"),
    (re.compile(r"command[- _]?r[- _]?plus", re.I), "command-r-plus"),
    (re.compile(r"command[- _]?r\b", re.I), "command-r"),
    (re.compile(r"qwen[- _]?3[- _]?235b", re.I), "qwen-3-235b"),
    (re.compile(r"qwen[- _]?3[- _]?32b", re.I), "qwen-3-32b"),
]


@dataclass(frozen=True)
class ByteArbitrageResult:
    original_alias: str
    selected_alias: str
    canonical_model: str
    original_input_price: float
    original_output_price: float
    selected_input_price: float
    selected_output_price: float
    savings_pct: float
    provider_channel: str
    status: str
    candidates_evaluated: int
    # Best-execution (viability) fields. Defaults keep every existing positional/keyword
    # construction byte-identical: when the viability layer is inactive (health_by_alias is None)
    # these stay at their price-only defaults (viability 1.0 == "no adjustment", zero effective
    # prices, no drift) and arbitrage_metrics simply does not surface them.
    viability_score: float = 1.0
    effective_price: float = 0.0
    original_effective_price: float = 0.0
    quality_drift: float = 0.0


def _apply_equivalence_overrides(
    canonical: str,
    equivalence_overrides: dict[str, str] | None,
) -> str:
    """Remap a detected canonical name through a curated equivalence table, additively.

    ``equivalence_overrides`` maps a detected canonical -> a curated equivalence-group key. Two
    different canonicals that map to the SAME group key become true twins (they merge into one
    arbitrage group); a canonical that maps to a DISTINCT key (e.g. its own name plus a suffix)
    stays separate from lookalikes. Curation is the only source of merges/splits here: the table is
    applied on top of pattern detection and never auto-merges anything not explicitly listed, so an
    empty/missing table leaves behaviour byte-identical. Lookup is case-insensitive on the canonical;
    a non-dict table is ignored.
    """
    if not equivalence_overrides or not isinstance(equivalence_overrides, dict) or not canonical:
        return canonical
    override = equivalence_overrides.get(canonical)
    if override is None:
        override = equivalence_overrides.get(canonical.lower())
    if override is None:
        return canonical
    mapped = str(override).strip()
    return mapped.lower() if mapped else canonical


def canonical_model_name(
    model_ref: str,
    equivalence_overrides: dict[str, str] | None = None,
) -> str:
    if not model_ref:
        return ""
    cleaned = model_ref.strip()
    for prefix in ("models/", "anthropic.", "accounts/", "us.", "eu."):
        if cleaned.lower().startswith(prefix):
            cleaned = cleaned[len(prefix):]
    for prefix in ("fireworks/", "meta-llama/", "together/", "mistralai/"):
        if cleaned.lower().startswith(prefix):
            cleaned = cleaned[len(prefix):]

    for pattern, canonical in _CANONICAL_PATTERNS:
        if pattern.search(cleaned):
            return _apply_equivalence_overrides(canonical, equivalence_overrides)

    cleaned = re.sub(r"[-_]20\d{6,}", "", cleaned)
    cleaned = re.sub(r"[:@].*$", "", cleaned)
    cleaned = cleaned.strip("-_./")
    base = cleaned.lower() if cleaned else model_ref.lower()
    return _apply_equivalence_overrides(base, equivalence_overrides)


def detect_provider_channel(endpoint_url: str, adapter_profile: str) -> str:
    lowered = (endpoint_url or "").lower()
    profile = (adapter_profile or "").lower()

    # Provider hostnames are authoritative. Several providers expose an OpenAI-compatible
    # transport, so classifying by adapter shape first reports the wrong execution channel.
    if "bedrock" in lowered or "bedrock" in profile:
        return "aws_bedrock"
    if "vertex" in lowered or "aiplatform" in lowered:
        return "gcp_vertex"
    if "anthropic" in lowered:
        return "anthropic_direct"
    if "azure" in lowered:
        return "azure_openai"
    if "generativelanguage" in lowered:
        return "google_direct"
    if "deepseek" in lowered:
        return "deepseek_direct"
    if "together" in lowered:
        return "together_ai"
    if "fireworks" in lowered:
        return "fireworks_ai"
    if "groq" in lowered:
        return "groq"
    if "openai" in lowered:
        return "openai_direct"

    if profile == "byte_messages":
        return "anthropic_direct"
    if profile == "byte_generative":
        return "google_direct"
    if profile == "byte_reasoning":
        return "deepseek_direct"
    if profile in {"byte_compatible", "byte_private"}:
        return "openai_direct"

    return "unknown"


def build_arbitrage_registry(
    aliases: list[dict[str, Any]],
    equivalence_overrides: dict[str, str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    registry: dict[str, list[dict[str, Any]]] = {}
    for alias_info in aliases:
        model_ref = str(alias_info.get("model_ref") or "")
        canonical = canonical_model_name(model_ref, equivalence_overrides)
        if not canonical:
            continue
        entry = {
            "alias": str(alias_info.get("alias") or ""),
            "model_ref": model_ref,
            "canonical": canonical,
            "input_price": float(alias_info.get("input_price_per_million") or 0.0),
            "output_price": float(alias_info.get("output_price_per_million") or 0.0),
            "endpoint_url": str(alias_info.get("endpoint_url") or ""),
            "adapter_profile": str(alias_info.get("adapter_profile") or ""),
            "provider_channel": detect_provider_channel(
                str(alias_info.get("endpoint_url") or ""),
                str(alias_info.get("adapter_profile") or ""),
            ),
            "enabled": bool(alias_info.get("enabled", True)),
        }
        registry.setdefault(canonical, []).append(entry)
    return registry


def find_cheapest_channel(
    registry: dict[str, list[dict[str, Any]]],
    current_alias: str,
    current_model_ref: str,
    current_input_price: float,
    current_output_price: float,
    current_endpoint_url: str = "",
    current_adapter_profile: str = "",
    *,
    input_weight: float = 0.4,
    output_weight: float = 0.6,
    min_savings_pct: float = 0.02,
    health_by_alias: dict[str, ChannelHealth] | None = None,
    incumbent_health: ChannelHealth | None = None,
    viability_weights: dict[str, float] | None = None,
    floor_requests: int = 20,
    equivalence_overrides: dict[str, str] | None = None,
) -> ByteArbitrageResult:
    """Pick the best channel for a canonical model.

    Price-only mode (``health_by_alias is None``): byte-identical to the original heuristic -
    minimize the input/output-weighted price, gated by the breaker, enabled flag, and
    ``min_savings_pct``.

    Viability-weighted best-execution mode (``health_by_alias`` provided): rank candidates by
    viability-adjusted *effective* price (cheap-but-unhealthy loses to slightly-pricier-but-healthy),
    still require a real raw-dollar saving over ``min_savings_pct`` (the layer never spends MORE), and
    admit the winner ONLY if ``never_worse(best, incumbent)`` holds - otherwise hold the incumbent and
    report ``held_not_viable``. An under-observed candidate scores at the conservative parity prior and
    cannot clear the never-worse gate until it has passed the observation ``floor_requests``.

    ``equivalence_overrides`` (additive) curates true-twin merges / non-equivalent splits at
    canonicalisation time. ``viability_weights`` / ``floor_requests`` tune the viability scoring.
    """
    viability_active = health_by_alias is not None
    canonical = canonical_model_name(current_model_ref, equivalence_overrides)
    candidates = registry.get(canonical, [])
    current_channel = detect_provider_channel(current_endpoint_url, current_adapter_profile)

    # Resolve the incumbent's health once. When viability is active but the caller did not pass an
    # explicit incumbent_health, fall back to the current alias's entry in health_by_alias (may be
    # None, in which case the incumbent scores at the parity prior and the never-worse gate, which
    # requires a real incumbent, will hold).
    inc_health = incumbent_health
    if viability_active and inc_health is None and health_by_alias is not None:
        inc_health = health_by_alias.get(current_alias)
    incumbent_score = viability_score(
        inc_health, floor_requests=floor_requests, weights=viability_weights
    ) if viability_active else 1.0

    def _result(
        *,
        selected_alias: str,
        selected_input_price: float,
        selected_output_price: float,
        savings_pct: float,
        provider_channel: str,
        status: str,
        sel_score: float,
        sel_effective: float,
        sel_drift: float,
    ) -> ByteArbitrageResult:
        return ByteArbitrageResult(
            original_alias=current_alias,
            selected_alias=selected_alias,
            canonical_model=canonical,
            original_input_price=current_input_price,
            original_output_price=current_output_price,
            selected_input_price=selected_input_price,
            selected_output_price=selected_output_price,
            savings_pct=savings_pct,
            provider_channel=provider_channel,
            status=status,
            candidates_evaluated=len(candidates),
            viability_score=round(sel_score, 6),
            effective_price=round(sel_effective, 8),
            original_effective_price=round(current_effective, 8) if viability_active else 0.0,
            quality_drift=round(sel_drift, 6),
        )

    current_weighted = (current_input_price * input_weight) + (current_output_price * output_weight)
    current_effective = effective_price(current_weighted, incumbent_score) if viability_active else 0.0
    incumbent_drift = (
        float(inc_health.quality_drift or 0.0) if (viability_active and inc_health is not None) else 0.0
    )

    def _hold(status: str, savings: float = 0.0) -> ByteArbitrageResult:
        # Keep the incumbent: every selected_* field mirrors the current channel.
        return _result(
            selected_alias=current_alias,
            selected_input_price=current_input_price,
            selected_output_price=current_output_price,
            savings_pct=savings,
            provider_channel=current_channel,
            status=status,
            sel_score=incumbent_score,
            sel_effective=current_effective,
            sel_drift=incumbent_drift,
        )

    if len(candidates) < 2:
        return _hold("single_channel")

    if current_weighted <= 0:
        return _hold("zero_price")

    best = None
    best_input = 0.0
    best_output = 0.0
    best_weighted = current_weighted
    best_score = incumbent_score
    best_drift = 0.0
    # Ranking key: raw weighted price in price-only mode, viability-adjusted effective price when
    # viability is active. Either way the incumbent's own key is the bar to beat.
    best_key = current_effective if viability_active else current_weighted

    for candidate in candidates:
        if not candidate.get("enabled", True):
            continue
        # Skip providers with an open circuit breaker. An empty endpoint can't be
        # breaker-checked and can't be routed to, so skip it rather than letting a
        # tripped/unknown host be selected just because its price looks cheapest.
        _endpoint = candidate.get("endpoint_url") or candidate.get("base_url") or ""
        if not _endpoint or breaker_is_open(_endpoint):
            continue
        if candidate["alias"] == current_alias:
            continue
        c_input = float(candidate.get("input_price") or 0.0)
        c_output = float(candidate.get("output_price") or 0.0)
        if c_input <= 0 and c_output <= 0:
            continue
        c_weighted = (c_input * input_weight) + (c_output * output_weight)
        if viability_active:
            c_health = health_by_alias.get(str(candidate["alias"])) if health_by_alias is not None else None
            c_score = viability_score(c_health, floor_requests=floor_requests, weights=viability_weights)
            c_key = effective_price(c_weighted, c_score)
            c_drift = float(c_health.quality_drift or 0.0) if c_health is not None else 0.0
        else:
            c_score = 1.0
            c_key = c_weighted
            c_drift = 0.0
        if c_key < best_key:
            best_key = c_key
            best_weighted = c_weighted
            best_input = c_input
            best_output = c_output
            best_score = c_score
            best_drift = c_drift
            best = candidate

    if best is None:
        return _hold("current_is_cheapest")

    # Savings is always the real raw-dollar delta (never the effective price), so the dollar
    # guarantee the user is shown is honest and the layer never moves traffic to a pricier channel.
    savings_pct = max(0.0, (current_weighted - best_weighted) / current_weighted)
    if savings_pct < min_savings_pct:
        return _hold("below_threshold", savings=round(savings_pct, 6))

    if viability_active:
        # THE never-worse gate: only move once the winner is provably not materially worse than the
        # incumbent on quality, latency, and errors (and has cleared the observation floor).
        best_health = health_by_alias.get(str(best["alias"])) if health_by_alias is not None else None
        if not never_worse(best_health, inc_health, floor_requests=floor_requests):
            return _hold("held_not_viable", savings=round(savings_pct, 6))

    return _result(
        selected_alias=str(best["alias"]),
        selected_input_price=best_input,
        selected_output_price=best_output,
        savings_pct=round(savings_pct, 6),
        provider_channel=str(best.get("provider_channel") or "unknown"),
        status="arbitraged",
        sel_score=best_score,
        sel_effective=best_key if viability_active else 0.0,
        sel_drift=best_drift,
    )


def arbitrage_metrics(result: ByteArbitrageResult) -> dict[str, Any]:
    # ``viability_applied`` marks decisions that actually ran the best-execution layer: either an
    # effective price was computed (viability active) or the never-worse gate held the incumbent.
    # Price-only decisions carry zeroed viability fields, so the extra keys are inert there.
    viability_applied = (
        result.status == "held_not_viable"
        or result.effective_price > 0.0
        or result.original_effective_price > 0.0
    )
    return {
        "status": result.status,
        "canonical_model": result.canonical_model,
        "original_alias": result.original_alias,
        "selected_alias": result.selected_alias,
        "savings_pct": result.savings_pct,
        "provider_channel": result.provider_channel,
        "candidates_evaluated": result.candidates_evaluated,
        "input_price_delta": round(result.original_input_price - result.selected_input_price, 6),
        "output_price_delta": round(result.original_output_price - result.selected_output_price, 6),
        "viability_score": result.viability_score,
        "effective_price": result.effective_price,
        "original_effective_price": result.original_effective_price,
        "quality_drift": result.quality_drift,
        "viability_applied": viability_applied,
    }
