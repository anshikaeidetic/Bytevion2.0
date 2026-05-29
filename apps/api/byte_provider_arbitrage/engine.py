from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from byte_api.native_adapters import breaker_is_open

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


def canonical_model_name(model_ref: str) -> str:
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
            return canonical

    cleaned = re.sub(r"[-_]20\d{6,}", "", cleaned)
    cleaned = re.sub(r"[:@].*$", "", cleaned)
    cleaned = cleaned.strip("-_./")
    return cleaned.lower() if cleaned else model_ref.lower()


def detect_provider_channel(endpoint_url: str, adapter_profile: str) -> str:
    lowered = (endpoint_url or "").lower()
    profile = (adapter_profile or "").lower()

    if "bedrock" in lowered or "bedrock" in profile:
        return "aws_bedrock"
    if "vertex" in lowered or "aiplatform" in lowered:
        return "gcp_vertex"
    if "anthropic" in lowered or profile == "byte_messages":
        return "anthropic_direct"
    if "azure" in lowered:
        return "azure_openai"
    if "openai" in lowered or profile in {"byte_compatible", "byte_private"}:
        return "openai_direct"
    if "generativelanguage" in lowered or profile == "byte_generative":
        return "google_direct"
    if "deepseek" in lowered or profile == "byte_reasoning":
        return "deepseek_direct"
    if "together" in lowered:
        return "together_ai"
    if "fireworks" in lowered:
        return "fireworks_ai"
    if "groq" in lowered:
        return "groq"

    return "unknown"


def build_arbitrage_registry(
    aliases: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    registry: dict[str, list[dict[str, Any]]] = {}
    for alias_info in aliases:
        model_ref = str(alias_info.get("model_ref") or "")
        canonical = canonical_model_name(model_ref)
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
) -> ByteArbitrageResult:
    canonical = canonical_model_name(current_model_ref)
    candidates = registry.get(canonical, [])
    current_channel = detect_provider_channel(current_endpoint_url, current_adapter_profile)

    if len(candidates) < 2:
        return ByteArbitrageResult(
            original_alias=current_alias,
            selected_alias=current_alias,
            canonical_model=canonical,
            original_input_price=current_input_price,
            original_output_price=current_output_price,
            selected_input_price=current_input_price,
            selected_output_price=current_output_price,
            savings_pct=0.0,
            provider_channel=current_channel,
            status="single_channel",
            candidates_evaluated=len(candidates),
        )

    current_weighted = (current_input_price * input_weight) + (current_output_price * output_weight)
    if current_weighted <= 0:
        return ByteArbitrageResult(
            original_alias=current_alias,
            selected_alias=current_alias,
            canonical_model=canonical,
            original_input_price=current_input_price,
            original_output_price=current_output_price,
            selected_input_price=current_input_price,
            selected_output_price=current_output_price,
            savings_pct=0.0,
            provider_channel=current_channel,
            status="zero_price",
            candidates_evaluated=len(candidates),
        )

    best = None
    best_weighted = current_weighted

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
        if c_weighted < best_weighted:
            best_weighted = c_weighted
            best = candidate

    if best is None:
        return ByteArbitrageResult(
            original_alias=current_alias,
            selected_alias=current_alias,
            canonical_model=canonical,
            original_input_price=current_input_price,
            original_output_price=current_output_price,
            selected_input_price=current_input_price,
            selected_output_price=current_output_price,
            savings_pct=0.0,
            provider_channel=current_channel,
            status="current_is_cheapest",
            candidates_evaluated=len(candidates),
        )

    savings_pct = max(0.0, (current_weighted - best_weighted) / current_weighted)
    if savings_pct < min_savings_pct:
        return ByteArbitrageResult(
            original_alias=current_alias,
            selected_alias=current_alias,
            canonical_model=canonical,
            original_input_price=current_input_price,
            original_output_price=current_output_price,
            selected_input_price=current_input_price,
            selected_output_price=current_output_price,
            savings_pct=round(savings_pct, 6),
            provider_channel=current_channel,
            status="below_threshold",
            candidates_evaluated=len(candidates),
        )

    return ByteArbitrageResult(
        original_alias=current_alias,
        selected_alias=str(best["alias"]),
        canonical_model=canonical,
        original_input_price=current_input_price,
        original_output_price=current_output_price,
        selected_input_price=float(best.get("input_price") or 0.0),
        selected_output_price=float(best.get("output_price") or 0.0),
        savings_pct=round(savings_pct, 6),
        provider_channel=str(best.get("provider_channel") or "unknown"),
        status="arbitraged",
        candidates_evaluated=len(candidates),
    )


def arbitrage_metrics(result: ByteArbitrageResult) -> dict[str, Any]:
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
    }
