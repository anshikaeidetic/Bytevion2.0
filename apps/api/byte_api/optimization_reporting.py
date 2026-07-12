from __future__ import annotations

import json
from typing import Any

from .exact_optimization import METHOD_REGISTRY

_GRAPH_FIELDS = (
    "state_nodes",
    "delta_nodes",
    "checkpoint_nodes",
    "anchored_blocks",
    "verified_reconstructions",
)


def _empty_rollup(method_id: str, label: str) -> dict[str, Any]:
    return {
        "method_id": method_id,
        "label": label,
        "eligible_requests": 0,
        "applied_requests": 0,
        "measured_savings_usd": 0.0,
        "physical_input_tokens_removed": 0,
        "cache_skipped_input_tokens": 0,
        "provider_cached_input_tokens": 0,
        "provider_cache_write_input_tokens": 0,
        "overhead_ms": 0.0,
        **{field: 0 for field in _GRAPH_FIELDS},
    }


def _telemetry(value: str) -> dict[str, Any]:
    try:
        decoded = json.loads(value or "{}")
    except json.JSONDecodeError:
        return {}
    return decoded if isinstance(decoded, dict) else {}


def _add_effect(rollup: dict[str, Any], effect: Any) -> None:
    rollup["eligible_requests"] += int(effect.eligibility_state == "eligible")
    rollup["applied_requests"] += int(bool(effect.applied))
    if (
        effect.measurement_basis
        in {
            "provider_counted_counterfactual",
            "provider_usage_delta",
            "cache_skipped",
            "paired_certified",
            "external_billing_reconciled",
        }
        and effect.usage_state == "trusted"
    ):
        rollup["measured_savings_usd"] += float(effect.measured_savings_usd or 0.0)
    for field in (
        "physical_input_tokens_removed",
        "cache_skipped_input_tokens",
        "provider_cached_input_tokens",
        "provider_cache_write_input_tokens",
    ):
        rollup[field] += int(getattr(effect, field) or 0)
    rollup["overhead_ms"] += float(effect.overhead_ms or 0.0)
    telemetry = _telemetry(effect.telemetry_json)
    for field in _GRAPH_FIELDS:
        rollup[field] += max(0, int(telemetry.get(field) or 0))


def rollup_method_effects(effects: list[Any]) -> list[dict[str, Any]]:
    rollups = {
        method_id: _empty_rollup(method_id, spec.label)
        for method_id, spec in METHOD_REGISTRY.items()
    }
    for effect in effects:
        rollup = rollups.get(effect.method_id)
        if rollup is not None:
            _add_effect(rollup, effect)
    return list(rollups.values())
