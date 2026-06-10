"""byte_prefix_forge engine purity tests: canonicalization, cost model, affinity, observations."""

from __future__ import annotations

from byte_prefix_forge import (
    ForgePolicy,
    canonicalize_tools,
    forge_observe_cached_tokens,
    forge_observed_cached_tokens,
    mutation_allowed,
    prefix_affinity_key,
    reset_forge_observations,
)


def test_canonicalize_tools_orders_by_name_and_key() -> None:
    tools = [
        {"type": "function", "function": {"name": "zeta", "parameters": {"b": 1, "a": 2}}},
        {"function": {"parameters": {"y": 0, "x": 1}, "name": "alpha"}, "type": "function"},
    ]
    canonical, metrics = canonicalize_tools(tools)
    assert metrics["changed"] is True
    assert [t["function"]["name"] for t in canonical] == ["alpha", "zeta"]
    assert list(canonical[0]["function"].keys()) == sorted(canonical[0]["function"].keys())
    again, again_metrics = canonicalize_tools(canonical)
    assert again == canonical and again_metrics["changed"] is False


def test_canonicalize_tools_makes_equal_catalogs_byte_equal() -> None:
    import json

    a = [{"type": "function", "function": {"name": "read", "parameters": {"path": {"type": "string"}, "limit": {"type": "integer"}}}}]
    b = [{"function": {"parameters": {"limit": {"type": "integer"}, "path": {"type": "string"}}, "name": "read"}, "type": "function"}]
    ca, _ = canonicalize_tools(a)
    cb, _ = canonicalize_tools(b)
    assert json.dumps(ca) == json.dumps(cb)


def test_canonicalize_tools_handles_empty_and_garbage() -> None:
    assert canonicalize_tools(None)[0] == []
    assert canonicalize_tools([])[0] == []
    weird, metrics = canonicalize_tools(["not-a-dict", {"name": "a"}])
    assert len(weird) == 2 and metrics["status"] == "canonical"


def test_mutation_allowed_on_cold_scope() -> None:
    allowed, reason, detail = mutation_allowed(predicted_savings_tokens=10, observed_cached_tokens=0.0)
    assert allowed and reason == "allowed"
    assert detail["forfeit_token_equivalent"] == 0.0


def test_mutation_held_when_cache_discount_dominates() -> None:
    allowed, reason, detail = mutation_allowed(predicted_savings_tokens=200, observed_cached_tokens=1000.0, cache_discount=0.1)
    assert not allowed and reason == "held_cache_coherence"
    assert detail["forfeit_token_equivalent"] == 900.0


def test_mutation_allowed_when_savings_dominate() -> None:
    allowed, _, _ = mutation_allowed(predicted_savings_tokens=950, observed_cached_tokens=1000.0, cache_discount=0.1)
    assert allowed


def test_prefix_affinity_key_stable_and_sensitive() -> None:
    messages = [{"role": "system", "content": "stable preamble"}, {"role": "user", "content": "turn"}]
    a = prefix_affinity_key(messages, model_ref="m1")
    assert a == prefix_affinity_key([dict(m) for m in messages], model_ref="m1")
    assert a != prefix_affinity_key(messages, model_ref="m2")
    assert a != prefix_affinity_key([{"role": "system", "content": "different"}, messages[1]], model_ref="m1")
    assert prefix_affinity_key(None) == prefix_affinity_key([])


def test_observation_registry_ewma_round_trip() -> None:
    reset_forge_observations()
    scope = "org1:alias1"
    assert forge_observed_cached_tokens(scope) == 0.0
    forge_observe_cached_tokens(scope, 1000)
    first = forge_observed_cached_tokens(scope)
    assert 0.0 < first <= 1000.0
    forge_observe_cached_tokens(scope, 1000)
    assert forge_observed_cached_tokens(scope) > first
    forge_observe_cached_tokens("", 500)  # no-op scope
    reset_forge_observations()
    assert forge_observed_cached_tokens(scope) == 0.0


def test_forge_policy_gating() -> None:
    assert ForgePolicy(mode="active").active
    assert ForgePolicy(mode="shadow").engaged and not ForgePolicy(mode="shadow").active
    assert not ForgePolicy(mode="off").engaged
    assert not ForgePolicy(mode="active", org_enabled=False).active
