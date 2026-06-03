from __future__ import annotations

import json
from typing import Any

from byte_api.byte_agentic.plan import build_call_dag


def _call(cid: str, name: str, args: Any) -> dict[str, Any]:
    """A tool call shaped like a provider emits. ``args`` may be a dict or a JSON string."""
    if isinstance(args, dict | list):
        raw: Any = json.dumps(args)
    else:
        raw = args
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": raw}}


def _ids(layers: list[list[dict[str, Any]]]) -> list[list[str]]:
    return [[c["id"] for c in layer] for layer in layers]


# ---------------------------------------------------------------------------
# No in-turn references => everything is independent (one parallelizable layer).
# ---------------------------------------------------------------------------


def test_no_refs_yields_single_parallel_layer() -> None:
    calls = [
        _call("c1", "read", {"path": "a"}),
        _call("c2", "weather", {"city": "Pune"}),
        _call("c3", "search", {"q": "byte"}),
    ]
    layers = build_call_dag(calls)
    assert len(layers) == 1
    assert _ids(layers) == [["c1", "c2", "c3"]]


def test_references_to_external_ids_are_ignored() -> None:
    # ``$ext`` names nothing in this turn, so it does not create an ordering edge.
    calls = [
        _call("c1", "read", {"path": "$ext"}),
        _call("c2", "weather", {"city": "Pune"}),
    ]
    layers = build_call_dag(calls)
    assert _ids(layers) == [["c1", "c2"]]


# ---------------------------------------------------------------------------
# Chained $id references => ordered layers, dependents strictly after their deps.
# ---------------------------------------------------------------------------


def test_chained_refs_produce_ordered_layers() -> None:
    # c2 needs c1; c3 needs c2 -> three single-call layers in order.
    calls = [
        _call("c1", "fetch", {"url": "x"}),
        _call("c2", "parse", {"html": "$c1"}),
        _call("c3", "summarize", {"text": "${c2}"}),
    ]
    layers = build_call_dag(calls)
    assert _ids(layers) == [["c1"], ["c2"], ["c3"]]


def test_fan_out_groups_independent_dependents_together() -> None:
    # c2 and c3 both depend only on c1; they share a layer and may run in parallel.
    calls = [
        _call("c1", "fetch", {"url": "x"}),
        _call("c2", "parseA", {"in": "$c1"}),
        _call("c3", "parseB", {"in": "${c1}"}),
    ]
    layers = build_call_dag(calls)
    assert _ids(layers) == [["c1"], ["c2", "c3"]]


def test_reference_nested_deep_in_arguments_is_detected() -> None:
    # The reference is buried inside a list inside a dict -> still found.
    calls = [
        _call("c1", "fetch", {"url": "x"}),
        _call("c2", "join", {"parts": ["static", {"v": "prefix-$c1-suffix"}]}),
    ]
    layers = build_call_dag(calls)
    assert _ids(layers) == [["c1"], ["c2"]]


def test_braced_and_bare_forms_both_work() -> None:
    calls = [
        _call("a1", "fetch", {}),
        _call("b2", "use_bare", {"x": "$a1"}),
        _call("c3", "use_braced", {"x": "${a1}"}),
    ]
    layers = build_call_dag(calls)
    assert _ids(layers) == [["a1"], ["b2", "c3"]]


def test_diamond_dependency_layers_correctly() -> None:
    # c1 -> {c2, c3} -> c4 (c4 needs both c2 and c3).
    calls = [
        _call("c1", "root", {}),
        _call("c2", "left", {"in": "$c1"}),
        _call("c3", "right", {"in": "$c1"}),
        _call("c4", "merge", {"a": "$c2", "b": "$c3"}),
    ]
    layers = build_call_dag(calls)
    assert _ids(layers) == [["c1"], ["c2", "c3"], ["c4"]]


def test_dict_args_not_just_json_strings() -> None:
    # arguments delivered as an already-decoded dict (not a JSON string).
    calls = [
        {"id": "c1", "function": {"name": "fetch", "arguments": {}}},
        {"id": "c2", "function": {"name": "use", "arguments": {"x": "$c1"}}},
    ]
    layers = build_call_dag(calls)
    assert _ids(layers) == [["c1"], ["c2"]]


# ---------------------------------------------------------------------------
# Cyclic / malformed / unsafe inputs => single flat fallback layer (never-worse).
# ---------------------------------------------------------------------------


def test_direct_cycle_falls_back_to_flat_layer() -> None:
    calls = [
        _call("c1", "a", {"x": "$c2"}),
        _call("c2", "b", {"x": "$c1"}),
    ]
    layers = build_call_dag(calls)
    assert len(layers) == 1
    assert _ids(layers) == [["c1", "c2"]]


def test_self_reference_falls_back_to_flat_layer() -> None:
    calls = [
        _call("c1", "a", {"x": "$c1"}),
        _call("c2", "b", {}),
    ]
    layers = build_call_dag(calls)
    assert _ids(layers) == [["c1", "c2"]]


def test_longer_cycle_falls_back() -> None:
    calls = [
        _call("c1", "a", {"x": "$c3"}),
        _call("c2", "b", {"x": "$c1"}),
        _call("c3", "c", {"x": "$c2"}),
    ]
    layers = build_call_dag(calls)
    assert _ids(layers) == [["c1", "c2", "c3"]]


def test_malformed_json_arguments_fall_back_safely() -> None:
    # c2 has unparseable JSON; the planner can't read its refs, so the whole turn
    # collapses to one flat layer rather than guessing.
    calls = [
        _call("c1", "a", {}),
        {"id": "c2", "function": {"name": "b", "arguments": "{not json"}},
    ]
    layers = build_call_dag(calls)
    # Both calls preserved, single layer => identical to today's one-batch behaviour.
    assert len(layers) == 1
    assert _ids(layers) == [["c1", "c2"]]


def test_missing_or_duplicate_ids_fall_back() -> None:
    no_id = [
        {"function": {"name": "a", "arguments": "{}"}},
        _call("c2", "b", {}),
    ]
    assert len(build_call_dag(no_id)) == 1

    dup = [
        _call("c1", "a", {}),
        _call("c1", "b", {}),
    ]
    layers = build_call_dag(dup)
    assert len(layers) == 1
    assert _ids(layers) == [["c1", "c1"]]


def test_deep_chain_past_cap_falls_back() -> None:
    # A linear chain deeper than the depth cap (6) collapses to one flat layer.
    n = 9
    calls = [_call("c0", "root", {})]
    for i in range(1, n):
        calls.append(_call(f"c{i}", f"step{i}", {"x": f"$c{i - 1}"}))
    layers = build_call_dag(calls)
    assert len(layers) == 1
    assert len(layers[0]) == n


def test_chain_at_cap_boundary_still_layers() -> None:
    # Exactly _MAX_DEPTH (6) layers is allowed; the planner returns the ordered chain.
    calls = [_call("c0", "root", {})]
    for i in range(1, 6):
        calls.append(_call(f"c{i}", f"step{i}", {"x": f"$c{i - 1}"}))
    layers = build_call_dag(calls)
    assert _ids(layers) == [["c0"], ["c1"], ["c2"], ["c3"], ["c4"], ["c5"]]


# ---------------------------------------------------------------------------
# Trivial shapes and purity.
# ---------------------------------------------------------------------------


def test_empty_and_single_call_return_one_layer() -> None:
    assert build_call_dag([]) == [[]]
    one = [_call("c1", "a", {})]
    assert _ids(build_call_dag(one)) == [["c1"]]


def test_non_dict_entries_fall_back() -> None:
    calls = [_call("c1", "a", {}), "not-a-call"]  # type: ignore[list-item]
    layers = build_call_dag(calls)  # type: ignore[arg-type]
    assert len(layers) == 1
    assert layers[0] == calls


def test_is_pure_does_not_mutate_input() -> None:
    calls = [
        _call("c1", "fetch", {}),
        _call("c2", "parse", {"x": "$c1"}),
    ]
    snapshot = json.dumps(calls, sort_keys=True)
    build_call_dag(calls)
    build_call_dag(calls)
    assert json.dumps(calls, sort_keys=True) == snapshot


def test_layers_partition_all_calls_exactly_once() -> None:
    calls = [
        _call("c1", "root", {}),
        _call("c2", "a", {"x": "$c1"}),
        _call("c3", "b", {"x": "$c1"}),
        _call("c4", "c", {"x": "$c2"}),
        _call("c5", "independent", {}),
    ]
    layers = build_call_dag(calls)
    flat_ids = [c["id"] for layer in layers for c in layer]
    assert sorted(flat_ids) == ["c1", "c2", "c3", "c4", "c5"]
    # Every dependent appears strictly after its dependency.
    position = {cid: i for i, layer in enumerate(layers) for cid in [c["id"] for c in layer]}
    assert position["c2"] > position["c1"]
    assert position["c3"] > position["c1"]
    assert position["c4"] > position["c2"]
