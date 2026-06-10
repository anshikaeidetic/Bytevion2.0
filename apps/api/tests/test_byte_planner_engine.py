"""Unit tests for the PURE BAWP cost engine (byte_planner.engine).

No DB, no I/O: the engine's DB reads are injected, so every never-worse invariant + the determinism of
the decompose/plan_hash is exercised here in isolation. These cover the mandated cases: decompose
determinism (reproducible plan_hash), cost_node single-cache-discount (BLOCKING-2), baseline absolute
cost (BLOCKING-3), and plan never-worse vs baseline (choose returns the baseline on a regression).
"""

from __future__ import annotations

from byte_api.byte_planner import engine as pe
from byte_api.byte_utils import byte_dominance_status


def _cold(
    *,
    cost_delta: float = -0.001,
    latency_delta: int = -50,
    tokens_saved: int = 40,
    cache: float = 0.0,
    alias: str = "eff",
    lane: str = "efficiency",
    work_class_hash: str = "wch",
    baseline_cost: float = 0.01,
    baseline_latency: int = 400,
) -> dict:
    return {
        "selected_alias": alias,
        "selected_lane": lane,
        "layer_plan": {"response_cache": True},
        "projected_cost_delta_usd": cost_delta,
        "projected_latency_delta_ms": latency_delta,
        "projected_tokens_saved": tokens_saved,
        "cache_hit_probability": cache,
        "work_class_hash": work_class_hash,
        "prompt_tokens": 100,
        "expected_output_tokens": 50,
        "baseline_cost_usd": baseline_cost,
        "baseline_latency_ms": baseline_latency,
    }


# ---------------------------------------------------------------------------
# decompose determinism + reproducible plan_hash
# ---------------------------------------------------------------------------


def test_decompose_is_deterministic_and_plan_hash_reproducible() -> None:
    task = "Refactor the auth module and update its tests across all files"
    dets = ["path:/app/auth.py", "path:/app/tests/test_auth.py"]
    nodes_a = pe.decompose(task, determinant_variables=dets, max_parallel=8)
    nodes_b = pe.decompose(task, determinant_variables=dets, max_parallel=8)
    # Identical structure each run.
    assert [n.node_id for n in nodes_a] == [n.node_id for n in nodes_b]
    assert [n.kind for n in nodes_a] == [n.kind for n in nodes_b]
    assert [n.depends_on for n in nodes_a] == [n.depends_on for n in nodes_b]
    # Reproducible plan hash over the same task + node set.
    assert pe.plan_hash_for(task, nodes_a) == pe.plan_hash_for(task, nodes_b)
    # A different task yields a different hash.
    other = pe.decompose("Just answer a single question", determinant_variables=[], max_parallel=8)
    assert pe.plan_hash_for("Just answer a single question", other) != pe.plan_hash_for(task, nodes_a)


def test_decompose_single_step_degrades_to_one_node() -> None:
    nodes = pe.decompose("hi", determinant_variables=[], max_parallel=8)
    assert len(nodes) == 1
    assert nodes[0].node_id == "n0"
    assert nodes[0].kind == pe.NODE_KIND_ROUTE
    assert nodes[0].depends_on == ()


def test_decompose_fanout_shape_and_max_parallel_clamp() -> None:
    task = "Run the test suite across all services and modules and reduce the results"
    # max_parallel=2 clamps the branch fan-out.
    nodes = pe.decompose(task, determinant_variables=["path:/a", "path:/b", "version:1.2.3"], max_parallel=2)
    kinds = [n.kind for n in nodes]
    assert pe.NODE_KIND_FANOUT in kinds
    assert pe.NODE_KIND_REDUCE in kinds
    branches = [n for n in nodes if n.kind == pe.NODE_KIND_FANOUT]
    assert len(branches) <= 2
    # The reduce node depends on every branch.
    reduce_node = next(n for n in nodes if n.kind == pe.NODE_KIND_REDUCE)
    assert set(reduce_node.depends_on) == {b.node_id for b in branches}
    # Every branch depends on the lead node.
    assert all(b.depends_on == ("n0",) for b in branches)


def test_decompose_non_mcp_max_parallel_one_has_no_fanout() -> None:
    task = "Run the test suite across all services and modules"
    nodes = pe.decompose(task, determinant_variables=["path:/a", "path:/b"], max_parallel=1)
    # With max_parallel=1 a fan-out task still produces a valid linear plan, never fan-out nodes the
    # executor cannot run.
    assert all(n.kind != pe.NODE_KIND_FANOUT for n in nodes)
    assert len(nodes) >= 1


# ---------------------------------------------------------------------------
# cost_node: calibrated vs cold + single cache discount (BLOCKING-2)
# ---------------------------------------------------------------------------


def test_cost_node_cold_below_floor_uses_projection_labelled_cold() -> None:
    node = pe.PlanNode(node_id="n0", kind=pe.NODE_KIND_ROUTE, depends_on=(), subtask_text="t")
    calibration = {"count": 2, "avg_cost_delta_usd": -0.005, "avg_latency_delta_ms": -100, "avg_tokens_saved": 80, "cache_hit_rate": 0.5}
    costed = pe.cost_node(node, work_class_hash="wch", calibration=calibration, cold_estimate=_cold(cost_delta=-0.001), evidence_floor=5)
    # Below the floor (count 2 < 5): the cold projection wins, labelled cold.
    assert costed.cost_model_source == "cold"
    assert costed.projected_cost_delta_usd == -0.001
    assert costed.evidence_n == 2


def test_cost_node_calibrated_uses_average_actuals() -> None:
    node = pe.PlanNode(node_id="n0", kind=pe.NODE_KIND_ROUTE, depends_on=(), subtask_text="t")
    calibration = {"count": 10, "avg_cost_delta_usd": -0.005, "avg_latency_delta_ms": -100, "avg_tokens_saved": 80, "cache_hit_rate": 0.3}
    costed = pe.cost_node(node, work_class_hash="wch", calibration=calibration, cold_estimate=_cold(cost_delta=-0.001), evidence_floor=5)
    # At/above the floor the realized average wins.
    assert costed.cost_model_source == "calibrated"
    assert costed.projected_cost_delta_usd == -0.005
    assert costed.projected_latency_delta_ms == -100
    assert costed.projected_tokens_saved == 80
    assert costed.evidence_n == 10


def test_cost_node_single_cache_discount_no_double_count() -> None:
    """BLOCKING-2: the calibrated average is the cost - it is NOT multiplied again by (1 - p_hit).
    The reported cost equals the average actual exactly even with a 70% historical hit rate, and the
    cache_hit_probability is surfaced as the historical RATE (informational), not a second discount."""
    node = pe.PlanNode(node_id="n0", kind=pe.NODE_KIND_ROUTE, depends_on=(), subtask_text="t")
    avg_cost = -0.004
    calibration = {"count": 20, "avg_cost_delta_usd": avg_cost, "avg_latency_delta_ms": -60, "avg_tokens_saved": 70, "cache_hit_rate": 0.7}
    costed = pe.cost_node(node, work_class_hash="wch", calibration=calibration, cold_estimate=_cold(), evidence_floor=5)
    # Exactly the average - no extra (1 - 0.7) = 0.3 multiplier was applied.
    assert costed.projected_cost_delta_usd == avg_cost
    assert abs(costed.cache_hit_probability - 0.7) < 1e-9


# ---------------------------------------------------------------------------
# baseline absolute cost (BLOCKING-3)
# ---------------------------------------------------------------------------


def test_cost_baseline_is_absolute_sum_not_zero_delta() -> None:
    """BLOCKING-3: the baseline is the SUM of each node's absolute baseline cost (prompt*in +
    expected_out*out over 1e6 at strong prices), NOT a zero-delta direct decision."""
    n0 = pe.PlannedNode(
        node_id="n0", kind=pe.NODE_KIND_ROUTE, depends_on=(), work_class_hash="w", selected_alias="eff",
        selected_lane="efficiency", layer_plan={}, projected_cost_delta_usd=-0.001, projected_latency_delta_ms=-10,
        cache_hit_probability=0.0, evidence_n=0, cost_model_source="cold", baseline_cost_usd=0.02, baseline_latency_ms=300,
        projected_tokens_saved=10,
    )
    n1 = pe.PlannedNode(
        node_id="n1", kind=pe.NODE_KIND_ROUTE, depends_on=("n0",), work_class_hash="w", selected_alias="eff",
        selected_lane="efficiency", layer_plan={}, projected_cost_delta_usd=-0.002, projected_latency_delta_ms=-20,
        cache_hit_probability=0.0, evidence_n=0, cost_model_source="cold", baseline_cost_usd=0.03, baseline_latency_ms=200,
        projected_tokens_saved=20,
    )
    base_cost, base_latency = pe.cost_baseline([n0, n1])
    assert base_cost == round(0.02 + 0.03, 8)
    assert base_cost > 0.0  # absolute, not zero
    # Baseline runs serially: latencies sum.
    assert base_latency == 300 + 200


def test_cost_plan_latency_is_critical_path_not_serial_sum() -> None:
    # Fan-out: n1 and n2 both depend on n0 and run in parallel, so the plan latency is the longest
    # path (n0 + max(n1, n2)), NOT n0 + n1 + n2.
    n0 = pe.PlannedNode("n0", pe.NODE_KIND_ROUTE, (), "w", "eff", "efficiency", {}, 0.0, 0, 0.0, 0, "cold", 0.0, 100, 0)
    n1 = pe.PlannedNode("n1", pe.NODE_KIND_FANOUT, ("n0",), "w", "eff", "efficiency", {}, 0.0, 0, 0.0, 0, "cold", 0.0, 80, 0)
    n2 = pe.PlannedNode("n2", pe.NODE_KIND_FANOUT, ("n0",), "w", "eff", "efficiency", {}, 0.0, 0, 0.0, 0, "cold", 0.0, 50, 0)
    _cost, latency, _saved = pe.cost_plan([n0, n1, n2])
    assert latency == 100 + 80  # critical path, not 100+80+50


# ---------------------------------------------------------------------------
# choose: never-worse vs baseline
# ---------------------------------------------------------------------------


def test_choose_returns_optimized_plan_when_cheaper() -> None:
    # The plan saves vs the absolute baseline -> the optimized plan is kept.
    node = pe.PlannedNode(
        node_id="n0", kind=pe.NODE_KIND_ROUTE, depends_on=(), work_class_hash="w", selected_alias="eff",
        selected_lane="efficiency", layer_plan={"response_cache": True}, projected_cost_delta_usd=-0.005,
        projected_latency_delta_ms=-100, cache_hit_probability=0.2, evidence_n=10, cost_model_source="calibrated",
        baseline_cost_usd=0.02, baseline_latency_ms=400, projected_tokens_saved=60,
    )
    result = pe.choose([node], plan_hash="h", dominance_fn=byte_dominance_status, quality_state="held")
    assert result.chosen_baseline is False
    # projected (0.02 - 0.005 = 0.015) < baseline (0.02).
    assert result.projected_cost_usd < result.baseline_cost_usd
    assert result.dominance_status in {"dominant", "partial", "neutral"}
    assert result.cost_model_source == "calibrated"
    assert result.min_evidence_n == 10


def test_choose_falls_back_to_baseline_when_plan_regresses() -> None:
    """Never-worse: a plan that is MORE expensive AND slower than the absolute baseline is regressed,
    so choose returns the baseline rendered as a plan (projected == baseline, worst case == today)."""
    node = pe.PlannedNode(
        node_id="n0", kind=pe.NODE_KIND_ROUTE, depends_on=(), work_class_hash="w", selected_alias="eff",
        selected_lane="efficiency", layer_plan={"response_cache": True}, projected_cost_delta_usd=+0.01,
        projected_latency_delta_ms=+200, cache_hit_probability=0.0, evidence_n=10, cost_model_source="calibrated",
        baseline_cost_usd=0.02, baseline_latency_ms=400, projected_tokens_saved=0,
    )
    result = pe.choose([node], plan_hash="h", dominance_fn=byte_dominance_status, quality_state="held")
    assert result.chosen_baseline is True
    assert result.degraded_reason == "plan_regressed_vs_baseline"
    # The emitted plan now equals the baseline (no claimed saving).
    assert result.projected_cost_usd == result.baseline_cost_usd
    assert result.projected_latency_ms == result.baseline_latency_ms
    assert result.dominance_status == "neutral"
    # The fallback nodes carry no projected delta.
    assert all(n.projected_cost_delta_usd == 0.0 for n in result.nodes)
    assert all(n.selected_lane == pe.LANE_PRECISION for n in result.nodes)


def test_choose_cost_model_source_mixed() -> None:
    calibrated = pe.PlannedNode("n0", pe.NODE_KIND_ROUTE, (), "w", "eff", "efficiency", {}, -0.001, -10, 0.0, 9, "calibrated", 0.02, 100, 5)
    cold = pe.PlannedNode("n1", pe.NODE_KIND_ROUTE, ("n0",), "w", "eff", "efficiency", {}, -0.001, -10, 0.0, 1, "cold", 0.02, 100, 5)
    result = pe.choose([calibrated, cold], plan_hash="h", dominance_fn=byte_dominance_status, quality_state="held")
    assert result.cost_model_source == "mixed"
    # min evidence across nodes.
    assert result.min_evidence_n == 1


# ---------------------------------------------------------------------------
# E14: projected cost is based on the SELECTED alias's prices (+delta);
# the strong-alias baseline stays comparator-only.
# ---------------------------------------------------------------------------


def test_cost_node_carries_selected_cost_from_cold_estimate() -> None:
    node = pe.PlanNode(node_id="n0", kind=pe.NODE_KIND_ROUTE, depends_on=(), subtask_text="t")
    cold = _cold(baseline_cost=0.02)
    cold["selected_cost_usd"] = 0.004
    costed = pe.cost_node(node, work_class_hash="wch", calibration=None, cold_estimate=cold, evidence_floor=5)
    assert costed.selected_cost_usd == 0.004
    assert costed.baseline_cost_usd == 0.02


def test_cost_plan_projects_from_selected_alias_not_strong_baseline() -> None:
    """A node the dry-run routed to a CHEAP alias must project that alias's dollars (+delta), not
    the strong baseline's. Before the fix the projected cost was baseline + delta = 0.019, erasing
    the routing savings entirely."""
    node = pe.PlannedNode(
        node_id="n0", kind=pe.NODE_KIND_ROUTE, depends_on=(), work_class_hash="w", selected_alias="eff",
        selected_lane="efficiency", layer_plan={}, projected_cost_delta_usd=-0.001, projected_latency_delta_ms=0,
        cache_hit_probability=0.0, evidence_n=0, cost_model_source="cold",
        baseline_cost_usd=0.02, baseline_latency_ms=100, projected_tokens_saved=0,
        selected_cost_usd=0.004,
    )
    proj_cost, _latency, _saved = pe.cost_plan([node])
    assert proj_cost == round(0.004 - 0.001, 8)
    # The baseline comparator is untouched by the selected-cost projection.
    base_cost, _bl = pe.cost_baseline([node])
    assert base_cost == 0.02
    result = pe.choose([node], plan_hash="h", dominance_fn=byte_dominance_status, quality_state="held")
    assert result.projected_cost_usd == round(0.004 - 0.001, 8)
    assert result.baseline_cost_usd == 0.02


def test_cost_plan_without_selected_cost_falls_back_to_baseline() -> None:
    # An orchestrator that supplies no selected cost keeps the pre-fix projection exactly.
    node = pe.PlannedNode(
        node_id="n0", kind=pe.NODE_KIND_ROUTE, depends_on=(), work_class_hash="w", selected_alias="eff",
        selected_lane="efficiency", layer_plan={}, projected_cost_delta_usd=-0.001, projected_latency_delta_ms=0,
        cache_hit_probability=0.0, evidence_n=0, cost_model_source="cold",
        baseline_cost_usd=0.02, baseline_latency_ms=100, projected_tokens_saved=0,
    )
    proj_cost, _latency, _saved = pe.cost_plan([node])
    assert proj_cost == round(0.02 - 0.001, 8)


def test_choose_baseline_fallback_keeps_projected_equal_to_baseline_with_selected_cost() -> None:
    # Regressed plan -> baseline rendered as plan. The rendered nodes run the strong alias
    # directly, so projected == baseline even though the optimized node carried a selected cost.
    node = pe.PlannedNode(
        node_id="n0", kind=pe.NODE_KIND_ROUTE, depends_on=(), work_class_hash="w", selected_alias="eff",
        selected_lane="efficiency", layer_plan={}, projected_cost_delta_usd=+0.05, projected_latency_delta_ms=+500,
        cache_hit_probability=0.0, evidence_n=0, cost_model_source="cold",
        baseline_cost_usd=0.02, baseline_latency_ms=100, projected_tokens_saved=0,
        selected_cost_usd=0.04,
    )
    result = pe.choose([node], plan_hash="h", dominance_fn=byte_dominance_status, quality_state="held")
    assert result.chosen_baseline is True
    assert result.projected_cost_usd == result.baseline_cost_usd == 0.02
