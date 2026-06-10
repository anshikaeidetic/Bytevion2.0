"""BAWP pure engine - the cost-based query optimizer for an agent's whole LLM workload.

This module is PURE: it imports no ORM and performs no I/O. Every database read (calibrated ledger
stats, cold-path triad evidence, alias prices, enabled layers, cache-hit rate) is supplied by the
caller (``services.py``) as an injected callable or a plain value, so the engine stays unit-testable
and the never-worse math is auditable in isolation.

Pipeline
========
1. ``decompose(task, ...)`` turns a task into a small linear + fan-out DAG (no arbitrary graphs -
   matching the agentic loop's max_parallel). The subtask counter is DETERMINISTIC over the task's
   ``build_work_identity`` determinant variables, so the same task always yields the same node set and
   therefore the same ``plan_hash`` (reproducible).
2. ``cost_node(node, calibration, cold_estimate)`` costs ONE node: the average of the paired
   ACTUAL deltas over this org's ByteTriadLedger rows for the node's ``work_class_hash`` once the
   sample count clears the floor (``calibrated``), else the cold ``estimate_triad_decision`` projection
   (``cold``, labelled ``estimated``). BLOCKING-2: exactly ONE cache discount - the calibrated actuals
   already embody realized cache hits, so no extra ``(1 - p_hit)`` multiplier is applied; the cold
   projection likewise carries a single projected delta. ``cache_hit_probability`` is reported as the
   historical hit RATE (informational), never used to re-discount.
3. ``cost_plan(nodes)`` = summed projected cost delta + longest-path (critical-path) latency over the
   DAG, so parallel fan-out nodes overlap in time.
4. ``cost_baseline(...)`` = the ABSOLUTE baseline cost (BLOCKING-3): for each node,
   ``prompt_tokens * in_price + expected_output_tokens * out_price`` over 1e6 using the node's triad
   evidence token counts and the STRONG alias's prices, layers off, executed SERIALLY. This is the
   "what today costs" figure, NOT the zero-delta direct triad decision.
5. ``choose(...)`` compares the rendered plan against that absolute baseline with the production
   never-worse oracle; if the plan is ``regressed`` vs baseline it RETURNS the baseline plan, so the
   worst case is exactly today.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

# Mirror the agentic loop's default fan-out cap (byte_agentic/loop.py:run_agentic_loop max_parallel=8)
# so a planned fan-out never claims more parallelism than the executor can actually run.
DEFAULT_MAX_PARALLEL = 8

# Node kinds in the linear + fan-out DAG. ``route`` = a single routed step; ``fanout`` = one of N
# independent steps that run concurrently; ``reduce`` = the join that depends on the fan-out.
NODE_KIND_ROUTE = "route"
NODE_KIND_FANOUT = "fanout"
NODE_KIND_REDUCE = "reduce"

# Selected-lane labels (LOW): a node either runs the precision (strong) or efficiency (weak) lane.
LANE_PRECISION = "precision"
LANE_EFFICIENCY = "efficiency"

# Fan-out keywords: a task that explicitly asks for repetition/breadth across files/modules/tests is
# decomposed into parallel subtasks. Deterministic and order-free (a frozenset membership test).
_FANOUT_KEYWORDS = frozenset({
    "each", "every", "all", "across", "multiple", "several", "files", "modules",
    "endpoints", "services", "tests", "functions", "components", "packages",
})

# How many fan-out branches a multi-target task expands to, before the max_parallel clamp. Kept small
# and deterministic; the real executor still runs at most ``max_parallel`` of them at once.
_FANOUT_BRANCH_HINT = 3


def _tokens(text: str) -> list[str]:
    out: list[str] = []
    word: list[str] = []
    for ch in text.lower():
        if ch.isalnum() or ch == "_":
            word.append(ch)
        elif word:
            out.append("".join(word))
            word = []
    if word:
        out.append("".join(word))
    return out


@dataclass(frozen=True)
class PlanNode:
    """A pre-cost node in the decomposed DAG. ``determinant_variables`` is the deterministic slice of
    the task's work-identity determinants this node owns (the reproducibility seed). ``messages`` is
    the per-node prompt the cost model + dry-run route consume."""

    node_id: str
    kind: str
    depends_on: tuple[str, ...]
    subtask_text: str
    determinant_variables: tuple[str, ...] = ()

    def messages(self) -> list[dict[str, Any]]:
        return [{"role": "user", "content": self.subtask_text}]


@dataclass(frozen=True)
class PlannedNode:
    """A costed node: the structural ``PlanNode`` plus the chosen alias/lane, the projected per-node
    deltas, the per-node layer plan, the calibration evidence count, and the cost-model source for
    THIS node (``calibrated`` or ``cold``/``estimated``)."""

    node_id: str
    kind: str
    depends_on: tuple[str, ...]
    work_class_hash: str
    selected_alias: str
    selected_lane: str
    layer_plan: dict[str, bool]
    projected_cost_delta_usd: float
    projected_latency_delta_ms: int
    cache_hit_probability: float
    evidence_n: int
    cost_model_source: str
    # Absolute per-node figures used to render the baseline (BLOCKING-3) and the projected absolute
    # cost/latency. Not surfaced in the node IR; the plan-level projected/baseline totals are.
    baseline_cost_usd: float = 0.0
    baseline_latency_ms: int = 0
    projected_tokens_saved: int = 0
    # Absolute direct cost of THIS node on the alias the dry-run route actually SELECTED (its own
    # prices), the base the projected deltas apply to. The strong-alias ``baseline_cost_usd`` is the
    # comparator ONLY — projecting deltas off it erased the routing savings whenever a node routed
    # to a cheaper alias. 0.0 (orchestrator did not supply it) falls back to the baseline figure.
    selected_cost_usd: float = 0.0

    def to_ir(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "depends_on": list(self.depends_on),
            "kind": self.kind,
            "work_class_hash": self.work_class_hash,
            "selected_alias": self.selected_alias,
            "selected_lane": self.selected_lane,
            "layer_plan": dict(self.layer_plan),
            "projected_cost_delta_usd": round(float(self.projected_cost_delta_usd), 8),
            "projected_latency_delta_ms": int(self.projected_latency_delta_ms),
            "cache_hit_probability": round(float(self.cache_hit_probability), 5),
            "evidence_n": int(self.evidence_n),
            "cost_model_source": self.cost_model_source,
        }


@dataclass(frozen=True)
class PlanResult:
    """The fully costed plan: the chosen nodes, the rolled-up projected vs baseline economics, the
    overall cost-model source (calibrated|cold|mixed), the minimum evidence count across nodes, and
    the never-worse dominance verdict vs the rendered baseline."""

    nodes: tuple[PlannedNode, ...]
    plan_hash: str
    cost_model_source: str
    min_evidence_n: int
    projected_cost_usd: float
    projected_latency_ms: int
    projected_tokens_saved: int
    baseline_cost_usd: float
    baseline_latency_ms: int
    dominance_status: str
    chosen_baseline: bool = False
    degraded_reason: str = ""

    def node_irs(self) -> list[dict[str, Any]]:
        return [node.to_ir() for node in self.nodes]


# ---------------------------------------------------------------------------
# 1. decompose - deterministic linear + fan-out DAG
# ---------------------------------------------------------------------------


def _subtask_counter(task: str, determinant_variables: list[str]) -> int:
    """Deterministic subtask count for a task. Driven by the task's determinant variables (the same
    ones ``build_work_identity`` extracts) plus a stable structural read of the task text, so the same
    task always decomposes the same way and the plan_hash is reproducible. Never zero (>=1)."""
    text = task or ""
    words = _tokens(text)
    word_set = set(words)
    # A task that names many concrete determinants (paths/versions/numbers) or uses breadth keywords
    # is genuinely multi-step. Count determinant kinds + breadth keywords, deterministically.
    determinant_kinds = {item.split(":", 1)[0] for item in determinant_variables}
    fanout_hits = len(word_set & _FANOUT_KEYWORDS)
    # Structural signal: line/sentence breaks suggest enumerated steps.
    line_breaks = text.count("\n")
    steps = 1
    if fanout_hits >= 1 or len(determinant_variables) >= 2:
        steps += 1
    if len(determinant_kinds) >= 3 or line_breaks >= 3 or len(words) >= 80:
        steps += 1
    return max(1, steps)


def _is_fanout(task: str) -> bool:
    return bool(set(_tokens(task or "")) & _FANOUT_KEYWORDS)


def _determinants_for_index(determinant_variables: list[str], index: int, total: int) -> tuple[str, ...]:
    """Deterministically slice the ordered determinant variables across ``total`` nodes so each node
    owns a stable, reproducible subset (round-robin by sorted order). Empty determinants -> ()."""
    if not determinant_variables or total <= 0:
        return ()
    ordered = sorted(determinant_variables)
    return tuple(value for i, value in enumerate(ordered) if i % total == index)


def decompose(task: str, *, determinant_variables: list[str] | None = None, max_parallel: int = DEFAULT_MAX_PARALLEL) -> list[PlanNode]:
    """Compile ``task`` into a linear + fan-out DAG (no arbitrary graphs). Deterministic: the node
    count, ids, ordering, and per-node determinant slices depend only on the task text + its
    determinant variables, so re-running yields an identical structure (and plan_hash).

    Shapes:
      * 1 step  -> a single ``route`` node.
      * linear  -> N ``route`` nodes chained n0 -> n1 -> ... (each depends on the prior).
      * fan-out -> a lead ``route`` node, then ``fanout`` branches all depending on the lead, then a
        ``reduce`` node depending on every branch. Branch count is clamped to ``max_parallel``.
    Always returns at least one node (degrade gracefully, never fabricate)."""
    determinant_variables = list(determinant_variables or [])
    steps = _subtask_counter(task, determinant_variables)
    cap = max(1, int(max_parallel or DEFAULT_MAX_PARALLEL))

    if steps <= 1:
        return [PlanNode(
            node_id="n0",
            kind=NODE_KIND_ROUTE,
            depends_on=(),
            subtask_text=task or "",
            determinant_variables=_determinants_for_index(determinant_variables, 0, 1),
        )]

    # Fan-out is only emitted when the executor can actually run >=2 branches concurrently. When
    # max_parallel < 2 (e.g. a non-MCP / serial org), fall through to a linear chain - never fabricate
    # parallel branches that cannot run.
    if _is_fanout(task) and cap >= 2:
        branches = min(cap, max(2, _FANOUT_BRANCH_HINT if steps >= 3 else 2))
        total = branches + 2  # lead + branches + reduce
        nodes: list[PlanNode] = [PlanNode(
            node_id="n0",
            kind=NODE_KIND_ROUTE,
            depends_on=(),
            subtask_text=task or "",
            determinant_variables=_determinants_for_index(determinant_variables, 0, total),
        )]
        branch_ids: list[str] = []
        for b in range(branches):
            nid = f"n{b + 1}"
            branch_ids.append(nid)
            nodes.append(PlanNode(
                node_id=nid,
                kind=NODE_KIND_FANOUT,
                depends_on=("n0",),
                subtask_text=f"{task or ''} [branch {b + 1}/{branches}]",
                determinant_variables=_determinants_for_index(determinant_variables, b + 1, total),
            ))
        reduce_id = f"n{branches + 1}"
        nodes.append(PlanNode(
            node_id=reduce_id,
            kind=NODE_KIND_REDUCE,
            depends_on=tuple(branch_ids),
            subtask_text=f"{task or ''} [reduce]",
            determinant_variables=_determinants_for_index(determinant_variables, branches + 1, total),
        ))
        return nodes

    # Linear chain of ``steps`` route nodes.
    nodes = []
    prev: tuple[str, ...] = ()
    for i in range(steps):
        nid = f"n{i}"
        nodes.append(PlanNode(
            node_id=nid,
            kind=NODE_KIND_ROUTE,
            depends_on=prev,
            subtask_text=task or "" if i == 0 else f"{task or ''} [step {i + 1}/{steps}]",
            determinant_variables=_determinants_for_index(determinant_variables, i, steps),
        ))
        prev = (nid,)
    return nodes


def plan_hash_for(task: str, nodes: list[PlanNode]) -> str:
    """A reproducible plan hash over the task + the structural node set (ids, kinds, edges, and each
    node's determinant slice). Pure SHA-256 of canonical JSON - identical inputs -> identical hash."""
    seed = {
        "task": task or "",
        "nodes": [
            {
                "node_id": n.node_id,
                "kind": n.kind,
                "depends_on": list(n.depends_on),
                "determinants": list(n.determinant_variables),
            }
            for n in nodes
        ],
    }
    canonical = json.dumps(seed, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# 2. cost_node - calibrated history else cold projection (BLOCKING-2)
# ---------------------------------------------------------------------------


# Injected-callable contracts (services.py supplies these; the engine never imports the ORM):
#   Calibration: (work_class_hash) -> dict|None with keys:
#       count, avg_cost_delta_usd, avg_latency_delta_ms, avg_tokens_saved, cache_hit_rate
#   ColdEstimate: (node) -> dict with keys:
#       projected_cost_delta_usd, projected_latency_delta_ms, projected_tokens_saved,
#       cache_hit_probability, selected_lane, layer_plan, work_class_hash,
#       prompt_tokens, expected_output_tokens
Calibration = Callable[[str], dict[str, Any] | None]
ColdEstimate = Callable[[PlanNode], dict[str, Any]]


def cost_node(
    node: PlanNode,
    *,
    work_class_hash: str,
    calibration: dict[str, Any] | None,
    cold_estimate: dict[str, Any],
    evidence_floor: int,
) -> PlannedNode:
    """Cost a single node. When ``calibration`` carries at least ``evidence_floor`` paired samples,
    use the AVERAGE of the recorded ACTUAL deltas (``calibrated``). Otherwise fall back to the cold
    ``estimate_triad_decision`` projection (``cold``; the node is labelled ``estimated``).

    BLOCKING-2 (exactly one cache discount): the calibrated actuals already reflect realized cache
    hits, so NO extra ``(1 - cache_hit_probability)`` multiplier is applied here; the cold projection
    likewise carries exactly one projected delta. ``cache_hit_probability`` on the node is reported as
    the historical hit RATE (calibrated) or the cold projection's own probability - informational, not
    a second discount."""
    floor = max(1, int(evidence_floor))
    count = int((calibration or {}).get("count", 0) or 0) if calibration else 0
    # Cold figures are always computed (they also carry the layer plan + token counts the baseline and
    # the absolute projected cost need, regardless of which source wins).
    cold_cost = float(cold_estimate.get("projected_cost_delta_usd", 0.0) or 0.0)
    cold_latency = int(cold_estimate.get("projected_latency_delta_ms", 0) or 0)
    cold_saved = int(cold_estimate.get("projected_tokens_saved", 0) or 0)
    cold_cache = float(cold_estimate.get("cache_hit_probability", 0.0) or 0.0)
    selected_alias = str(cold_estimate.get("selected_alias", "") or "")
    selected_lane = str(cold_estimate.get("selected_lane", LANE_EFFICIENCY) or LANE_EFFICIENCY)
    layer_plan = dict(cold_estimate.get("layer_plan", {}) or {})
    # The absolute baseline cost/latency for this node are precomputed by the orchestrator from the
    # node's triad-evidence token counts + the STRONG alias prices (BLOCKING-3); cost_node just carries
    # them onto the PlannedNode so cost_plan/cost_baseline can sum them. The SELECTED-alias absolute
    # cost (same token counts, the routed alias's own prices) is the base the projected delta applies
    # to; when the orchestrator did not supply it, cost_plan falls back to the baseline figure.
    baseline_cost = float(cold_estimate.get("baseline_cost_usd", 0.0) or 0.0)
    baseline_latency = int(cold_estimate.get("baseline_latency_ms", 0) or 0)
    selected_cost = float(cold_estimate.get("selected_cost_usd", 0.0) or 0.0)

    if calibration and count >= floor:
        # Calibrated: the realized average. Single source of truth - no re-discounting.
        proj_cost = float(calibration.get("avg_cost_delta_usd", 0.0) or 0.0)
        proj_latency = int(round(float(calibration.get("avg_latency_delta_ms", 0.0) or 0.0)))
        proj_saved = int(round(float(calibration.get("avg_tokens_saved", 0.0) or 0.0)))
        # cache_hit_probability == the historical hit rate over the calibrated rows (informational).
        cache_prob = float(calibration.get("cache_hit_rate", 0.0) or 0.0)
        source = "calibrated"
        evidence_n = count
    else:
        proj_cost = cold_cost
        proj_latency = cold_latency
        proj_saved = cold_saved
        cache_prob = cold_cache
        source = "cold"
        evidence_n = count

    return PlannedNode(
        node_id=node.node_id,
        kind=node.kind,
        depends_on=node.depends_on,
        work_class_hash=work_class_hash,
        selected_alias=selected_alias,
        selected_lane=selected_lane,
        layer_plan=layer_plan,
        projected_cost_delta_usd=proj_cost,
        projected_latency_delta_ms=proj_latency,
        cache_hit_probability=max(0.0, min(1.0, cache_prob)),
        evidence_n=evidence_n,
        cost_model_source=source,
        baseline_cost_usd=baseline_cost,
        baseline_latency_ms=baseline_latency,
        projected_tokens_saved=proj_saved,
        selected_cost_usd=selected_cost,
    )


# ---------------------------------------------------------------------------
# 3. cost_plan - summed cost + critical-path latency
# ---------------------------------------------------------------------------


def _critical_path_latency(nodes: list[PlannedNode], latency_of: Callable[[PlannedNode], int]) -> int:
    """Longest-path latency over the DAG: a node's finish time is its own latency plus the max finish
    of its dependencies. Fan-out branches overlap (they share a dependency, not each other), so the
    plan latency is the critical path, not the serial sum. Latencies are clamped to >=0 for the path
    sum so a saving (negative delta) on one node cannot understate the path below its true span."""
    by_id = {n.node_id: n for n in nodes}
    finish: dict[str, int] = {}

    def resolve(node_id: str) -> int:
        if node_id in finish:
            return finish[node_id]
        node = by_id.get(node_id)
        if node is None:
            return 0
        dep_finish = max((resolve(dep) for dep in node.depends_on), default=0)
        own = max(0, int(latency_of(node)))
        total = dep_finish + own
        finish[node_id] = total
        return total

    return max((resolve(n.node_id) for n in nodes), default=0)


def cost_plan(nodes: list[PlannedNode]) -> tuple[float, int, int]:
    """Roll a costed node list up to ``(projected_cost_usd, projected_latency_ms, tokens_saved)``.

    Cost is the SUM of per-node projected absolute cost: the SELECTED alias's direct cost plus the
    projected delta, floored at 0 so a node can never bill negative. The strong-alias baseline cost
    is the never-worse COMPARATOR only — using it as the projection base erased routing savings
    (a node routed to a cheaper alias still projected strong-alias dollars). A node without a
    supplied selected cost falls back to its baseline figure (identical to the pre-fix projection).
    Latency is the CRITICAL PATH over absolute per-node latency (baseline_latency + latency_delta),
    so parallel fan-out overlaps. Tokens-saved is the plain sum of per-node projected tokens saved."""
    proj_cost = 0.0
    saved = 0
    for n in nodes:
        selected_base = float(n.selected_cost_usd) if float(n.selected_cost_usd) > 0.0 else float(n.baseline_cost_usd)
        proj_cost += max(0.0, selected_base + float(n.projected_cost_delta_usd))
        saved += int(n.projected_tokens_saved)
    latency = _critical_path_latency(
        nodes, lambda n: int(n.baseline_latency_ms) + int(n.projected_latency_delta_ms)
    )
    return round(proj_cost, 8), int(latency), int(saved)


# ---------------------------------------------------------------------------
# 4. cost_baseline - ABSOLUTE today cost (BLOCKING-3)
# ---------------------------------------------------------------------------


def cost_baseline(nodes: list[PlannedNode]) -> tuple[float, int]:
    """The ABSOLUTE baseline: what the workload costs today with ONE strong alias, layers off, run
    SERIALLY. Per node the absolute cost is already computed by the orchestrator as
    ``prompt_tokens * in_price + expected_output_tokens * out_price`` over 1e6 with the STRONG alias's
    prices (stored on the node as ``baseline_cost_usd`` / ``baseline_latency_ms``). This sums those
    and adds the latencies serially (no overlap - a naive single-model agent has no plan). This is the
    real never-worse comparator, NOT the zero-delta direct triad decision."""
    total_cost = sum(max(0.0, float(n.baseline_cost_usd)) for n in nodes)
    total_latency = sum(max(0, int(n.baseline_latency_ms)) for n in nodes)
    return round(total_cost, 8), int(total_latency)


# ---------------------------------------------------------------------------
# 5. choose - never-worse vs the rendered baseline
# ---------------------------------------------------------------------------


def _baseline_planned_nodes(nodes: list[PlannedNode]) -> tuple[PlannedNode, ...]:
    """Render the baseline AS a plan: each node degraded to the strong alias, precision lane, no
    layers, zero projected delta vs its own absolute baseline (so projected == baseline). Used when
    ``choose`` falls back so the emitted IR is internally consistent (worst case == today)."""
    out: list[PlannedNode] = []
    for n in nodes:
        out.append(PlannedNode(
            node_id=n.node_id,
            kind=n.kind,
            depends_on=n.depends_on,
            work_class_hash=n.work_class_hash,
            selected_alias=n.selected_alias,
            selected_lane=LANE_PRECISION,
            layer_plan={},
            projected_cost_delta_usd=0.0,
            projected_latency_delta_ms=0,
            cache_hit_probability=0.0,
            evidence_n=n.evidence_n,
            cost_model_source=n.cost_model_source,
            baseline_cost_usd=n.baseline_cost_usd,
            baseline_latency_ms=n.baseline_latency_ms,
            projected_tokens_saved=0,
            # The rendered baseline runs the STRONG alias directly, so its selected cost IS the
            # baseline cost (projected == baseline by construction).
            selected_cost_usd=n.baseline_cost_usd,
        ))
    return tuple(out)


def choose(
    nodes: list[PlannedNode],
    *,
    plan_hash: str,
    dominance_fn: Callable[[float, int, str, int], str],
    quality_state: str = "held",
) -> PlanResult:
    """Assemble the final ``PlanResult`` and enforce never-worse vs the ABSOLUTE baseline.

    Cost the plan and the baseline, then run the production dominance oracle on the deltas
    (plan_cost - baseline_cost, plan_latency - baseline_latency, quality, tokens_saved). If the
    verdict is ``regressed`` the plan would cost more than today, so RETURN the baseline rendered as a
    plan (projected == baseline, dominance recomputed as ``neutral``). Otherwise return the optimized
    plan with its real verdict. The overall cost-model source is ``calibrated`` (all nodes calibrated),
    ``cold`` (none) or ``mixed``; ``min_evidence_n`` is the floor across nodes."""
    proj_cost, proj_latency, proj_saved = cost_plan(nodes)
    base_cost, base_latency = cost_baseline(nodes)

    sources = {n.cost_model_source for n in nodes}
    if sources == {"calibrated"}:
        overall_source = "calibrated"
    elif "calibrated" in sources:
        overall_source = "mixed"
    else:
        overall_source = "cold"
    min_evidence_n = min((int(n.evidence_n) for n in nodes), default=0)

    dominance = dominance_fn(
        proj_cost - base_cost,
        int(proj_latency - base_latency),
        quality_state,
        int(proj_saved),
    )

    if dominance == "regressed":
        baseline_nodes = _baseline_planned_nodes(nodes)
        b_cost, b_latency, _b_saved = cost_plan(baseline_nodes)
        return PlanResult(
            nodes=baseline_nodes,
            plan_hash=plan_hash,
            cost_model_source=overall_source,
            min_evidence_n=min_evidence_n,
            projected_cost_usd=b_cost,
            projected_latency_ms=b_latency,
            projected_tokens_saved=0,
            baseline_cost_usd=base_cost,
            baseline_latency_ms=base_latency,
            dominance_status="neutral",
            chosen_baseline=True,
            degraded_reason="plan_regressed_vs_baseline",
        )

    return PlanResult(
        nodes=tuple(nodes),
        plan_hash=plan_hash,
        cost_model_source=overall_source,
        min_evidence_n=min_evidence_n,
        projected_cost_usd=proj_cost,
        projected_latency_ms=proj_latency,
        projected_tokens_saved=proj_saved,
        baseline_cost_usd=base_cost,
        baseline_latency_ms=base_latency,
        dominance_status=dominance,
    )
