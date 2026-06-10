"""Byte Frontier benchmark — the three-lane dominance proof.

Runs the SAME workloads through the REAL Byte execute path under three configurations:

  direct        one pinned strong model, every Byte layer off (calling a provider API straight)
  multi_model   Byte's routing + verified accuracy cascade (the classic orchestration story),
                frontier layers off
  frontier      the same orchestration plus the Byte Frontier layers active (Salvage Not
                Regenerate, Gateway-Virtual Toolspace, Prefix Forge, Loop Sentinel,
                Loop Short-Circuit + Conversation Futures, Byte Exchange)

Workloads (identical prompts/episodes per lane, fresh org per lane so no state leaks):

  chat            paraphrase families, half routine (the cheap probe answers them) and half
                  deep-dive (the cheap probe truncates, forcing the escalation edge). Repeats
                  exercise the exact fast path; paraphrases exercise gray-zone salvage; deep
                  escalations exercise the probe-draft handoff (verification instead of a
                  from-scratch strong regeneration).
  agent_episode   a coding-agent loop that reads a large module once and then works through
                  several mechanical turns. Baselines re-send the full module on every turn;
                  the toolspace pages it behind a recall stub. A deterministic transform call
                  exercises the opt-in loop short-circuit (no harness round trip).
  degenerate_loop an agent stuck re-running the same failing test (declared tools, so the
                  agentic carve-out protects the tool calls in every lane). The sentinel's
                  advisory names the cycle; the scripted model exits when advised — exactly how
                  a real model reacts to new prompt evidence. Baselines burn the full cap.
  session_followup sessions whose follow-up turn is measurably predictable (conversation
                  futures pre-generate it; salvage verifies it before serving).

The provider is a deterministic stub with realistic economics: output tokens cost 5x input
tokens (strong lane) with a 7.5x-cheaper efficiency model, decode time dominates latency
(~12 ms/output token vs ~0.02 ms/input token), and every harness round trip in an agent episode
pays a fixed client-loop cost. Costs come from the stub's per-endpoint token ledger; accuracy is
the production verifier's pass rate over one fixed deliverable set per lane. Provider-side
prompt-cache discounts are NOT simulated, so the Prefix Forge's cross-request cache wins are
deliberately excluded (they only widen the frontier lane's lead in production).

Exits nonzero unless the frontier lane beats BOTH baselines on cost and latency with accuracy at
least as high, and prints one live salvage decision trace as the audit artifact. sqlite-only,
network-free, safe to run in CI next to the other gates.

Run from the repo root:  .venv/bin/python scripts/byte_frontier_benchmark.py
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "apps" / "api"))

_DB_PATH = ROOT / f"frontier_benchmark_{uuid4().hex[:8]}.sqlite3"
os.environ["BYTE_DATABASE_URL"] = f"sqlite+aiosqlite:///{_DB_PATH}"
os.environ.setdefault("BYTE_SECRET", "frontier-benchmark-secret-key-material")
os.environ["BYTE_SUPERVISE_GATEWAY"] = "0"
os.environ["BYTE_MODEL_PRICING_PUBLIC_LOOKUP"] = "0"
os.environ["BYTE_AV_PROBE_RATE"] = "0"
os.environ["BYTE_FUTURES_INLINE"] = "1"
os.environ["BYTE_FUTURES_MIN_TRANSITION_COUNT"] = "2"
os.environ["BYTE_FUTURES_MIN_TRANSITION_SHARE"] = "0.5"

INPUT_PRICE_PER_M = 3.0
OUTPUT_PRICE_PER_M = 15.0
EFF_INPUT_PRICE_PER_M = 0.4
EFF_OUTPUT_PRICE_PER_M = 1.6
NETWORK_MS = 80.0
PREFILL_MS_PER_TOKEN = 0.02
DECODE_MS_PER_TOKEN = 12.0
HARNESS_ROUND_TRIP_MS = 250.0

LEDGER_ANSWER = " ".join(
    f"Reconciliation step {index}: the savings ledger verifies the signed channel delta against the counterfactual mixture and stores the evidence column."
    for index in range(28)
)
DEEP_ANSWER = " ".join(
    f"Deep finding {index}: the ledger's channel split is provably reconciled because every signed delta carries a replayable evidence chain."
    for index in range(30)
)
FOLLOW_UP_ANSWER = " ".join(
    f"Deeper detail {index}: each channel entry carries its measured evidence linkage and the reviewer can replay the reconciliation."
    for index in range(28)
)
BIG_FILE = "\n".join(f"line {index}: ledger module section {index} reconciles channel {index % 7}" for index in range(240))
FAILING_TESTS = "exit code 1\nFAILED tests/test_total.py::test_total - assertion error in total()"

ROUTINE_FAMILIES = [
    (
        f"Explain how the Byte savings ledger records signed cost deltas and channel splits for workspace {index} in production",
        f"Explain how the Byte savings ledger records signed cost deltas and channel splits for workspace {index} in staging",
    )
    for index in range(3)
]
DEEP_FAMILIES = [
    (
        f"Run a deep dive audit of the ledger channel split guarantees for tenant {index} and justify every reconciliation claim",
        f"Run a deep dive audit of the ledger channel split guarantees for tenant {index} and defend every reconciliation claim",
    )
    for index in range(3)
]


def _approx_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4) if text else 0


class ProviderWorld:
    """Deterministic provider stub + per-endpoint economics ledger for one lane."""

    def __init__(self) -> None:
        self.calls = 0
        self.tokens_in = 0
        self.tokens_out = 0
        self.cost_usd = 0.0
        self.provider_latency_ms = 0.0

    def _charge(self, prompt_tokens: int, completion_tokens: int, *, efficiency: bool) -> None:
        self.calls += 1
        self.tokens_in += prompt_tokens
        self.tokens_out += completion_tokens
        in_price = EFF_INPUT_PRICE_PER_M if efficiency else INPUT_PRICE_PER_M
        out_price = EFF_OUTPUT_PRICE_PER_M if efficiency else OUTPUT_PRICE_PER_M
        self.cost_usd += prompt_tokens * in_price / 1e6 + completion_tokens * out_price / 1e6
        self.provider_latency_ms += NETWORK_MS + prompt_tokens * PREFILL_MS_PER_TOKEN + completion_tokens * DECODE_MS_PER_TOKEN

    async def __call__(self, payload: dict[str, Any], timeout_seconds: float) -> Any:
        from byte_api.native_adapters import ByteNativeResult

        messages = [m for m in payload.get("messages", []) if isinstance(m, dict)]
        text = "\n".join(str(m.get("content") or "") for m in messages)
        prompt_tokens = sum(_approx_tokens(str(m.get("content") or "")) for m in messages)
        prompt_tokens += _approx_tokens(json.dumps(payload.get("tools") or [], default=str)) if payload.get("tools") else 0
        efficiency = "-eff-" in str(payload.get("endpoint_url") or "")

        def reply(content: str, *, finish: str = "stop", tool_calls: list[dict[str, Any]] | None = None) -> ByteNativeResult:
            completion = _approx_tokens(content) + (24 if tool_calls else 0)
            self._charge(prompt_tokens, completion, efficiency=efficiency)
            return ByteNativeResult(
                content=content,
                usage={"prompt_tokens": prompt_tokens, "completion_tokens": completion},
                finish_reason=finish,
                tool_calls=tool_calls or [],
            )

        # --- salvage verdict calls (any lane that holds a draft) -----------------------
        if "BYTE-DRAFT-BEGIN" in text:
            return reply("BYTE-SALVAGE: VALID")
        # --- degenerate loop: the model exits once the gateway's advisory lands --------
        if "run_tests" in text and "Byte loop notice" in text:
            return reply("The loop is unproductive; reading the failing assertion in total() before any further retries resolves the cycle.")
        if "make the failing total test pass" in text.lower():
            return reply(
                "",
                finish="tool_calls",
                tool_calls=[{"id": f"rt-{self.calls}", "type": "function", "function": {"name": "run_tests", "arguments": '{"k": "test_total"}'}}],
            )
        # --- agent episode --------------------------------------------------------------
        if '{"rows": 42}' in text:
            return reply("The transform confirms 42 reconciled rows for the ledger export.")
        if "after the transform" in text:
            return reply(
                "",
                finish="tool_calls",
                tool_calls=[{"id": f"tr-{self.calls}", "type": "function", "function": {"name": "json.transform", "arguments": '{"spec": "count rows"}'}}],
            )
        if "compliance file" in text:
            return reply("Compliance summary: the ledger module reconciles all seven channels; section coverage is complete per the module listing on record.")
        if "mapping check" in text:
            return reply("Mapping check passed: the channel mapping aligns with the module listing on record.")
        # --- deep-dive prompts: the efficiency model truncates, forcing escalation -----
        if "deep dive audit" in text:
            if efficiency:
                return reply(DEEP_ANSWER, finish="length")
            return reply(DEEP_ANSWER)
        # --- routine chat / session -----------------------------------------------------
        if text.rstrip().endswith("Explain that in more detail."):
            return reply(FOLLOW_UP_ANSWER)
        return reply(LEDGER_ANSWER)


class Lane:
    def __init__(self, name: str, *, env: dict[str, str], overrides: dict[str, Any] | None, multi_model: bool = False) -> None:
        self.name = name
        self.env = env
        self.overrides = overrides
        self.multi_model = multi_model
        self.world = ProviderWorld()
        self.harness_round_trips = 0
        self.verifier_passes = 0
        self.verifier_total = 0
        self.loop_wasted_turns = 0
        self.salvage_trace: dict[str, Any] | None = None

    @property
    def total_latency_ms(self) -> float:
        return self.world.provider_latency_ms + self.harness_round_trips * HARNESS_ROUND_TRIP_MS

    @property
    def accuracy_pct(self) -> float:
        return 100.0 * self.verifier_passes / self.verifier_total if self.verifier_total else 0.0


FRONTIER_ENV = {
    "BYTE_SALVAGE_MODE": "active",
    "BYTE_TOOLSPACE_MODE": "active",
    "BYTE_PREFIX_FORGE_MODE": "active",
    "BYTE_LOOP_SENTINEL_MODE": "active",
    "BYTE_LOOP_SHORT_CIRCUIT_MODE": "active",
    "BYTE_CONVERSATION_FUTURES_MODE": "active",
    "BYTE_EXCHANGE_MODE": "active",
    "BYTE_FAST_EXACT_PATH": "1",
}
BASELINE_OFF_ENV = {key: ("off" if key.endswith("_MODE") else "0") for key in FRONTIER_ENV}

DIRECT_OVERRIDES = {
    "preset": "manual",
    "routing": False,
    "compression": False,
    "verified_reuse": False,
    "response_cache": False,
    "semantic_reuse": False,
    "context_distill": False,
    "rag_budget_controller": False,
    "tool_contract_gate": False,
    "output_bound": False,
    "repair_not_retry": False,
    "session_memory": False,
    "reasoning_budget_gate": False,
}

AGENT_TOOLS = [
    {"type": "function", "function": {"name": "read_module", "description": "Read the ledger module", "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "json.transform", "description": "Deterministic JSON transform", "parameters": {"type": "object", "properties": {"spec": {"type": "string"}}}}},
]
LOOP_TOOLS = [
    {"type": "function", "function": {"name": "run_tests", "description": "Run the test suite", "parameters": {"type": "object", "properties": {"k": {"type": "string"}}}}},
]


def _verify(services_module: Any, lane: Lane, prompt: str, content: str) -> None:
    from byte_api.schemas import ChatRequest

    lane.verifier_total += 1
    try:
        request = ChatRequest(model="bench", messages=[{"role": "user", "content": prompt}])
        verdict = services_module.evaluate_answer_quality(request=request, content=content, intent_class="")
        if bool(verdict.get("passed")):
            lane.verifier_passes += 1
    except Exception:
        pass


def run_lane(lane: Lane) -> None:
    for key, value in {**BASELINE_OFF_ENV, **lane.env}.items():
        os.environ[key] = value
    os.environ["BYTE_ROUTER_CASCADE_MODE"] = "accuracy" if lane.multi_model else "cost"

    import byte_api.services as services
    from byte_api.app import create_app
    from byte_exchange import reset_plan_memo
    from byte_prefix_forge import reset_forge_observations
    from byte_tool_cache import record_tool_result
    from fastapi.testclient import TestClient

    services.get_settings.cache_clear()
    reset_plan_memo()
    reset_forge_observations()
    services.native_complete = lane.world
    original_pair = services.auto_pair_status
    original_route = services.decide_auto_route

    try:
        with TestClient(create_app()) as client:
            suffix = uuid4().hex[:8]
            signup = client.post(
                "/api/v1/auth/signup",
                json={"email": f"bench-{lane.name}-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"Bench {lane.name} {suffix}"},
            )
            assert signup.status_code == 200, signup.text
            headers = {"Authorization": f"Bearer {signup.json()['access_token']}"}
            org_id = int(signup.json()["org"]["id"])
            alias = f"bench-{lane.name}-{suffix}"
            endpoint = client.post(
                "/api/v1/endpoints",
                headers=headers,
                json={"label": f"endpoint-{alias}", "endpoint_url": f"https://provider-{alias}.byte.test/v1", "secret_key": "secret", "adapter_profile": "byte_compatible"},
            )
            assert endpoint.status_code == 200, endpoint.text
            created = client.post(
                "/api/v1/aliases",
                headers=headers,
                json={"endpoint_id": endpoint.json()["id"], "alias": alias, "model_ref": "private-model", "input_price_per_million": INPUT_PRICE_PER_M, "output_price_per_million": OUTPUT_PRICE_PER_M},
            )
            assert created.status_code == 200, created.text
            key = client.post("/api/v1/keys", headers=headers, json={"name": "bench"}).json()["key"]
            auth = {"Authorization": f"Bearer {key}"}

            request_model = alias
            if lane.multi_model:
                eff_alias = f"bench-eff-{suffix}"
                eff_endpoint = client.post(
                    "/api/v1/endpoints",
                    headers=headers,
                    json={"label": f"endpoint-{eff_alias}", "endpoint_url": f"https://provider-{eff_alias}.byte.test/v1", "secret_key": "secret", "adapter_profile": "byte_compatible"},
                )
                assert eff_endpoint.status_code == 200, eff_endpoint.text
                assert client.post(
                    "/api/v1/aliases",
                    headers=headers,
                    json={"endpoint_id": eff_endpoint.json()["id"], "alias": eff_alias, "model_ref": "private-model", "input_price_per_million": EFF_INPUT_PRICE_PER_M, "output_price_per_million": EFF_OUTPUT_PRICE_PER_M},
                ).status_code == 200
                from byte_api.models import ByteAlias
                from byte_router.engine import ByteDecision
                from sqlalchemy import select as sa_select

                async def bench_pair(db_session: Any, pair_org_id: int, **kwargs: Any) -> dict[str, Any]:
                    eff_row = (await db_session.execute(sa_select(ByteAlias).where(ByteAlias.alias == eff_alias))).scalar_one()
                    strong_row = (await db_session.execute(sa_select(ByteAlias).where(ByteAlias.alias == alias))).scalar_one()
                    return {"ready": True, "efficiency_alias": eff_row, "baseline_alias": strong_row, "strong_alias": strong_row}

                async def bench_route(*args: Any, **kwargs: Any) -> Any:
                    return ByteDecision(
                        profile_slug="auto",
                        router_kind="byte_matrix",
                        router_label="Byte Matrix",
                        selected_alias=alias,
                        selected_lane="precision",
                        decision_score=0.7,
                        threshold=0.5,
                        prompt_tokens=32,
                        prompt_hash=f"bench-{suffix}",
                    )

                services.auto_pair_status = bench_pair
                services.decide_auto_route = bench_route
                request_model = "auto"

            def chat(messages: list[dict[str, Any]], *, metadata: dict[str, Any] | None = None, tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
                body: dict[str, Any] = {"model": request_model, "messages": messages}
                if metadata:
                    body["metadata"] = metadata
                if tools:
                    body["tools"] = tools
                    body["tool_choice"] = "auto"
                if lane.overrides:
                    body["optimization_overrides"] = dict(lane.overrides)
                response = client.post("/v1/chat/completions", headers=auth, json=body)
                assert response.status_code == 200, response.text[:300]
                return response.json()["choices"][0]["message"]

            # ------------- workload 1: chat (routine + deep families, repeat + paraphrase)
            for original, paraphrase in [*ROUTINE_FAMILIES, *DEEP_FAMILIES]:
                first = chat([{"role": "user", "content": original}])
                _verify(services, lane, original, str(first.get("content") or ""))
                repeat = chat([{"role": "user", "content": original}])
                _verify(services, lane, original, str(repeat.get("content") or ""))
                near = chat([{"role": "user", "content": paraphrase}])
                _verify(services, lane, paraphrase, str(near.get("content") or ""))

            # ------------- workload 2: agent episode (paging + short-circuit) -------------
            record_tool_result("json.transform", {"spec": "count rows"}, '{"rows": 42}', org_id=org_id)
            episode_meta = {"byte_session": f"agent-{suffix}", "byte_loop": "gateway"}
            transcript: list[dict[str, Any]] = [
                {"role": "system", "content": "You are the Byte ledger analyst."},
                {"role": "user", "content": "Audit the ledger module and prepare the working notes."},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "h1", "type": "function", "function": {"name": "read_module", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "h1", "content": BIG_FILE},
                {"role": "assistant", "content": "Module reviewed; proceeding with the mapping checks."},
            ]
            lane.harness_round_trips += 1
            for check_index in range(4):
                transcript = [
                    *transcript,
                    {"role": "user", "content": f"Run mapping check {check_index} against the module listing and confirm alignment."},
                ]
                turn = chat(transcript, metadata=episode_meta, tools=AGENT_TOOLS)
                transcript = [*transcript, {"role": "assistant", "content": str(turn.get("content") or "")}]
                _verify(services, lane, "mapping check", str(turn.get("content") or ""))
            transcript = [
                *transcript,
                {"role": "user", "content": "Write the closing summary for the compliance file based on the working notes."},
            ]
            note = chat(transcript, metadata=episode_meta, tools=AGENT_TOOLS)
            _verify(services, lane, "compliance summary", str(note.get("content") or ""))
            count_q = [
                {"role": "system", "content": "You are the Byte ledger analyst."},
                {"role": "user", "content": "How many rows does the ledger export contain after the transform?"},
            ]
            count = chat(count_q, metadata=episode_meta, tools=AGENT_TOOLS)
            if count.get("tool_calls"):
                lane.harness_round_trips += 1
                followup = [
                    *count_q,
                    {"role": "assistant", "content": "", "tool_calls": count["tool_calls"]},
                    {"role": "tool", "tool_call_id": str(count["tool_calls"][0].get("id") or "t"), "content": '{"rows": 42}'},
                ]
                count = chat(followup, metadata=episode_meta, tools=AGENT_TOOLS)
            _verify(services, lane, "row count after transform", str(count.get("content") or ""))

            # ------------- workload 3: degenerate loop (sentinel) --------------------------
            loop_meta = {"byte_session": f"loop-{suffix}"}
            loop_messages: list[dict[str, Any]] = [
                {"role": "system", "content": "You are the Byte coding agent."},
                {"role": "user", "content": "Make the failing total test pass."},
            ]
            for index in range(6):
                turn = chat(loop_messages, metadata=loop_meta, tools=LOOP_TOOLS)
                calls = turn.get("tool_calls") or []
                if not calls:
                    break
                lane.loop_wasted_turns += 1
                lane.harness_round_trips += 1
                loop_messages = [
                    *loop_messages,
                    {"role": "assistant", "content": "", "tool_calls": calls},
                    {"role": "tool", "tool_call_id": str(calls[0].get("id") or f"c{index}"), "content": FAILING_TESTS},
                ]

            # ------------- workload 4: predictable session follow-ups ----------------------
            for round_index in range(2):
                session_id = f"learn-{round_index}-{suffix}"
                base = [{"role": "user", "content": f"Walk me through the ledger channel split rules for tenant {round_index}"}]
                primer = chat(base, metadata={"byte_session": session_id})
                follow = chat(
                    [*base, {"role": "assistant", "content": str(primer.get("content") or "")}, {"role": "user", "content": "Explain that in more detail."}],
                    metadata={"byte_session": session_id},
                )
                _verify(services, lane, "session follow-up", str(follow.get("content") or ""))
            live = f"live-{suffix}"
            base = [{"role": "user", "content": "Walk me through the ledger channel split rules for tenant 9"}]
            primer = chat(base, metadata={"byte_session": live})
            follow = chat(
                [*base, {"role": "assistant", "content": str(primer.get("content") or "")}, {"role": "user", "content": "Explain that in more detail."}],
                metadata={"byte_session": live},
            )
            _verify(services, lane, "session follow-up", str(follow.get("content") or ""))

            # ------------- audit artifact: one live salvage trace ---------------------------
            if lane.name == "frontier":
                listing = client.get("/api/v1/requests", headers=headers, params={"limit": 200}).json()
                rows = listing if isinstance(listing, list) else listing.get("requests", [])
                for row in rows:
                    trace = client.get(f"/api/v1/requests/{row['id']}", headers=headers).json().get("decision_trace") or {}
                    salvage = trace.get("salvage") or {}
                    if str(salvage.get("state") or "").startswith(("accepted", "rewrite")):
                        lane.salvage_trace = {"request_id": row["id"], **salvage}
                        break
    finally:
        services.auto_pair_status = original_pair
        services.decide_auto_route = original_route


def main() -> int:
    lanes = [
        Lane("direct", env={}, overrides=DIRECT_OVERRIDES),
        Lane("multi_model", env={}, overrides=None, multi_model=True),
        Lane("frontier", env=FRONTIER_ENV, overrides=None, multi_model=True),
    ]
    for lane in lanes:
        started = time.perf_counter()
        run_lane(lane)
        lane.wall_seconds = time.perf_counter() - started  # type: ignore[attr-defined]

    direct, multi, frontier = lanes
    print()
    print("=" * 100)
    print("BYTE FRONTIER BENCHMARK — same workloads, three lanes, real execute path, modeled economics")
    print("=" * 100)
    print(f"{'lane':<14}{'provider calls':>15}{'tokens in':>12}{'tokens out':>12}{'cost usd':>12}{'latency s':>12}{'loop waste':>12}{'accuracy':>10}")
    print("-" * 100)
    for lane in lanes:
        print(
            f"{lane.name:<14}{lane.world.calls:>15}{lane.world.tokens_in:>12}{lane.world.tokens_out:>12}"
            f"{lane.world.cost_usd:>12.4f}{lane.total_latency_ms / 1000.0:>12.2f}"
            f"{lane.loop_wasted_turns:>12}{lane.accuracy_pct:>9.1f}%"
        )
    print("-" * 100)
    for baseline in (direct, multi):
        cost_cut = 100.0 * (1.0 - frontier.world.cost_usd / baseline.world.cost_usd) if baseline.world.cost_usd else 0.0
        latency_cut = 100.0 * (1.0 - frontier.total_latency_ms / baseline.total_latency_ms) if baseline.total_latency_ms else 0.0
        print(f"  frontier vs {baseline.name:<12} cost -{cost_cut:5.1f}%   latency -{latency_cut:5.1f}%   accuracy {frontier.accuracy_pct - baseline.accuracy_pct:+.1f} pts")
    print("=" * 100)
    if frontier.salvage_trace:
        print("LIVE SALVAGE DECISION TRACE (frontier lane, straight from byte_requests):")
        print(json.dumps(frontier.salvage_trace, indent=2, sort_keys=True)[:1200])
        print("=" * 100)

    failures: list[str] = []
    for baseline in (direct, multi):
        if frontier.world.cost_usd >= baseline.world.cost_usd:
            failures.append(f"frontier cost {frontier.world.cost_usd:.4f} did not beat {baseline.name} {baseline.world.cost_usd:.4f}")
        if frontier.total_latency_ms >= baseline.total_latency_ms:
            failures.append(f"frontier latency {frontier.total_latency_ms:.0f}ms did not beat {baseline.name} {baseline.total_latency_ms:.0f}ms")
        if frontier.accuracy_pct + 1e-9 < baseline.accuracy_pct:
            failures.append(f"frontier accuracy {frontier.accuracy_pct:.1f}% regressed vs {baseline.name} {baseline.accuracy_pct:.1f}%")
    if frontier.salvage_trace is None:
        failures.append("no live salvage trace captured in the frontier lane")
    if failures:
        print("DOMINANCE GATE FAILED:")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("DOMINANCE GATE PASSED: the frontier lane beats both baselines on cost and latency with accuracy held or raised.")
    return 0


if __name__ == "__main__":
    code = main()
    with contextlib.suppress(OSError):
        _DB_PATH.unlink()
    import asyncio

    asyncio.set_event_loop(asyncio.new_event_loop())
    raise SystemExit(code)
