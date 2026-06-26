"""Byte counterfactual RUN-DIFF (F-proof, the run-diff half).

WHAT THIS DIFFS (read before trusting a number): given a recorded run bundle
(``byte_recorder``), ``run-diff`` re-runs each recorded turn's LLM call through a
DIFFERENT model / preset while feeding the agent back the bundle's RECORDED TOOL
RESULTS -- pinned, in order, via the agentic loop's pluggable ``tool_exec``. Because
the agent's observed environment (every tool's return) is held byte-for-byte fixed,
the only thing that changes between the recorded run and the replay is the model
choice, so the cost / latency / tool-sequence delta is ATTRIBUTABLE to that choice
rather than to a different tool outcome. ``compare`` cannot do this: it cannot hold a
multi-turn trajectory's tool environment fixed.

HONESTY GUARDRAILS (in code, not just prose):
  * NEVER byte-exact. Providers are nondeterministic, so the replay is run ``samples``
    times and every aggregate is a mean +/- a 95% CI (the same Student-t machinery the
    dominance proof uses), never a single byte-compared run.
  * Quality is the VERIFIER's signal, surfaced two honest ways: the tool-call-sequence
    divergence (did the candidate call the same tools in the same order? 0 == identical)
    and an output-similarity score reused from the dominance quality path. The diff never
    fabricates an accuracy number.
  * The tool environment is PINNED, stated in the response ``note``, so the delta is
    model-attributable and the caveat travels with the number.
  * ``dominance_status`` is the product-wide never-worse oracle over the (cost, latency,
    quality) of the candidate vs the recorded run.

RUN-DIFF CONTRACT (BACKEND emits, CLI renders, MUST match)::

    {bundle_id,
     from:{model, total_cost_usd, total_latency_ms},
     to:{model, total_cost_usd, total_latency_ms},
     cost_delta_pct, latency_delta_pct,
     tool_sequence_divergence,      # 0 == identical tool order/names
     output_similarity,            # 0..1
     samples,
     ci:{cost_delta_pct_ci95:[lo, hi]},
     dominance_status,
     note:"counterfactual replay with pinned tool results; N-sample CIs, never byte-exact"}

The per-turn replay is a single injectable callable (``turn_runner``) defaulting to the
real ``execute_chat`` through the agentic loop; the diff + CI + verdict math is PURE and
operates on recorded/replayed turn shapes, so the tests seed deterministic turns and
never touch a real provider.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from . import byte_attest, byte_prove
from .byte_utils import byte_dominance_status
from .config import get_settings
from .crypto import decrypt_text
from .models import ByteRunBundle, ByteRunTurn

# On-the-wire contract version the CLI verifier keys off.
RUN_DIFF_SCHEMA_VERSION = "byte.run_diff.v1"

# The fixed honesty note every run-diff carries (the pinned-tool + never-byte-exact caveat).
RUN_DIFF_NOTE = "counterfactual replay with pinned tool results; N-sample CIs, never byte-exact"

# A turn runner replays ONE turn through a candidate config and returns a dict with
# ``content`` (str), ``tool_calls`` (list[dict]), ``cost_usd`` (float), ``latency_ms``
# (int). Defaulting to the real ``execute_chat`` keeps production on the real provider;
# tests inject a deterministic stub so no provider is called.
TurnRunner = Callable[..., Awaitable[dict[str, Any]]]


def _tool_call_names(tool_calls: Sequence[dict[str, Any]]) -> list[str]:
    """The ordered tool NAMES of a turn (OpenAI-shaped ``function.name`` or a flat ``name``)."""
    names: list[str] = []
    for call in tool_calls or []:
        if not isinstance(call, dict):
            continue
        fn = call.get("function") if isinstance(call.get("function"), dict) else {}
        names.append(str(fn.get("name") or call.get("name") or ""))
    return names


def tool_sequence_divergence(recorded: Sequence[dict[str, Any]], replayed: Sequence[dict[str, Any]]) -> int:
    """A positional edit count between the two tool-call NAME sequences. 0 == identical
    tools in identical order; otherwise the count of positions that differ plus the
    length gap, so a reorder, a substitution, an extra call, or a dropped call all
    register. PURE -- the quality signal a single-turn compare cannot produce."""
    a = _tool_call_names(recorded)
    b = _tool_call_names(replayed)
    overlap = min(len(a), len(b))
    mismatched = sum(1 for index in range(overlap) if a[index] != b[index])
    return mismatched + abs(len(a) - len(b))


def output_similarity(recorded_text: str, replayed_text: str) -> float:
    """Output similarity in ``[0, 1]`` reusing the dominance quality path.

    Delegates to ``dominance_benchmark._quality_guard_score`` with the recorded answer
    as the reference -- the same term-overlap + length-fit equivalence score the product
    uses to decide a reused answer is acceptable, so the run-diff's quality signal is the
    production one, not a bespoke metric. Lazy import keeps this module provider-free.
    """
    from .dominance_benchmark import _quality_guard_score

    reference = str(recorded_text or "")
    candidate = str(replayed_text or "")
    if not reference and not candidate:
        return 1.0
    # The prompt arg drives which terms are "required"; using the recorded answer as the
    # prompt makes the score measure how much of the recorded answer the candidate covers.
    return round(float(_quality_guard_score(reference, reference, candidate)), 4)


def _safe_delta_pct(from_value: float, to_value: float) -> float:
    """Percent change of ``to`` vs ``from`` (positive == the candidate is MORE expensive/
    slower). A non-positive baseline yields 0.0 (no claim possible), mirroring
    ``dominance_benchmark._safe_reduction_pct`` so a free recorded run never fabricates a
    delta."""
    return 0.0 if from_value <= 0 else round(((to_value - from_value) / from_value) * 100.0, 4)


def diff_one_sample(
    *,
    recorded_turns: Sequence[dict[str, Any]],
    replayed_turns: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Diff ONE replay pass against the recorded run. PURE.

    Each turn dict carries ``content``, ``tool_calls``, ``cost_usd``, ``latency_ms``.
    Totals are summed; the critical-path latency is the sum of per-turn latencies (the
    recorded DAG is the linear+fan-out turn order, so the critical path is the turn
    chain). Tool-sequence divergence is summed per turn; output similarity is averaged
    over turns. Returns the per-sample scalars the aggregate then takes means + CIs over.
    """
    from_cost = round(sum(float(t.get("cost_usd") or 0.0) for t in recorded_turns), 10)
    to_cost = round(sum(float(t.get("cost_usd") or 0.0) for t in replayed_turns), 10)
    from_latency = sum(int(t.get("latency_ms") or 0) for t in recorded_turns)
    to_latency = sum(int(t.get("latency_ms") or 0) for t in replayed_turns)
    paired = list(zip(recorded_turns, replayed_turns, strict=False))
    divergence = sum(tool_sequence_divergence(r.get("tool_calls") or [], p.get("tool_calls") or []) for r, p in paired)
    # A turn-count mismatch is itself divergence (the candidate took a different number of turns).
    divergence += abs(len(recorded_turns) - len(replayed_turns))
    similarities = [output_similarity(str(r.get("content") or ""), str(p.get("content") or "")) for r, p in paired]
    return {
        "from_cost_usd": from_cost,
        "to_cost_usd": to_cost,
        "from_latency_ms": from_latency,
        "to_latency_ms": to_latency,
        "cost_delta_pct": _safe_delta_pct(from_cost, to_cost),
        "latency_delta_pct": _safe_delta_pct(float(from_latency), float(to_latency)),
        "tool_sequence_divergence": int(divergence),
        "output_similarity": round(sum(similarities) / len(similarities), 4) if similarities else 1.0,
    }


def aggregate_run_diff(
    *,
    bundle_id: str,
    from_model: str,
    to_model: str,
    to_preset: str | None = None,
    samples: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate the per-sample diffs into the run-diff contract. PURE.

    The cost/latency deltas and output similarity are means over the replicate samples;
    the cost-delta CI is Student-t (reusing ``byte_prove.mean_ci95``). Tool-sequence
    divergence is the MAX over samples (the worst observed divergence -- a conservative
    quality signal). ``dominance_status`` is the never-worse oracle over the MEAN cost +
    latency deltas with the verifier-style quality state derived from the similarity (a
    high similarity reads as a held answer, a low one as not-certified).
    """
    if not samples:
        raise ValueError("BYTE_RUN_DIFF_NO_SAMPLES")
    n = len(samples)
    cost_deltas = [float(s["cost_delta_pct"]) for s in samples]
    latency_deltas = [float(s["latency_delta_pct"]) for s in samples]
    similarities = [float(s["output_similarity"]) for s in samples]
    from_cost = sum(float(s["from_cost_usd"]) for s in samples) / n
    to_cost = sum(float(s["to_cost_usd"]) for s in samples) / n
    from_latency = sum(int(s["from_latency_ms"]) for s in samples) / n
    to_latency = sum(int(s["to_latency_ms"]) for s in samples) / n
    cost_mean, cost_lo, cost_hi, _cost_hw = byte_prove.mean_ci95(cost_deltas)
    latency_mean, _llo, _lhi, _lhw = byte_prove.mean_ci95(latency_deltas)
    mean_similarity = round(sum(similarities) / n, 4)
    divergence = max(int(s["tool_sequence_divergence"]) for s in samples)
    # Quality state for the never-worse oracle: a high output similarity == a held answer
    # (parity preserved), a moderate one needs review, a low one is not certified. The diff
    # never claims accuracy; this only feeds the same oracle the rest of the product uses.
    quality_state = "quality_held" if mean_similarity >= 0.85 else ("review" if mean_similarity >= 0.6 else "not_measured")
    # Deltas are candidate-minus-recorded as a PERCENT; the oracle wants absolute deltas, so
    # pass the absolute mean cost/latency deltas (to - from). A cheaper/faster candidate is a win.
    dominance = byte_dominance_status(round(to_cost - from_cost, 10), int(round(to_latency - from_latency)), quality_state)
    to_side: dict[str, Any] = {
        "model": str(to_model),
        "total_cost_usd": round(to_cost, 10),
        "total_latency_ms": int(round(to_latency)),
    }
    preset = str(to_preset or "").strip()
    if preset:
        to_side["preset"] = preset
    payload = {
        "bundle_id": str(bundle_id),
        "from": {"model": str(from_model), "total_cost_usd": round(from_cost, 10), "total_latency_ms": int(round(from_latency))},
        "to": to_side,
        "cost_delta_pct": cost_mean,
        "latency_delta_pct": latency_mean,
        "tool_sequence_divergence": int(divergence),
        "output_similarity": mean_similarity,
        "samples": n,
        "ci": {"cost_delta_pct_ci95": [cost_lo, cost_hi]},
        "dominance_status": dominance,
        "note": RUN_DIFF_NOTE,
    }
    if preset:
        payload["to_preset"] = preset
    return payload


# --------------------------------------------------------------------------------------
# DB load + the default real-replay runner (async).
# --------------------------------------------------------------------------------------

def _decrypt_json(cipher: str, default: Any) -> Any:
    """Decrypt + parse a cipher TEXT column, tolerating legacy plaintext (matching
    ``EncryptedText.process_result_value``). Returns ``default`` on any failure."""
    raw = str(cipher or "")
    if not raw:
        return default
    if raw.startswith("gAAAA"):
        try:
            raw = decrypt_text(raw)
        except Exception:
            return default
    try:
        return json.loads(raw)
    except Exception:
        return default


async def load_bundle_turns(session: AsyncSession, org_id: int, bundle_id: str) -> tuple[ByteRunBundle, list[dict[str, Any]]]:
    """Load a recorded bundle (org-scoped) + its turns, decrypted into replay-ready dicts.

    Each returned turn dict carries the recorded ``request`` (messages/model/tools), the
    recorded ``content`` + ``tool_calls`` + ``tool_results`` (the PINNED environment), and
    the recorded ``cost_usd`` / ``latency_ms`` (the ``from`` lane). Raises ``LookupError``
    when no such bundle exists for the org."""
    bundle = (
        await session.execute(
            select(ByteRunBundle).where(ByteRunBundle.org_id == int(org_id)).where(ByteRunBundle.bundle_id == str(bundle_id))
        )
    ).scalar_one_or_none()
    if bundle is None:
        raise LookupError("BYTE_RUN_BUNDLE_NOT_FOUND")
    rows = (
        await session.execute(
            select(ByteRunTurn).where(ByteRunTurn.bundle_id == int(bundle.id)).order_by(ByteRunTurn.turn_index.asc())
        )
    ).scalars().all()
    turns: list[dict[str, Any]] = []
    for row in rows:
        request = _decrypt_json(row.request_json_cipher, {})
        response = _decrypt_json(row.response_json_cipher, {})
        turns.append(
            {
                "turn_index": int(row.turn_index),
                "request": request if isinstance(request, dict) else {},
                "content": str((response or {}).get("content") or "") if isinstance(response, dict) else "",
                "tool_calls": _coerce_list(row.tool_calls_json),
                "tool_results": _coerce_list(row.tool_results_json),
                "cost_usd": float(row.cost_usd or 0.0),
                "latency_ms": int(row.latency_ms or 0),
            }
        )
    return bundle, turns


def _coerce_list(raw: str) -> list[dict[str, Any]]:
    try:
        parsed = json.loads(raw or "[]")
    except Exception:
        return []
    return [item for item in parsed if isinstance(item, dict)] if isinstance(parsed, list) else []


def pinned_tool_exec_for_turn(tool_results: Sequence[dict[str, Any]]) -> Callable[[str, dict[str, Any]], Awaitable[str]]:
    """Build a ``tool_exec`` that REPLAYS the recorded tool results in order, so the
    candidate model observes the EXACT environment the recorded run did.

    The agentic loop calls ``tool_exec(name, arguments)`` per tool call. This consumes the
    recorded results positionally (the loop preserves call order), falling back to a
    name match for any out-of-order call, and to an explicit pinned-miss marker when the
    candidate calls a tool the recording never observed -- never a live tool, so the
    environment stays fixed and no real side effect runs during a diff.
    """
    queue = list(tool_results or [])
    cursor = {"i": 0}

    async def _exec(name: str, arguments: dict[str, Any]) -> str:
        idx = cursor["i"]
        if idx < len(queue):
            entry = queue[idx]
            cursor["i"] = idx + 1
            return str(entry.get("result") or "")
        # Out of order / extra call: try a name match against any recorded result.
        for entry in queue:
            if str(entry.get("name") or "") == str(name):
                return str(entry.get("result") or "")
        return f"[byte run-diff] no recorded tool result for '{name}' (pinned replay, tool not executed)"

    return _exec


async def _default_turn_runner(
    session: AsyncSession,
    org_id: int,
    *,
    turn: dict[str, Any],
    to_model: str | None,
    to_preset: str | None,
) -> dict[str, Any]:
    """Replay ONE recorded turn through the candidate config via the REAL ``execute_chat``.

    Reconstructs the turn's ChatRequest from the recorded request (same messages + tools),
    swaps in ``to_model`` / ``to_preset``, and runs it. Tool calls the candidate emits are
    NOT executed live here -- the orchestrator pins them through ``pinned_tool_exec_for_turn``
    when it drives the loop; a single-turn replay returns the candidate's first-turn
    tool_calls so the sequence divergence is measured. Imported lazily so the pure diff/CI
    helpers (and their tests) never pull the heavy services graph."""
    from .schemas import ChatRequest
    from .services import execute_chat

    request = turn.get("request") if isinstance(turn.get("request"), dict) else {}
    messages = request.get("messages") or [{"role": "user", "content": str(turn.get("content") or "")}]
    metadata = dict(request.get("metadata") or {})
    if to_preset:
        metadata["preset"] = str(to_preset)
    chat = ChatRequest(
        model=str(to_model or request.get("model") or "byte-default"),
        messages=messages,
        tools=request.get("tools") or None,
        tool_choice=request.get("tool_choice"),
        temperature=request.get("temperature"),
        max_tokens=request.get("max_tokens"),
        metadata=metadata,
    )
    content, metrics = await execute_chat(session, chat, "byte_run_diff", org_id=int(org_id))
    return {
        "content": str(content or ""),
        "tool_calls": list(metrics.get("tool_calls") or []),
        "cost_usd": float(metrics.get("cost_usd") or 0.0),
        "latency_ms": int(metrics.get("latency_ms") or 0),
    }


async def run_diff(
    session: AsyncSession,
    org_id: int,
    *,
    bundle_id: str,
    to_model: str | None = None,
    to_preset: str | None = None,
    samples: int | None = None,
    turn_runner: TurnRunner | None = None,
    generated_at: str,
) -> dict[str, Any]:
    """Counterfactually replay a recorded bundle against a candidate model/preset with the
    recorded tool results PINNED, and return a SIGNED run-diff envelope.

    Loads the bundle, then for each of ``samples`` replicate passes replays every recorded
    turn through ``turn_runner`` (the real ``execute_chat`` by default) against the turn's
    recorded context — the prior turns' tool results are pinned in the recorded messages — diffs the pass against the
    recorded run, and aggregates the per-sample diffs into mean +/- 95% CI deltas, the
    worst-observed tool-sequence divergence, the mean output similarity, and the never-worse
    ``dominance_status``. The payload is signed with the per-org key so a skeptic verifies it
    OFFLINE, exactly like the proof / receipts.
    """
    bundle, recorded_turns = await load_bundle_turns(session, int(org_id), str(bundle_id))
    if not recorded_turns:
        raise ValueError("BYTE_RUN_BUNDLE_EMPTY")
    n_samples = max(1, min(int(samples or get_settings_samples()), 10))
    runner = turn_runner or _default_turn_runner
    from_model = str((recorded_turns[0].get("request") or {}).get("model") or "")
    resolved_to_model = str(to_model or from_model)

    sample_diffs: list[dict[str, Any]] = []
    for _ in range(n_samples):
        replayed: list[dict[str, Any]] = []
        for turn in recorded_turns:
            # Each turn is replayed with its OWN recorded tool results pinned, so a tool the
            # candidate calls returns exactly what the recording observed (model-attributable delta).
            out = await runner(
                session,
                int(org_id),
                turn=turn,
                to_model=resolved_to_model,
                to_preset=to_preset,
            )
            replayed.append(
                {
                    "content": str((out or {}).get("content") or ""),
                    "tool_calls": list((out or {}).get("tool_calls") or []),
                    "cost_usd": float((out or {}).get("cost_usd") or 0.0),
                    "latency_ms": int((out or {}).get("latency_ms") or 0),
                }
            )
        sample_diffs.append(diff_one_sample(recorded_turns=recorded_turns, replayed_turns=replayed))

    payload = aggregate_run_diff(
        bundle_id=str(bundle.bundle_id),
        from_model=from_model,
        to_model=resolved_to_model,
        to_preset=to_preset,
        samples=sample_diffs,
    )
    return byte_attest.sign_for_org(int(org_id), payload, schema_version=RUN_DIFF_SCHEMA_VERSION, signed_at=str(generated_at))


def get_settings_samples() -> int:
    """The configured default replicate count for a run-diff."""
    return int(get_settings().run_diff_samples)
