from __future__ import annotations

import difflib
import json
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from . import byte_attest, byte_prove
from .crypto import decrypt_text
from .exact_benchmark import run_exact_pair
from .models import ByteRunBundle, ByteRunTurn
from .schemas import ChatRequest

RUN_DIFF_SCHEMA_VERSION = "byte.run_diff.v2"
RUN_DIFF_NOTE = "same-model exact-endpoint replay with recorded tool results pinned"
TurnRunner = Callable[..., Awaitable[dict[str, Any]]]


def _tool_call_names(tool_calls: Sequence[dict[str, Any]]) -> list[str]:
    names: list[str] = []
    for call in tool_calls or []:
        if not isinstance(call, dict):
            continue
        function = call.get("function") if isinstance(call.get("function"), dict) else {}
        names.append(str(function.get("name") or call.get("name") or ""))
    return names


def tool_sequence_divergence(
    recorded: Sequence[dict[str, Any]],
    replayed: Sequence[dict[str, Any]],
) -> int:
    expected = _tool_call_names(recorded)
    actual = _tool_call_names(replayed)
    overlap = min(len(expected), len(actual))
    return sum(1 for index in range(overlap) if expected[index] != actual[index]) + abs(
        len(expected) - len(actual)
    )


def output_similarity(recorded_text: str, replayed_text: str) -> float:
    expected = " ".join(str(recorded_text or "").split())
    actual = " ".join(str(replayed_text or "").split())
    if not expected and not actual:
        return 1.0
    return round(difflib.SequenceMatcher(a=expected, b=actual, autojunk=False).ratio(), 4)


def _safe_delta_pct(from_value: float, to_value: float) -> float:
    return (
        0.0
        if from_value <= 0
        else round(((to_value - from_value) / from_value) * 100.0, 4)
    )


def diff_one_sample(
    *,
    recorded_turns: Sequence[dict[str, Any]],
    replayed_turns: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    from_cost = round(sum(float(turn.get("cost_usd") or 0.0) for turn in recorded_turns), 10)
    to_cost = round(sum(float(turn.get("cost_usd") or 0.0) for turn in replayed_turns), 10)
    from_latency = sum(int(turn.get("latency_ms") or 0) for turn in recorded_turns)
    to_latency = sum(int(turn.get("latency_ms") or 0) for turn in replayed_turns)
    paired = list(zip(recorded_turns, replayed_turns, strict=False))
    divergence = sum(
        tool_sequence_divergence(
            recorded.get("tool_calls") or [],
            replayed.get("tool_calls") or [],
        )
        for recorded, replayed in paired
    ) + abs(len(recorded_turns) - len(replayed_turns))
    similarities = [
        output_similarity(
            str(recorded.get("content") or ""),
            str(replayed.get("content") or ""),
        )
        for recorded, replayed in paired
    ]
    return {
        "from_cost_usd": from_cost,
        "to_cost_usd": to_cost,
        "from_latency_ms": from_latency,
        "to_latency_ms": to_latency,
        "cost_delta_pct": _safe_delta_pct(from_cost, to_cost),
        "latency_delta_pct": _safe_delta_pct(float(from_latency), float(to_latency)),
        "tool_sequence_divergence": divergence,
        "output_similarity": round(sum(similarities) / len(similarities), 4)
        if similarities
        else 1.0,
    }


def aggregate_run_diff(
    *,
    bundle_id: str,
    model: str,
    samples: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    if not samples:
        raise ValueError("BYTE_RUN_DIFF_NO_SAMPLES")
    count = len(samples)
    cost_values = [float(sample["cost_delta_pct"]) for sample in samples]
    latency_values = [float(sample["latency_delta_pct"]) for sample in samples]
    cost_mean, cost_low, cost_high, _cost_width = byte_prove.mean_ci95(cost_values)
    latency_mean, latency_low, latency_high, _latency_width = byte_prove.mean_ci95(
        latency_values
    )
    return {
        "bundle_id": str(bundle_id),
        "model": str(model),
        "cost_delta_pct": cost_mean,
        "latency_delta_pct": latency_mean,
        "tool_sequence_divergence": max(
            int(sample["tool_sequence_divergence"]) for sample in samples
        ),
        "output_similarity": round(
            sum(float(sample["output_similarity"]) for sample in samples) / count,
            4,
        ),
        "samples": count,
        "confidence": {
            "cost_delta_pct_ci95": [cost_low, cost_high],
            "latency_delta_pct_ci95": [latency_low, latency_high],
        },
        "note": RUN_DIFF_NOTE,
    }


def _decrypt_json(cipher: str, default: Any) -> Any:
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


def _coerce_list(raw: str) -> list[dict[str, Any]]:
    try:
        parsed = json.loads(raw or "[]")
    except Exception:
        return []
    return (
        [item for item in parsed if isinstance(item, dict)]
        if isinstance(parsed, list)
        else []
    )


async def load_bundle_turns(
    session: AsyncSession,
    org_id: int,
    bundle_id: str,
) -> tuple[ByteRunBundle, list[dict[str, Any]]]:
    bundle = (
        await session.execute(
            select(ByteRunBundle).where(
                ByteRunBundle.org_id == int(org_id),
                ByteRunBundle.bundle_id == str(bundle_id),
            )
        )
    ).scalar_one_or_none()
    if bundle is None:
        raise LookupError("BYTE_RUN_BUNDLE_NOT_FOUND")
    rows = list(
        (
            await session.execute(
                select(ByteRunTurn)
                .where(ByteRunTurn.bundle_id == int(bundle.id))
                .order_by(ByteRunTurn.turn_index.asc())
            )
        ).scalars()
    )
    turns: list[dict[str, Any]] = []
    for row in rows:
        request = _decrypt_json(row.request_json_cipher, {})
        response = _decrypt_json(row.response_json_cipher, {})
        turns.append(
            {
                "turn_index": int(row.turn_index),
                "request": request if isinstance(request, dict) else {},
                "content": str((response or {}).get("content") or "")
                if isinstance(response, dict)
                else "",
                "tool_calls": _coerce_list(row.tool_calls_json),
                "tool_results": _coerce_list(row.tool_results_json),
                "cost_usd": float(row.cost_usd or 0.0),
                "latency_ms": int(row.latency_ms or 0),
            }
        )
    return bundle, turns


def pinned_tool_exec_for_turn(
    tool_results: Sequence[dict[str, Any]],
) -> Callable[[str, dict[str, Any]], Awaitable[str]]:
    queue = list(tool_results or [])
    cursor = 0

    async def execute(name: str, arguments: dict[str, Any]) -> str:
        nonlocal cursor
        _ = arguments
        if cursor < len(queue):
            result = queue[cursor]
            cursor += 1
            return str(result.get("result") or result.get("output") or "")
        for result in queue:
            if str(result.get("name") or "") == str(name):
                return str(result.get("result") or result.get("output") or "")
        return f"[Byte pinned replay: no recorded result for {name}]"

    return execute


async def _default_turn_runner(
    session: AsyncSession,
    org_id: int,
    *,
    turn: dict[str, Any],
    method_id: str,
    harness: str,
) -> dict[str, Any]:
    request_data = dict(turn.get("request") or {})
    messages = request_data.get("messages")
    if not isinstance(messages, list) or not messages:
        messages = [{"role": "user", "content": str(turn.get("content") or "")}]
    model = str(request_data.get("model") or "")
    if not model:
        raise ValueError("BYTE_RUN_DIFF_MODEL_REQUIRED")
    metadata = dict(request_data.get("metadata") or {})
    metadata["_byte_client"] = {
        "harness": harness,
        "integration": harness,
        "model_alias": model,
    }
    request_data.update({"model": model, "messages": messages, "metadata": metadata})
    request = ChatRequest.model_validate(request_data)
    return await run_exact_pair(
        session,
        org_id,
        request=request,
        method_id=method_id,
        harness=harness,
        api_surface="chat",
    )


async def run_diff(
    session: AsyncSession,
    org_id: int,
    *,
    bundle_id: str,
    samples: int | None = None,
    method_id: str = "byte_exact_reuse",
    harness: str = "admin-run-diff",
    turn_runner: TurnRunner | None = None,
    generated_at: str,
) -> dict[str, Any]:
    bundle, turns = await load_bundle_turns(session, int(org_id), str(bundle_id))
    if not turns:
        raise ValueError("BYTE_RUN_BUNDLE_EMPTY")
    models = {
        str((turn.get("request") or {}).get("model") or "")
        for turn in turns
        if str((turn.get("request") or {}).get("model") or "")
    }
    if len(models) != 1:
        raise ValueError("BYTE_RUN_DIFF_MODEL_MISMATCH")
    model = next(iter(models))
    repetitions = max(1, min(int(samples or 1), 3))
    runner = turn_runner or _default_turn_runner
    task_rows: list[dict[str, Any]] = []
    informational: list[dict[str, Any]] = []
    for _sample_index in range(repetitions):
        for turn in turns:
            measured = await runner(
                session,
                int(org_id),
                turn=turn,
                method_id=method_id,
                harness=harness,
            )
            task_rows.append(
                byte_prove._task_proof_row(
                    json.dumps(turn.get("request") or {}, sort_keys=True, default=str),
                    measured,
                )
            )
            informational.append(
                {
                    "from_cost_usd": float(turn.get("cost_usd") or 0.0),
                    "to_cost_usd": float(measured.get("byte_cost") or 0.0),
                    "from_latency_ms": int(turn.get("latency_ms") or 0),
                    "to_latency_ms": int(measured.get("byte_latency") or 0),
                    "cost_delta_pct": _safe_delta_pct(
                        float(turn.get("cost_usd") or 0.0),
                        float(measured.get("byte_cost") or 0.0),
                    ),
                    "latency_delta_pct": _safe_delta_pct(
                        float(turn.get("latency_ms") or 0),
                        float(measured.get("byte_latency") or 0),
                    ),
                    "tool_sequence_divergence": tool_sequence_divergence(
                        turn.get("tool_calls") or [],
                        measured.get("byte_tool_calls") or [],
                    ),
                    "output_similarity": output_similarity(
                        str(turn.get("content") or ""),
                        str(measured.get("byte_output") or ""),
                    ),
                }
            )
    proof = byte_prove.build_proof_payload(
        suite_source="run_bundle",
        samples_per_task=repetitions,
        task_rows=task_rows,
        generated_at=generated_at,
    )
    payload = {
        "schema_version": RUN_DIFF_SCHEMA_VERSION,
        "generated_at": generated_at,
        "bundle_id": str(bundle.bundle_id),
        "model": model,
        "method_id": method_id,
        "harness": harness,
        "pinned_tool_results": True,
        "recorded_tool_results": sum(len(turn.get("tool_results") or []) for turn in turns),
        "proof": proof,
        "informational_recorded_delta": aggregate_run_diff(
            bundle_id=str(bundle.bundle_id),
            model=model,
            samples=informational,
        ),
        "note": RUN_DIFF_NOTE,
    }
    return byte_attest.sign_for_org(
        int(org_id),
        payload,
        schema_version=RUN_DIFF_SCHEMA_VERSION,
        signed_at=str(generated_at),
    )
