"""Byte turn-level run RECORDER (F-proof, the recorder half).

WHAT THIS RECORDS (read before trusting a bundle): the gateway already records the
economic + decision ledger of every request, but NOT the prompt / response /
streaming-delta / tool I/O of an agentic session. This module is that one
genuinely-missing primitive: it tees the agent<->LLM I/O of an agentic session
into a durable, encrypted run bundle (``ByteRunBundle`` + ``ByteRunTurn``) so a
later ``run-diff`` can replay the session counterfactually against a different
model/preset with the recorded TOOL RESULTS PINNED.

THE TEE IS NON-PERTURBING (the load-bearing invariant). Streaming deltas are
buffered into the active turn AFTER they are yielded to the client, each stamped
with its wall-clock arrival offset in milliseconds; the turn is flushed to the DB
only AFTER it closes. The recorder never sits between the provider and the client
on the token path, never awaits a DB write before forwarding a delta, and an
exception inside it is swallowed (best-effort) -- so it can never block the stream
or move TTFT / inter-token timing. Replay reconstructs the original timing from the
recorded arrival offsets, not from a live clock.

RECURSION HANDLING (record each turn ONCE). An agentic session re-calls
``execute_chat`` once per model turn (the loop's ``model_call``). The recorder is
opened ONCE at the outermost agentic-session level and stored in a contextvar; each
nested ``execute_chat`` records exactly one turn into that active recorder,
correlated by the request_id the gateway minted for that turn. A nested call never
opens a second bundle, so the recursion is recorded as N turns in ONE bundle, never
N nested bundles.

ON BY DEFAULT + OPT-OUT + RETENTION. The recorder runs automatically for agentic
sessions when the env ``BYTE_RUN_RECORDER`` is on (default TRUE) AND the org keeps
``byte_optimization_settings.run_recorder_enabled`` (per-org opt-out). A retention
cap (``BYTE_RUN_RECORDER_RETENTION_BUNDLES``) keeps only the most recent N bundles
per org so storage is bounded.

The module is split so the pure shaping helpers (``bundle_contract`` /
``_turn_contract`` / the delta buffer) carry no DB or provider dependency and are
unit-tested directly; the persistence is a small set of async functions the
services layer calls.
"""

from __future__ import annotations

import contextvars
import json
import time
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from .config import get_settings
from .models import ByteOptimizationSettings, ByteRunBundle, ByteRunTurn

# The contextvar that holds the ACTIVE recorder for the current agentic session. Only
# the OUTERMOST scope sets it (and resets it on exit); nested ``execute_chat`` model
# turns see the same recorder and record one turn each, so the recursion is recorded
# as N turns in ONE bundle, never as nested bundles. Defaults to None (no recording).
_ACTIVE_RECORDER: contextvars.ContextVar[RunRecorder | None] = contextvars.ContextVar(
    "byte_active_run_recorder", default=None
)


def active_recorder() -> RunRecorder | None:
    """The recorder owning the current agentic session, or None when not recording."""
    return _ACTIVE_RECORDER.get()


@dataclass(slots=True)
class _DeltaBuffer:
    """An ordered, append-only buffer of streaming deltas for ONE turn.

    Each entry is ``{"i": ordinal, "t_ms": arrival_offset_ms, "text": delta}``. The
    offset is measured from the turn's start with a monotonic clock and captured
    AFTER the delta was yielded to the client, so buffering never gates token
    delivery and replay can reconstruct the original inter-token timing from data.
    """

    started_at: float = field(default_factory=time.perf_counter)
    items: list[dict[str, Any]] = field(default_factory=list)

    def record(self, text: str) -> None:
        # Cheap, non-blocking: an append + one monotonic read. No I/O, no await.
        self.items.append(
            {
                "i": len(self.items),
                "t_ms": round((time.perf_counter() - self.started_at) * 1000.0, 3),
                "text": str(text),
            }
        )

    def ordered(self) -> list[dict[str, Any]]:
        return list(self.items)


@dataclass(slots=True)
class _PendingTurn:
    """A turn being assembled in memory before its single DB flush."""

    turn_index: int
    request: dict[str, Any]
    deltas: _DeltaBuffer = field(default_factory=_DeltaBuffer)
    response_text: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_results: list[dict[str, Any]] = field(default_factory=list)
    request_id: int = 0
    finish_reason: str = ""
    cost_usd: float = 0.0
    latency_ms: int = 0


class RunRecorder:
    """Owns the in-memory state of ONE recorded agentic session.

    Created at the outermost agentic scope. Turn lifecycle:
      * ``begin_turn(request)`` opens a pending turn (and first COMMITS any previously
        open turn, so a prior turn's tool results -- captured between turns -- attach to
        the turn that requested them). Its deltas buffer starts now.
      * ``record_delta(text)`` buffers a streamed delta (non-blocking, no await).
      * ``set_turn_output(...)`` stamps the model output onto the open turn but keeps it
        open so the tool calls it requested can attach their results next.
      * ``record_tool_result(...)`` attaches a pinned tool observation to the open turn.
      * ``finalize()`` commits the last open turn at session end.

    Each turn commits exactly ONCE, de-duped by the request_id the gateway minted, so the
    ``execute_chat`` recursion records N turns in ONE bundle and never double-records. The
    DB persistence is done by ``persist_bundle`` AFTER the session closes, so no write ever
    sits on the token path.
    """

    __slots__ = ("_current", "_next_index", "_seen_request_ids", "_turns", "bundle_id", "label", "org_id", "session_id")

    def __init__(self, *, org_id: int, session_id: str = "", label: str = "") -> None:
        self.org_id = int(org_id)
        self.bundle_id = uuid4().hex
        self.session_id = str(session_id or "")
        self.label = str(label or "")
        self._turns: list[_PendingTurn] = []
        self._current: _PendingTurn | None = None
        # request_ids already committed, so a re-entrant call for the same turn (or a
        # spurious re-commit) can never append a second turn for it.
        self._seen_request_ids: set[int] = set()
        self._next_index = 0

    # -- turn lifecycle -----------------------------------------------------------------

    def begin_turn(self, request_payload: dict[str, Any]) -> _PendingTurn:
        """Open a pending turn (one model turn of the loop). Commits any previously open
        turn first so its tool results (captured between turns) attach to it."""
        self._commit_current()
        turn = _PendingTurn(turn_index=self._next_index, request=dict(request_payload or {}))
        self._next_index += 1
        self._current = turn
        return turn

    def record_delta(self, text: str) -> None:
        """Buffer ONE streamed delta into the current turn. Non-blocking, best-effort."""
        if self._current is not None and text:
            self._current.deltas.record(text)

    def set_turn_output(
        self,
        *,
        request_id: int,
        response_text: str,
        tool_calls: list[dict[str, Any]] | None,
        finish_reason: str,
        cost_usd: float,
        latency_ms: int,
    ) -> None:
        """Stamp the model output onto the open turn WITHOUT committing it, so the tool
        calls this turn requested can still attach their results. A no-op when no turn is
        open. The turn commits on the next ``begin_turn`` or on ``finalize``."""
        turn = self._current
        if turn is None:
            return
        turn.request_id = int(request_id or 0)
        turn.response_text = str(response_text or "")
        turn.tool_calls = [tc for tc in (tool_calls or []) if isinstance(tc, dict)]
        turn.finish_reason = str(finish_reason or "")
        turn.cost_usd = float(cost_usd or 0.0)
        turn.latency_ms = int(latency_ms or 0)

    def record_tool_result(self, *, name: str, arguments: Any, result: str, ok: bool = True, cached: bool = False) -> None:
        """Attach a tool call + its result to the open turn's pinned environment."""
        if self._current is None:
            return
        self._current.tool_results.append(
            {"name": str(name), "arguments": arguments, "result": str(result), "ok": bool(ok), "cached": bool(cached)}
        )

    def finalize(self) -> None:
        """Commit the last open turn at session end. Safe to call more than once."""
        self._commit_current()

    def abandon_turn(self) -> None:
        """Drop the current pending turn without committing it (e.g. a turn that errored
        before producing a usable observation). Never raises."""
        self._current = None

    def _commit_current(self) -> None:
        """Append the open turn to the bundle, de-duped by request_id. The de-dup is what
        makes the ``execute_chat`` recursion record each turn exactly once."""
        turn = self._current
        self._current = None
        if turn is None:
            return
        rid = int(turn.request_id or 0)
        if rid and rid in self._seen_request_ids:
            return
        if rid:
            self._seen_request_ids.add(rid)
        self._turns.append(turn)

    # -- read-only views ----------------------------------------------------------------

    @property
    def turns(self) -> list[_PendingTurn]:
        return list(self._turns)

    @property
    def turn_count(self) -> int:
        return len(self._turns)


# --------------------------------------------------------------------------------------
# Pure shaping helpers (NO DB / NO provider). These build the on-the-wire contract the
# CLI renders, so they are unit-tested directly with hand-built turns.
# --------------------------------------------------------------------------------------

def turn_total_cost(turns: list[_PendingTurn]) -> float:
    return round(sum(float(t.cost_usd or 0.0) for t in turns), 10)


def _turn_summary(turn: _PendingTurn, *, has_tool_results: bool) -> dict[str, Any]:
    """The per-turn shape inside a LISTED bundle contract (no raw I/O)."""
    return {
        "turn_index": int(turn.turn_index),
        "depends_on": [int(turn.turn_index) - 1] if int(turn.turn_index) > 0 else [],
        "selected_alias": str((turn.request or {}).get("model") or ""),
        "finish_reason": str(turn.finish_reason or ""),
        "cost_usd": round(float(turn.cost_usd or 0.0), 10),
        "latency_ms": int(turn.latency_ms or 0),
        "tool_calls": [{"name": str((tc.get("function") or {}).get("name") or tc.get("name") or "")} for tc in turn.tool_calls],
        "has_tool_results": bool(has_tool_results),
    }


def bundle_contract(
    *,
    bundle_id: str,
    session_id: str,
    label: str,
    created_at: str,
    turns: list[_PendingTurn],
    has_tool_results_by_index: dict[int, bool] | None = None,
) -> dict[str, Any]:
    """Assemble the run-bundle contract the CLI renders. PURE.

    Shape (BACKEND emits, CLI renders, MUST match)::

        {bundle_id, session_id, label, created_at, turn_count, total_cost_usd,
         turns:[{turn_index, depends_on, selected_alias, finish_reason, cost_usd,
                 latency_ms, tool_calls:[{name}], has_tool_results:bool}]}
    """
    flags = has_tool_results_by_index or {}
    return {
        "bundle_id": str(bundle_id),
        "session_id": str(session_id or ""),
        "label": str(label or ""),
        "created_at": str(created_at or ""),
        "turn_count": len(turns),
        "total_cost_usd": turn_total_cost(turns),
        "turns": [
            _turn_summary(turn, has_tool_results=bool(flags.get(int(turn.turn_index), bool(turn.tool_results))))
            for turn in turns
        ],
    }


# --------------------------------------------------------------------------------------
# Activation gate + persistence (async). The services layer opens a recorder for an
# agentic session, records turns through it, then calls these to flush + prune.
# --------------------------------------------------------------------------------------

async def recorder_enabled_for_org(session: AsyncSession, org_id: int) -> bool:
    """True when the recorder should run for this org: the env ceiling is on AND the
    org has not opted out. A missing settings row reads as the default (ON), so a fresh
    org records by default; an explicit ``run_recorder_enabled=False`` opts out."""
    if not get_settings().run_recorder_enabled:
        return False
    row = (
        await session.execute(
            select(ByteOptimizationSettings.run_recorder_enabled).where(ByteOptimizationSettings.org_id == int(org_id))
        )
    ).first()
    if row is None:
        return True
    return bool(row[0])


async def open_session_recorder(
    session: AsyncSession, org_id: int, *, session_id: str = "", label: str = ""
) -> RunRecorder | None:
    """Open a recorder for an agentic session and install it as the active one, when
    recording is enabled for the org AND no recorder is already active (so a nested
    call never opens a second bundle). Returns the recorder, or None when not recording.
    The caller MUST pair this with ``close_session_recorder`` in a finally block."""
    if active_recorder() is not None:
        return None
    if not await recorder_enabled_for_org(session, int(org_id)):
        return None
    recorder = RunRecorder(org_id=int(org_id), session_id=session_id, label=label)
    _ACTIVE_RECORDER.set(recorder)
    return recorder


def close_active_recorder() -> None:
    """Clear the active recorder. Safe to call unconditionally in a finally block."""
    _ACTIVE_RECORDER.set(None)


async def persist_bundle(session: AsyncSession, recorder: RunRecorder, *, status: str = "complete") -> str | None:
    """Persist a recorded bundle + its turns and prune to the retention cap. Best-effort:
    returns the ``bundle_id`` on success, None on a recorded-but-empty session, and
    swallows nothing (the caller wraps it so a recorder failure never fails the request).

    The encrypted request / response / deltas are written through the ``EncryptedText``
    columns, exactly like ``ByteChatMessage.content``, so the I/O is encrypted at rest.
    """
    turns = recorder.turns
    if not turns:
        return None
    bundle = ByteRunBundle(
        org_id=int(recorder.org_id),
        bundle_id=str(recorder.bundle_id),
        session_id=str(recorder.session_id or ""),
        label=str(recorder.label or ""),
        turn_count=len(turns),
        status=str(status or "complete"),
    )
    session.add(bundle)
    await session.flush()  # assign bundle.id for the turn FK
    for turn in turns:
        session.add(
            ByteRunTurn(
                bundle_id=int(bundle.id),
                turn_index=int(turn.turn_index),
                depends_on_json=json.dumps([int(turn.turn_index) - 1] if int(turn.turn_index) > 0 else []),
                request_json_cipher=json.dumps(turn.request, default=str),
                response_json_cipher=json.dumps({"content": turn.response_text}, default=str),
                deltas_json_cipher=json.dumps(turn.deltas.ordered(), default=str),
                tool_calls_json=json.dumps(turn.tool_calls, default=str),
                tool_results_json=json.dumps(turn.tool_results, default=str),
                request_id=int(turn.request_id or 0),
                finish_reason=str(turn.finish_reason or ""),
                cost_usd=float(turn.cost_usd or 0.0),
                latency_ms=int(turn.latency_ms or 0),
            )
        )
    await session.flush()
    await _prune_retention(session, int(recorder.org_id))
    await session.commit()
    return str(recorder.bundle_id)


async def _prune_retention(session: AsyncSession, org_id: int) -> None:
    """Keep only the most recent N bundles for the org (N = the retention cap), deleting
    older bundles and their turns so recorded storage stays bounded."""
    cap = int(get_settings().run_recorder_retention_bundles)
    keep_ids = [
        int(row[0])
        for row in (
            await session.execute(
                select(ByteRunBundle.id)
                .where(ByteRunBundle.org_id == int(org_id))
                .order_by(ByteRunBundle.created_at.desc(), ByteRunBundle.id.desc())
                .limit(cap)
            )
        ).all()
    ]
    stale_ids = [
        int(row[0])
        for row in (
            await session.execute(
                select(ByteRunBundle.id)
                .where(ByteRunBundle.org_id == int(org_id))
                .where(ByteRunBundle.id.notin_(keep_ids) if keep_ids else True)
            )
        ).all()
    ]
    if not stale_ids:
        return
    await session.execute(delete(ByteRunTurn).where(ByteRunTurn.bundle_id.in_(stale_ids)))
    await session.execute(delete(ByteRunBundle).where(ByteRunBundle.id.in_(stale_ids)))


# --------------------------------------------------------------------------------------
# Read API (async) for the CLI: list bundles + fetch one bundle in the rendered contract.
# These DECRYPT only the per-turn fields needed for the summary contract (no raw prompt /
# response text leaves here), so a list/detail view never returns the encrypted I/O.
# --------------------------------------------------------------------------------------

async def list_bundles(session: AsyncSession, org_id: int, *, limit: int = 50) -> list[dict[str, Any]]:
    """The org's most recent recorded bundles, newest first, in the list-contract shape.

    Each entry mirrors the ``bundle_contract`` summary (bundle_id, session_id, label,
    created_at, turn_count, total_cost_usd) plus a light per-turn list with finish_reason /
    cost / latency / tool-call names -- the same shape ``GET /api/v1/runs/{id}`` returns, so
    the CLI renders a list and a detail view from one contract."""
    bundles = (
        await session.execute(
            select(ByteRunBundle)
            .where(ByteRunBundle.org_id == int(org_id))
            .order_by(ByteRunBundle.created_at.desc(), ByteRunBundle.id.desc())
            .limit(max(1, int(limit)))
        )
    ).scalars().all()
    out: list[dict[str, Any]] = []
    for bundle in bundles:
        out.append(await _bundle_to_contract(session, bundle))
    return out


async def get_bundle(session: AsyncSession, org_id: int, bundle_id: str) -> dict[str, Any]:
    """Fetch ONE recorded bundle (org-scoped) in the rendered contract. Raises
    ``LookupError`` when no such bundle exists for the org."""
    bundle = (
        await session.execute(
            select(ByteRunBundle)
            .where(ByteRunBundle.org_id == int(org_id))
            .where(ByteRunBundle.bundle_id == str(bundle_id))
        )
    ).scalar_one_or_none()
    if bundle is None:
        raise LookupError("BYTE_RUN_BUNDLE_NOT_FOUND")
    return await _bundle_to_contract(session, bundle)


async def _bundle_to_contract(session: AsyncSession, bundle: ByteRunBundle) -> dict[str, Any]:
    """Reconstruct the rendered bundle contract from a persisted bundle + its turns.

    Rebuilds lightweight ``_PendingTurn`` objects from the rows (decrypting only the request
    to recover the per-turn ``selected_alias``; the tool-result presence is read from the
    stored ``tool_results_json`` length) so the SAME pure ``bundle_contract`` shapes a live
    and a persisted bundle identically."""
    rows = (
        await session.execute(
            select(ByteRunTurn).where(ByteRunTurn.bundle_id == int(bundle.id)).order_by(ByteRunTurn.turn_index.asc())
        )
    ).scalars().all()
    turns: list[_PendingTurn] = []
    flags: dict[int, bool] = {}
    for row in rows:
        request = _decrypt_json_for_summary(row.request_json_cipher)
        turn = _PendingTurn(turn_index=int(row.turn_index), request=request)
        turn.tool_calls = _coerce_dict_list(row.tool_calls_json)
        turn.finish_reason = str(row.finish_reason or "")
        turn.cost_usd = float(row.cost_usd or 0.0)
        turn.latency_ms = int(row.latency_ms or 0)
        turns.append(turn)
        flags[int(row.turn_index)] = bool(_coerce_dict_list(row.tool_results_json))
    return bundle_contract(
        bundle_id=str(bundle.bundle_id),
        session_id=str(bundle.session_id or ""),
        label=str(bundle.label or ""),
        created_at=bundle.created_at.isoformat() if bundle.created_at else "",
        turns=turns,
        has_tool_results_by_index=flags,
    )


def _decrypt_json_for_summary(cipher: str) -> dict[str, Any]:
    """Decrypt + parse a request cipher into a dict, tolerating legacy plaintext (matching
    ``EncryptedText``). The ORM already decrypts on read, so ``cipher`` is normally plain
    JSON here; the gAAAA guard is a defensive fallback. Returns ``{}`` on any failure."""
    from .crypto import decrypt_text

    raw = str(cipher or "")
    if not raw:
        return {}
    if raw.startswith("gAAAA"):
        try:
            raw = decrypt_text(raw)
        except Exception:
            return {}
    try:
        parsed = json.loads(raw)
    except Exception:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _coerce_dict_list(raw: str) -> list[dict[str, Any]]:
    try:
        parsed = json.loads(raw or "[]")
    except Exception:
        return []
    return [item for item in parsed if isinstance(item, dict)] if isinstance(parsed, list) else []
