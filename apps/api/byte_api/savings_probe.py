"""Live shadow-baseline counterfactual sampler for the Savings Ledger.

On a sampled fraction of served chat requests this module ALSO runs the cheap
one-model baseline that Byte's savings claim is measured against, then records a
``ByteRequestProbe`` row holding Byte's actual cost / latency / output-hash beside
that baseline's, the signed deltas between them, how equivalence was checked, and
a rolled-up ``dominance_status``. This turns a projected saving into an audited,
counterfactually-measured one.

The sampler is fully decoupled from the request path:

  - The actual baseline provider call is INJECTED as ``run_baseline`` — this module
    never builds a provider payload, so the served response is untouched.
  - Every baseline runs in its OWN fresh session (never a request session) so a
    probe write can never poison the served request's transaction.
  - A module-level semaphore bounds shadow concurrency so baselines can't pile up.
  - ``record_chat_probe`` NEVER raises: any failure returns ``None`` and writes
    nothing. It is fire-and-forget (the caller schedules it with create_task), so a
    probe failure must never affect — or even be observable by — the served request.

Default probe rate is 0.0 and the feature is gated off, so adding this module is
never-worse: it does nothing until an operator opts in.
"""

from __future__ import annotations

import asyncio
import hashlib
import random
from collections.abc import Awaitable, Callable
from typing import Any

from .models import ByteRequestProbe

# dominance_status verdicts for a single shadow-baseline comparison.
DOMINANT = "dominant"
TRADEOFF = "tradeoff"
DOMINATED = "dominated"
NEUTRAL = "neutral"

# equivalence verdicts (kept short to fit the String(40) column).
EQUIVALENT = "equivalent"
DIVERGENT = "divergent"


def should_probe_request(settings: Any) -> bool:
    """Decide whether to run a shadow baseline for THIS request.

    Returns ``True`` only when the feature is enabled AND a uniform draw falls
    under ``ledger_probe_rate``. With the default rate of ``0.0`` (or the feature
    disabled) this never fires, so the served path is unchanged. Plain ``random``
    is sufficient — the sample is statistical, not security-sensitive.
    """
    if not getattr(settings, "ledger_probe_enabled", False):
        return False
    try:
        rate = float(getattr(settings, "ledger_probe_rate", 0.0))
    except (TypeError, ValueError):
        return False
    return random.random() < rate


# Keyed by running-loop id: an asyncio.Semaphore binds to the loop it is first
# awaited in, so a single global instance breaks across loops (e.g. test runs).
_PROBE_SEMAPHORES: dict[int, asyncio.Semaphore] = {}


def _probe_semaphore(settings: Any) -> asyncio.Semaphore:
    """Lazily build (per running loop) the semaphore that bounds shadow baselines.

    Sized from ``ledger_probe_max_concurrency`` (floored at 1). One instance is
    cached per event loop so the bound holds within a loop without leaking a
    cross-loop semaphore into a fresh loop.
    """
    loop = asyncio.get_running_loop()
    key = id(loop)
    sem = _PROBE_SEMAPHORES.get(key)
    if sem is None:
        try:
            limit = int(getattr(settings, "ledger_probe_max_concurrency", 1))
        except (TypeError, ValueError):
            limit = 1
        sem = asyncio.Semaphore(max(1, limit))
        _PROBE_SEMAPHORES[key] = sem
    return sem


def _output_hash(text: str) -> str:
    """SHA-256 of an output, used to compare Byte vs baseline content cheaply."""
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def _normalize(text: str) -> str:
    """Lowercase and collapse all runs of whitespace for an equivalence compare."""
    return " ".join((text or "").split()).lower()


def default_equivalence(byte_output: str, baseline_output: str) -> tuple[str, str]:
    """Built-in equivalence check: normalized exact-match of the two outputs.

    Lowercases and collapses whitespace on both sides, then compares. Returns
    ``(accuracy_method, verdict)`` where ``accuracy_method`` is ``"normalized_exact"``
    and ``verdict`` is ``"equivalent"`` or ``"divergent"``. Conservative by design:
    only a true normalized match is called equivalent, so the honesty check can
    never over-credit Byte. Never raises.
    """
    verdict = EQUIVALENT if _normalize(byte_output) == _normalize(baseline_output) else DIVERGENT
    return "normalized_exact", verdict


def _dominance_status(signed_cost_delta: float, signed_latency_delta: int, verdict: str) -> str:
    """Roll a single comparison up to a dominance verdict.

    Signed deltas are ``byte - baseline``: NEGATIVE means Byte is cheaper / faster.
    A claimed win must not regress quality, so quality gates the verdict:

      - ``dominant``  : Byte is cheaper (or same cost) AND the outputs are equivalent
                        AND Byte is not slower — a clean, honest win.
      - ``dominated`` : Byte costs more AND is not equivalent (or also slower) — the
                        baseline was the better choice on this request.
      - ``tradeoff``  : any mixed outcome (e.g. cheaper but divergent, or equivalent
                        but slower / pricier) — no clean win is claimed.

    Conservative: only a non-regressing, non-slower, no-cheaper-cost case earns
    ``dominant``. Never raises.
    """
    equivalent = verdict == EQUIVALENT
    cheaper_or_equal = signed_cost_delta <= 0
    not_slower = signed_latency_delta <= 0
    if equivalent and cheaper_or_equal and not_slower:
        return DOMINANT
    if not equivalent and signed_cost_delta > 0:
        return DOMINATED
    return TRADEOFF


async def record_chat_probe(
    *,
    org_id: int,
    request_id: str,
    byte_cost_usd: float,
    byte_latency_ms: int,
    byte_output: str,
    baseline_alias: str,
    run_baseline: Callable[[], Awaitable[tuple[str, float, int]]],
    session_factory: Callable[[], Any],
    settings: Any,
    score_equivalence: Callable[[str, str], tuple[str, str]] | None = None,
) -> None:
    """Run one shadow baseline and persist a counterfactual probe row.

    ``run_baseline`` is injected by the caller (services.py) and is the ONLY thing
    that touches a provider: an awaitable returning
    ``(baseline_output, baseline_cost_usd, baseline_latency_ms)`` for the cheap
    one-model baseline. This module builds no provider payload of its own.

    Flow: acquire the concurrency semaphore, open a FRESH session via
    ``session_factory`` (never a passed-in request session), call ``run_baseline``,
    compute signed deltas (``byte - baseline``), hash both outputs, score
    equivalence (via ``score_equivalence`` if given, else ``default_equivalence``),
    derive a ``dominance_status``, INSERT a ``ByteRequestProbe`` row and commit.

    EVERYTHING is wrapped so this NEVER raises and returns ``None`` on any failure —
    a probe must never affect the served request. Intended to be fired with
    ``asyncio.create_task`` and left to run.
    """
    try:
        async with _probe_semaphore(settings):
            baseline_output, baseline_cost_usd, baseline_latency_ms = await run_baseline()

            baseline_cost_usd = float(baseline_cost_usd)
            baseline_latency_ms = int(baseline_latency_ms)
            byte_cost = float(byte_cost_usd)
            byte_latency = int(byte_latency_ms)

            signed_cost_delta = byte_cost - baseline_cost_usd
            signed_latency_delta = byte_latency - baseline_latency_ms

            scorer = score_equivalence or default_equivalence
            try:
                accuracy_method, verdict = scorer(byte_output, baseline_output)
            except Exception:
                # A custom scorer must not be able to break the probe; fall back to
                # the conservative built-in (worst case it just reads "divergent").
                accuracy_method, verdict = default_equivalence(byte_output, baseline_output)

            row = ByteRequestProbe(
                org_id=org_id,
                request_id=str(request_id or ""),
                byte_cost_usd=byte_cost,
                byte_latency_ms=byte_latency,
                byte_output_hash=_output_hash(byte_output),
                baseline_alias=str(baseline_alias or ""),
                baseline_cost_usd=baseline_cost_usd,
                baseline_latency_ms=baseline_latency_ms,
                baseline_output_hash=_output_hash(baseline_output),
                signed_cost_delta=signed_cost_delta,
                signed_latency_delta=signed_latency_delta,
                accuracy_method=str(accuracy_method),
                equivalence_verdict=str(verdict),
                dominance_status=_dominance_status(signed_cost_delta, signed_latency_delta, verdict),
            )
            async with session_factory() as probe_session:
                probe_session.add(row)
                await probe_session.commit()
    except Exception:
        # Fire-and-forget: a probe failure (provider error, DB error, anything) must
        # never surface to — or affect — the served request.
        return None
    return None
