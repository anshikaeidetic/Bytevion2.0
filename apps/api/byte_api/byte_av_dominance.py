"""Paired-baseline dominance proof framework for the media pipeline.

Every (sampled) media request produces a `ByteMediaProbe` row containing
Byte's actual cost / latency / accuracy AND two shadow baselines:
  - single-model: the SAME model Byte routed to, called naively
  - multi-model: the user's `default_alias` (one-model-for-everything baseline)
The headline `dominance_status='win'` requires BOTH baselines to lose on
cost AND accuracy not to regress past `BYTE_AV_ACCURACY_FLOOR`. Anything
weaker rolls up as `partial_win`, `tie`, or `loss`.
"""

from __future__ import annotations

import asyncio
import hashlib
import random
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from sqlalchemy import desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from .config import get_settings
from .db import SessionLocal
from .models import ByteMediaProbe

WIN = "win"
PARTIAL_WIN = "partial_win"
TIE = "tie"
LOSS = "loss"
NEUTRAL = "neutral"


QA_RUBRIC = (
    "You are scoring two answers (A=byte, B=baseline) to the same user question "
    "grounded in the same media. Score each on a 5-point scale for "
    "(1) factual grounding, (2) completeness, (3) accuracy of timestamps / speakers / visual references, "
    "(4) absence of hallucination. Return JSON: "
    '{"verdict": "equivalent" | "byte_better" | "baseline_better", "byte_score": int, '
    '"baseline_score": int, "reason": str}.'
)


@dataclass(slots=True)
class BaselineResult:
    provider: str = ""
    alias: str = ""
    cost_usd: float | None = None
    latency_ms: int | None = None
    output_hash: str = ""
    accuracy_score: float | None = None


@dataclass(slots=True)
class ProbeResult:
    id: str = field(default_factory=lambda: uuid4().hex)
    modality: str = ""
    qclass: str = ""
    provider_chosen: str = ""
    byte_cost_usd: float = 0.0
    byte_latency_ms: int = 0
    byte_output_hash: str = ""
    single_model: BaselineResult = field(default_factory=BaselineResult)
    multi_model: BaselineResult = field(default_factory=BaselineResult)
    accuracy_method: str = ""
    judge_model: str = ""

    def signed_deltas(self) -> tuple[tuple[float | None, int | None], tuple[float | None, int | None]]:
        single = self._signed(self.single_model)
        multi = self._signed(self.multi_model)
        return single, multi

    def _signed(self, baseline: BaselineResult) -> tuple[float | None, int | None]:
        cost = None if baseline.cost_usd is None else baseline.cost_usd - self.byte_cost_usd
        latency = None if baseline.latency_ms is None else baseline.latency_ms - self.byte_latency_ms
        return cost, latency

    def dominance_status(self) -> str:
        settings = get_settings()
        require_both = settings.av_require_both_wins
        floor = settings.av_accuracy_floor

        # A win must rest on measured accuracy. cost_estimate rows replay route
        # economics with no shadow baseline run, so accuracy was never proven —
        # they stay NEUTRAL rather than claiming a win on cost alone.
        if self.accuracy_method == "cost_estimate":
            return NEUTRAL

        single_present = self.single_model.cost_usd is not None
        multi_present = self.multi_model.cost_usd is not None
        if not single_present and not multi_present:
            return NEUTRAL

        single_cost_delta, _ = self._signed(self.single_model)
        multi_cost_delta, _ = self._signed(self.multi_model)
        single_acc = self.single_model.accuracy_score
        multi_acc = self.multi_model.accuracy_score

        def baseline_lost(cost_delta: float | None, accuracy: float | None) -> bool:
            if cost_delta is None or cost_delta <= 0:
                return False
            return not (accuracy is not None and accuracy < floor)

        single_lost = single_present and baseline_lost(single_cost_delta, single_acc)
        multi_lost = multi_present and baseline_lost(multi_cost_delta, multi_acc)

        present = int(single_present) + int(multi_present)
        lost = int(single_lost) + int(multi_lost)
        if require_both and present == 1:
            return PARTIAL_WIN
        if require_both and present == 2:
            if lost == 2:
                return WIN
            if lost == 1:
                return PARTIAL_WIN
            return LOSS
        if lost == present and present > 0:
            return WIN
        if lost > 0:
            return PARTIAL_WIN
        return LOSS


def output_hash(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


# Levenshtein word cap: a full O(ref x hyp) table on hour-long transcripts is
# quadratic in memory; the DP keeps two rows and inputs are windowed to the cap.
_WER_MAX_WORDS = 4000


def wer_capped(reference: str, hypothesis: str, *, max_words: int = _WER_MAX_WORDS) -> tuple[float, bool]:
    """(WER, truncated) via two-row Levenshtein. Over-cap inputs are compared on
    their first `max_words` words and flagged truncated so callers can mark the score."""
    ref = (reference or "").split()
    hyp = (hypothesis or "").split()
    truncated = len(ref) > max_words or len(hyp) > max_words
    ref = ref[:max_words]
    hyp = hyp[:max_words]
    if not ref:
        return (0.0 if not hyp else 1.0), truncated
    previous = list(range(len(hyp) + 1))
    for i, ref_word in enumerate(ref, start=1):
        current = [i] + [0] * len(hyp)
        for j, hyp_word in enumerate(hyp, start=1):
            cost = 0 if ref_word == hyp_word else 1
            current[j] = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost)
        previous = current
    return previous[-1] / len(ref), truncated


def wer(reference: str, hypothesis: str) -> float:
    return wer_capped(reference, hypothesis)[0]


def probe_from_voice_intake(
    *,
    provider_alias: str,
    model_ref: str,
    full_cost_usd: float,
    byte_cost_usd: float,
    provider_latency_ms: int,
    transcript_text: str,
) -> ProbeResult:
    """Build a ProbeResult from persisted voice-route economics (cost_estimate basis).

    Only the route decision's recorded costs are replayed. The naive baseline's
    latency and accuracy were never measured — they persist as None; the basis
    stays explicit via accuracy_method="cost_estimate", and such rows are
    excluded from workspace win-rates. A zero recorded direct cost (unpriced
    route) yields cost None rather than a fabricated comparison.
    """
    text_hash = output_hash(transcript_text)
    baseline_cost = full_cost_usd if full_cost_usd > 0 else None
    single = BaselineResult(
        provider=provider_alias,
        alias=model_ref,
        cost_usd=baseline_cost,
        latency_ms=None,
        output_hash=text_hash,
        accuracy_score=None,
    )
    # Only the single-model (same-model naive) baseline was replayed here; the
    # multi-model baseline was never measured, so it stays empty rather than
    # duplicating the single cost and being counted as a second lost baseline.
    multi = BaselineResult()
    return ProbeResult(
        modality="audio",
        qclass="transcription",
        provider_chosen=f"{provider_alias}/{model_ref}",
        byte_cost_usd=byte_cost_usd,
        byte_latency_ms=provider_latency_ms,
        byte_output_hash=text_hash,
        single_model=single,
        multi_model=multi,
        accuracy_method="cost_estimate",
        judge_model="",
    )


def probe_from_video_route(row: Any) -> ProbeResult:
    """Build a ProbeResult from a persisted ByteVideoRouteDecision (cost-estimate baseline).

    Raw frames are not retained post-answer, so the on-demand probe replays the
    route's recorded economics: the single-model baseline is what the same
    provider would have charged without keyframe gating / transcript routing
    (`direct_cost_estimate_usd`); the multi-model baseline uses the same
    estimate (one vision provider in scope per answered question).
    """
    direct_cost = float(getattr(row, "direct_cost_estimate_usd", 0.0) or 0.0)
    provider = str(getattr(row, "chosen_provider", "") or "")

    def _baseline() -> BaselineResult:
        # Latency/accuracy were never measured for the naive replay — None, not
        # asserted constants. A zero recorded direct cost stays None (unpriced).
        return BaselineResult(
            provider=provider,
            alias=provider,
            cost_usd=direct_cost if direct_cost > 0 else None,
            latency_ms=None,
            output_hash="",
            accuracy_score=None,
        )

    return ProbeResult(
        modality="video",
        qclass=str(getattr(row, "question_class", "") or "") or "video_question",
        provider_chosen=provider,
        byte_cost_usd=float(getattr(row, "byte_cost_usd", 0.0) or 0.0),
        byte_latency_ms=0,
        byte_output_hash="",
        single_model=_baseline(),
        multi_model=_baseline(),
        accuracy_method="cost_estimate",
        judge_model="",
    )


def should_probe() -> bool:
    return random.random() < get_settings().av_probe_rate


# Keyed by running-loop id: an asyncio.Semaphore binds to the loop it is first
# awaited in, so a single global instance breaks across loops (e.g. test runs).
_PROBE_SEMAPHORES: dict[int, asyncio.Semaphore] = {}


def _probe_semaphore() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    key = id(loop)
    sem = _PROBE_SEMAPHORES.get(key)
    if sem is None:
        sem = asyncio.Semaphore(get_settings().av_probe_max_concurrency)
        _PROBE_SEMAPHORES[key] = sem
    return sem


async def _shadow_transcribe(selection: Any, audio_bytes: bytes, filename: str) -> tuple[str, int] | None:
    """Issue one real provider transcription for a baseline. Returns
    (text, latency_ms), or None on any failure — a probe must never break ingest."""
    from byte_audio import native_bridge as voice_native_bridge

    try:
        result = await voice_native_bridge.transcribe(
            base_url=selection.base_url,
            secret_key=selection.secret_key,
            adapter_profile=selection.adapter_profile,
            model_ref=selection.model_ref,
            audio_bytes=audio_bytes,
            filename=filename,
        )
    except Exception:
        return None
    return (result.text or ""), int(result.provider_latency_ms or 0)


async def measure_voice_baselines(
    *,
    org_id: int,
    attachment_id: str,
    byte_text: str,
    byte_cost_usd: float,
    byte_latency_ms: int,
    full_audio_bytes: bytes,
    filename: str,
    byte_selection: Any,
    strong_selection: Any | None,
    full_duration_ms: int,
) -> ByteMediaProbe | None:
    """Run real shadow baselines for one transcription and record the probe.

    The probe row is written in its OWN session so a probe failure can never
    poison the ingest transaction that persists the transcript.

    - single-model: the SAME model Byte used, on the FULL (untrimmed) audio.
      Isolates the silence-trim win and measures whether trimming changed the
      transcript (accuracy = -WER vs the full-audio output, so a corrupted trim
      drops below the floor and forfeits the win).
    - multi-model: the strongest enabled voice model on the full audio. Isolates
      the cheap-vs-strong cascade cost win. Two different models legitimately
      produce different transcripts, so no cross-model accuracy delta is claimed
      (neutral) — the cost win stands on its own.

    Skips the multi baseline when only one voice model exists (the baselines
    would collapse). Never raises — a probe failure must not affect ingest.

    Baseline COSTS are real USD only when the selection carries a real
    per-minute price (`price_per_minute_usd`); the per-million-token ranking
    figure is never multiplied into dollars, so unpriced routes persist None
    costs while the measured latency/WER still record.
    """

    def _minute_rate(selection: Any) -> float | None:
        rate = getattr(selection, "price_per_minute_usd", None)
        return float(rate) if isinstance(rate, int | float) and rate > 0 else None

    full_minutes = full_duration_ms / 60_000.0
    byte_rate = _minute_rate(byte_selection)
    wer_truncated = False
    async with _probe_semaphore():
        single = BaselineResult()
        single_shadow = await _shadow_transcribe(byte_selection, full_audio_bytes, filename)
        if single_shadow is not None:
            single_text, single_latency = single_shadow
            single_wer, wer_truncated = wer_capped(single_text, byte_text)
            single = BaselineResult(
                provider=str(getattr(byte_selection, "provider_alias", "")),
                alias=str(getattr(byte_selection, "model_ref", "")),
                cost_usd=full_minutes * byte_rate if byte_rate is not None else None,
                latency_ms=single_latency,
                output_hash=output_hash(single_text),
                accuracy_score=-single_wer,
            )

        multi = BaselineResult()
        byte_model_ref = str(getattr(byte_selection, "model_ref", ""))
        if strong_selection is not None and str(getattr(strong_selection, "model_ref", "")) != byte_model_ref:
            multi_shadow = await _shadow_transcribe(strong_selection, full_audio_bytes, filename)
            if multi_shadow is not None:
                multi_text, multi_latency = multi_shadow
                strong_rate = _minute_rate(strong_selection)
                multi = BaselineResult(
                    provider=str(getattr(strong_selection, "provider_alias", "")),
                    alias=str(getattr(strong_selection, "model_ref", "")),
                    cost_usd=full_minutes * strong_rate if strong_rate is not None else None,
                    latency_ms=multi_latency,
                    output_hash=output_hash(multi_text),
                    accuracy_score=0.0,
                )

    # Latency is the shadow-success marker now that unpriced routes carry None costs.
    if single.latency_ms is None and multi.latency_ms is None:
        return None
    probe = ProbeResult(
        modality="audio",
        qclass="transcription",
        provider_chosen=f"{getattr(byte_selection, 'provider_alias', '')}/{byte_model_ref}",
        byte_cost_usd=byte_cost_usd,
        byte_latency_ms=byte_latency_ms,
        byte_output_hash=output_hash(byte_text),
        single_model=single,
        multi_model=multi,
        accuracy_method="wer_shadow_truncated" if wer_truncated else "wer_shadow",
        judge_model="",
    )
    async with SessionLocal() as probe_session:
        row = await record_probe(probe_session, org_id=org_id, request_id=None, probe=probe, attachment_id=attachment_id)
        await probe_session.commit()
    return row


def _probe_fields(probe: ProbeResult) -> dict[str, Any]:
    single_cost_delta, single_latency_delta = probe._signed(probe.single_model)
    multi_cost_delta, multi_latency_delta = probe._signed(probe.multi_model)
    return {
        "modality": probe.modality,
        "qclass": probe.qclass,
        "provider_chosen": probe.provider_chosen,
        "byte_cost_usd": probe.byte_cost_usd,
        "byte_latency_ms": probe.byte_latency_ms,
        "byte_output_hash": probe.byte_output_hash,
        "single_model_baseline_provider": probe.single_model.provider,
        "single_model_baseline_alias": probe.single_model.alias,
        "single_model_baseline_cost_usd": probe.single_model.cost_usd,
        "single_model_baseline_latency_ms": probe.single_model.latency_ms,
        "single_model_baseline_output_hash": probe.single_model.output_hash,
        "single_model_signed_cost_delta": single_cost_delta,
        "single_model_signed_latency_delta": single_latency_delta,
        "single_model_accuracy_score": probe.single_model.accuracy_score,
        "multi_model_baseline_provider": probe.multi_model.provider,
        "multi_model_baseline_alias": probe.multi_model.alias,
        "multi_model_baseline_cost_usd": probe.multi_model.cost_usd,
        "multi_model_baseline_latency_ms": probe.multi_model.latency_ms,
        "multi_model_baseline_output_hash": probe.multi_model.output_hash,
        "multi_model_signed_cost_delta": multi_cost_delta,
        "multi_model_signed_latency_delta": multi_latency_delta,
        "multi_model_accuracy_score": probe.multi_model.accuracy_score,
        "accuracy_method": probe.accuracy_method,
        "judge_model": probe.judge_model,
        "dominance_status": probe.dominance_status(),
    }


async def record_probe(session: AsyncSession, *, org_id: int, request_id: int | None, probe: ProbeResult, attachment_id: str = "") -> ByteMediaProbe:
    row = ByteMediaProbe(
        id=probe.id,
        org_id=org_id,
        request_id=request_id,
        attachment_id=attachment_id,
        **_probe_fields(probe),
    )
    session.add(row)
    await session.flush()
    return row


async def upsert_attachment_probe(session: AsyncSession, *, org_id: int, probe: ProbeResult, attachment_id: str) -> ByteMediaProbe:
    """One derived probe row per (attachment, basis): the on-demand endpoint
    replays the same persisted route decision, so repeated POSTs refresh the row
    instead of multiplying identical rows into the summary denominators."""
    existing = (
        await session.execute(
            select(ByteMediaProbe)
            .where(
                ByteMediaProbe.org_id == org_id,
                ByteMediaProbe.attachment_id == attachment_id,
                ByteMediaProbe.accuracy_method == probe.accuracy_method,
                ByteMediaProbe.request_id.is_(None),
            )
            .order_by(desc(ByteMediaProbe.created_at))
            .limit(1)
        )
    ).scalar_one_or_none()
    if existing is None:
        return await record_probe(session, org_id=org_id, request_id=None, probe=probe, attachment_id=attachment_id)
    for key, value in _probe_fields(probe).items():
        setattr(existing, key, value)
    await session.flush()
    return existing


async def workspace_summary(session: AsyncSession, *, org_id: int, limit: int = 100) -> dict[str, Any]:
    total = (await session.execute(select(func.count(ByteMediaProbe.id)).where(ByteMediaProbe.org_id == org_id))).scalar_one() or 0
    if total == 0:
        return {
            "total_probes": 0,
            "measured_probes": 0,
            "single_model_win_rate": None,
            "multi_model_win_rate": None,
            "both_sides_win_rate": None,
            "recent": [],
        }

    # Win-rates count MEASURED probes only: cost_estimate rows replay route
    # economics without measured baselines and must not inflate the headline.
    measured_filter = ByteMediaProbe.accuracy_method != "cost_estimate"
    measured_total = (
        await session.execute(
            select(func.count(ByteMediaProbe.id)).where(ByteMediaProbe.org_id == org_id, measured_filter)
        )
    ).scalar_one() or 0

    wins_both = (
        await session.execute(
            select(func.count(ByteMediaProbe.id)).where(
                ByteMediaProbe.org_id == org_id, ByteMediaProbe.dominance_status == WIN, measured_filter
            )
        )
    ).scalar_one() or 0

    single_wins = (
        await session.execute(
            select(func.count(ByteMediaProbe.id)).where(
                ByteMediaProbe.org_id == org_id,
                ByteMediaProbe.single_model_signed_cost_delta.is_not(None),
                ByteMediaProbe.single_model_signed_cost_delta > 0,
                measured_filter,
            )
        )
    ).scalar_one() or 0

    multi_wins = (
        await session.execute(
            select(func.count(ByteMediaProbe.id)).where(
                ByteMediaProbe.org_id == org_id,
                ByteMediaProbe.multi_model_signed_cost_delta.is_not(None),
                ByteMediaProbe.multi_model_signed_cost_delta > 0,
                measured_filter,
            )
        )
    ).scalar_one() or 0

    rows_q = await session.execute(
        select(ByteMediaProbe).where(ByteMediaProbe.org_id == org_id).order_by(desc(ByteMediaProbe.created_at)).limit(limit)
    )
    rows = list(rows_q.scalars())
    return {
        "total_probes": int(total),
        "measured_probes": int(measured_total),
        "single_model_win_rate": single_wins / measured_total if measured_total else None,
        "multi_model_win_rate": multi_wins / measured_total if measured_total else None,
        "both_sides_win_rate": wins_both / measured_total if measured_total else None,
        "recent": [
            {
                "id": item.id,
                "modality": item.modality,
                "qclass": item.qclass,
                "provider_chosen": item.provider_chosen,
                "dominance_status": item.dominance_status,
                "single_model_signed_cost_delta": item.single_model_signed_cost_delta,
                "single_model_signed_latency_delta": item.single_model_signed_latency_delta,
                "multi_model_signed_cost_delta": item.multi_model_signed_cost_delta,
                "multi_model_signed_latency_delta": item.multi_model_signed_latency_delta,
                "created_at": item.created_at.isoformat() if item.created_at else None,
            }
            for item in rows
        ],
    }


def probe_payload(item: ByteMediaProbe) -> dict[str, Any]:
    """Serialize one ByteMediaProbe row — shared by `get_probe` and the on-demand probe endpoint."""
    return {
        "id": item.id,
        "request_id": item.request_id,
        "modality": item.modality,
        "qclass": item.qclass,
        "provider_chosen": item.provider_chosen,
        "byte_cost_usd": item.byte_cost_usd,
        "byte_latency_ms": item.byte_latency_ms,
        "single_model": {
            "provider": item.single_model_baseline_provider,
            "alias": item.single_model_baseline_alias,
            "cost_usd": item.single_model_baseline_cost_usd,
            "latency_ms": item.single_model_baseline_latency_ms,
            "signed_cost_delta": item.single_model_signed_cost_delta,
            "signed_latency_delta": item.single_model_signed_latency_delta,
            "accuracy_score": item.single_model_accuracy_score,
        },
        "multi_model": {
            "provider": item.multi_model_baseline_provider,
            "alias": item.multi_model_baseline_alias,
            "cost_usd": item.multi_model_baseline_cost_usd,
            "latency_ms": item.multi_model_baseline_latency_ms,
            "signed_cost_delta": item.multi_model_signed_cost_delta,
            "signed_latency_delta": item.multi_model_signed_latency_delta,
            "accuracy_score": item.multi_model_accuracy_score,
        },
        "dominance_status": item.dominance_status,
        "accuracy_method": item.accuracy_method,
        "judge_model": item.judge_model,
        "created_at": item.created_at.isoformat() if item.created_at else None,
    }


async def get_probe(session: AsyncSession, *, org_id: int, request_id: int) -> dict[str, Any] | None:
    result = await session.execute(
        select(ByteMediaProbe)
        .where(ByteMediaProbe.org_id == org_id, ByteMediaProbe.request_id == request_id)
        .order_by(desc(ByteMediaProbe.created_at))
        .limit(1)
    )
    item = result.scalar_one_or_none()
    if item is None:
        return None
    return probe_payload(item)
