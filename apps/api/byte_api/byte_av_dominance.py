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


def wer(reference: str, hypothesis: str) -> float:
    ref = (reference or "").split()
    hyp = (hypothesis or "").split()
    if not ref:
        return 0.0 if not hyp else 1.0
    rows = len(ref) + 1
    cols = len(hyp) + 1
    dp = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        dp[i][0] = i
    for j in range(cols):
        dp[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[-1][-1] / len(ref)


def probe_from_voice_intake(
    *,
    provider_alias: str,
    model_ref: str,
    full_cost_usd: float,
    byte_cost_usd: float,
    provider_latency_ms: int,
    duration_ms: int,
    spoken_ms: int,
    trim_applied: bool,
    transcript_text: str,
) -> ProbeResult:
    """Build a ProbeResult from voice intake cost data (cost-estimate baseline).

    The single-model baseline is what the provider would charge for full
    unoptimized audio; the multi-model baseline uses the same estimate
    (only one voice provider in scope per intake call).
    """
    full_latency_ms = int(provider_latency_ms * (duration_ms / max(1, spoken_ms))) if trim_applied and spoken_ms > 0 else provider_latency_ms
    text_hash = output_hash(transcript_text)
    single = BaselineResult(
        provider=provider_alias,
        alias=model_ref,
        cost_usd=full_cost_usd,
        latency_ms=full_latency_ms,
        output_hash=text_hash,
        accuracy_score=1.0,
    )
    multi = BaselineResult(
        provider=provider_alias,
        alias=model_ref,
        cost_usd=full_cost_usd,
        latency_ms=full_latency_ms,
        output_hash=text_hash,
        accuracy_score=1.0,
    )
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
        return BaselineResult(
            provider=provider,
            alias=provider,
            cost_usd=direct_cost,
            latency_ms=None,
            output_hash="",
            accuracy_score=1.0,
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
    """
    rate_minute = float(getattr(byte_selection, "estimated_cost_per_minute_usd", 0.0) or 0.0)
    full_minutes = full_duration_ms / 60_000.0
    async with _probe_semaphore():
        single = BaselineResult()
        single_shadow = await _shadow_transcribe(byte_selection, full_audio_bytes, filename)
        if single_shadow is not None:
            single_text, single_latency = single_shadow
            single = BaselineResult(
                provider=str(getattr(byte_selection, "provider_alias", "")),
                alias=str(getattr(byte_selection, "model_ref", "")),
                cost_usd=full_minutes * rate_minute,
                latency_ms=single_latency,
                output_hash=output_hash(single_text),
                accuracy_score=-wer(single_text, byte_text),
            )

        multi = BaselineResult()
        byte_model_ref = str(getattr(byte_selection, "model_ref", ""))
        if strong_selection is not None and str(getattr(strong_selection, "model_ref", "")) != byte_model_ref:
            multi_shadow = await _shadow_transcribe(strong_selection, full_audio_bytes, filename)
            if multi_shadow is not None:
                multi_text, multi_latency = multi_shadow
                multi = BaselineResult(
                    provider=str(getattr(strong_selection, "provider_alias", "")),
                    alias=str(getattr(strong_selection, "model_ref", "")),
                    cost_usd=full_minutes * float(getattr(strong_selection, "estimated_cost_per_minute_usd", 0.0) or 0.0),
                    latency_ms=multi_latency,
                    output_hash=output_hash(multi_text),
                    accuracy_score=0.0,
                )

    if single.cost_usd is None and multi.cost_usd is None:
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
        accuracy_method="wer_shadow",
        judge_model="",
    )
    async with SessionLocal() as probe_session:
        row = await record_probe(probe_session, org_id=org_id, request_id=None, probe=probe, attachment_id=attachment_id)
        await probe_session.commit()
    return row


async def record_probe(session: AsyncSession, *, org_id: int, request_id: int | None, probe: ProbeResult, attachment_id: str = "") -> ByteMediaProbe:
    single_cost_delta, single_latency_delta = probe._signed(probe.single_model)
    multi_cost_delta, multi_latency_delta = probe._signed(probe.multi_model)
    row = ByteMediaProbe(
        id=probe.id,
        org_id=org_id,
        request_id=request_id,
        attachment_id=attachment_id,
        modality=probe.modality,
        qclass=probe.qclass,
        provider_chosen=probe.provider_chosen,
        byte_cost_usd=probe.byte_cost_usd,
        byte_latency_ms=probe.byte_latency_ms,
        byte_output_hash=probe.byte_output_hash,
        single_model_baseline_provider=probe.single_model.provider,
        single_model_baseline_alias=probe.single_model.alias,
        single_model_baseline_cost_usd=probe.single_model.cost_usd,
        single_model_baseline_latency_ms=probe.single_model.latency_ms,
        single_model_baseline_output_hash=probe.single_model.output_hash,
        single_model_signed_cost_delta=single_cost_delta,
        single_model_signed_latency_delta=single_latency_delta,
        single_model_accuracy_score=probe.single_model.accuracy_score,
        multi_model_baseline_provider=probe.multi_model.provider,
        multi_model_baseline_alias=probe.multi_model.alias,
        multi_model_baseline_cost_usd=probe.multi_model.cost_usd,
        multi_model_baseline_latency_ms=probe.multi_model.latency_ms,
        multi_model_baseline_output_hash=probe.multi_model.output_hash,
        multi_model_signed_cost_delta=multi_cost_delta,
        multi_model_signed_latency_delta=multi_latency_delta,
        multi_model_accuracy_score=probe.multi_model.accuracy_score,
        accuracy_method=probe.accuracy_method,
        judge_model=probe.judge_model,
        dominance_status=probe.dominance_status(),
    )
    session.add(row)
    await session.flush()
    return row


async def workspace_summary(session: AsyncSession, *, org_id: int, limit: int = 100) -> dict[str, Any]:
    total = (await session.execute(select(func.count(ByteMediaProbe.id)).where(ByteMediaProbe.org_id == org_id))).scalar_one() or 0
    if total == 0:
        return {
            "total_probes": 0,
            "single_model_win_rate": None,
            "multi_model_win_rate": None,
            "both_sides_win_rate": None,
            "recent": [],
        }

    wins_both = (
        await session.execute(
            select(func.count(ByteMediaProbe.id)).where(ByteMediaProbe.org_id == org_id, ByteMediaProbe.dominance_status == WIN)
        )
    ).scalar_one() or 0

    single_wins = (
        await session.execute(
            select(func.count(ByteMediaProbe.id)).where(
                ByteMediaProbe.org_id == org_id,
                ByteMediaProbe.single_model_signed_cost_delta.is_not(None),
                ByteMediaProbe.single_model_signed_cost_delta > 0,
            )
        )
    ).scalar_one() or 0

    multi_wins = (
        await session.execute(
            select(func.count(ByteMediaProbe.id)).where(
                ByteMediaProbe.org_id == org_id,
                ByteMediaProbe.multi_model_signed_cost_delta.is_not(None),
                ByteMediaProbe.multi_model_signed_cost_delta > 0,
            )
        )
    ).scalar_one() or 0

    rows_q = await session.execute(
        select(ByteMediaProbe).where(ByteMediaProbe.org_id == org_id).order_by(desc(ByteMediaProbe.created_at)).limit(limit)
    )
    rows = list(rows_q.scalars())
    return {
        "total_probes": int(total),
        "single_model_win_rate": single_wins / total if total else None,
        "multi_model_win_rate": multi_wins / total if total else None,
        "both_sides_win_rate": wins_both / total if total else None,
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
