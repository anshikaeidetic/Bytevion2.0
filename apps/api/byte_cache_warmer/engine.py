"""Cross-request KV-cache warmer.

A first-request-of-day pays full prefill cost even when the org has a stable
system prompt every other request reuses. This module identifies the org's
top-N stable prefixes from recent traffic and pre-warms each by issuing a
short throwaway completion against the routed alias. The provider's prompt
cache (OpenAI 1h TTL, Anthropic 5min TTL) then has a warm entry waiting when
the first real request lands.

Anthropic's 5-minute TTL makes pre-warming brittle for sonnet/haiku -- best
fit is OpenAI gpt-4o / gpt-5 with hour-long retention. The collector picks
candidates whose adapter profile supports either implicit prefix cache or
explicit prompt_cache_key.
"""

from __future__ import annotations

import asyncio
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class PrefixCandidate:
    org_id: int
    alias_name: str
    prefix_hash: str
    occurrence_count: int
    sample_message_count: int
    last_seen_at: float
    adapter_profile: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "org_id": self.org_id,
            "alias_name": self.alias_name,
            "prefix_hash": self.prefix_hash,
            "occurrence_count": self.occurrence_count,
            "sample_message_count": self.sample_message_count,
            "last_seen_at": int(self.last_seen_at),
            "adapter_profile": self.adapter_profile,
        }


def _is_cacheable_profile(adapter_profile: str) -> bool:
    """OpenAI-compatible profiles get hour-long retention; Anthropic's 5-min
    TTL makes off-peak warmup pointless. Gemini implicit prefix cache works
    well at scale but isn't worth warming for a single org."""
    return adapter_profile in {"byte_compatible", "byte_reasoning"}


def collect_warmup_candidates(
    *,
    recent_requests: list[dict[str, Any]],
    top_n: int = 8,
    min_occurrences: int = 3,
) -> list[PrefixCandidate]:
    """Aggregate recent ByteRequest rows into (alias, prefix_hash) buckets and
    return the top-N most frequently seen prefixes. Caller is responsible for
    fetching `recent_requests` (typically the last 24-72 hours)."""
    buckets: dict[tuple[int, str, str, str], list[dict[str, Any]]] = {}
    for row in recent_requests:
        prefix_hash = str(row.get("prefix_hash") or "")
        adapter_profile = str(row.get("adapter_profile") or "")
        alias_name = str(row.get("alias_name") or "")
        org_id = int(row.get("org_id") or 0)
        if not prefix_hash or not alias_name or org_id <= 0:
            continue
        if not _is_cacheable_profile(adapter_profile):
            continue
        buckets.setdefault((org_id, alias_name, prefix_hash, adapter_profile), []).append(row)

    counter: Counter[tuple[int, str, str, str]] = Counter({k: len(v) for k, v in buckets.items()})
    candidates: list[PrefixCandidate] = []
    for (org_id, alias_name, prefix_hash, adapter_profile), occurrences in counter.most_common(top_n * 4):
        if occurrences < min_occurrences:
            continue
        rows = buckets[(org_id, alias_name, prefix_hash, adapter_profile)]
        last = max((float(r.get("created_at_epoch") or 0.0) for r in rows), default=0.0)
        sample_messages = int(rows[0].get("message_count") or 0)
        candidates.append(
            PrefixCandidate(
                org_id=org_id,
                alias_name=alias_name,
                prefix_hash=prefix_hash,
                occurrence_count=occurrences,
                sample_message_count=sample_messages,
                last_seen_at=last,
                adapter_profile=adapter_profile,
            )
        )
        if len(candidates) >= top_n:
            break
    return candidates


async def schedule_warmup(
    candidates: list[PrefixCandidate],
    *,
    warmup_caller: Any,
    concurrency: int = 2,
) -> dict[str, Any]:
    """Fan out warmup probes with bounded concurrency. `warmup_caller` is an
    async callable accepting (org_id, alias_name, prefix_hash, occurrence_count) -> dict.
    Returns aggregate metrics for telemetry."""
    if not candidates:
        return {"status": "no_candidates", "issued": 0, "succeeded": 0, "failed": 0}
    sem = asyncio.Semaphore(max(1, concurrency))
    started = time.perf_counter()
    succeeded = 0
    failed = 0

    async def _one(candidate: PrefixCandidate) -> None:
        nonlocal succeeded, failed
        async with sem:
            try:
                await warmup_caller(candidate.org_id, candidate.alias_name, candidate.prefix_hash, candidate.occurrence_count)
                succeeded += 1
            except Exception:
                failed += 1

    await asyncio.gather(*(_one(c) for c in candidates))
    return {
        "status": "completed",
        "issued": len(candidates),
        "succeeded": succeeded,
        "failed": failed,
        "elapsed_ms": int((time.perf_counter() - started) * 1000),
    }


__all__ = ["PrefixCandidate", "collect_warmup_candidates", "schedule_warmup"]
