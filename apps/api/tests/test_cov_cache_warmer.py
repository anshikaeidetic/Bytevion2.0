from __future__ import annotations

import asyncio

from byte_cache_warmer.engine import (
    PrefixCandidate,
    collect_warmup_candidates,
    schedule_warmup,
)
from byte_cache_warmer.engine import _is_cacheable_profile as is_cacheable_profile


def _row(
    *,
    org_id: int = 1,
    alias_name: str = "alias-a",
    prefix_hash: str = "hash-a",
    adapter_profile: str = "byte_compatible",
    created_at_epoch: float = 1000.0,
    message_count: int = 5,
) -> dict[str, object]:
    return {
        "org_id": org_id,
        "alias_name": alias_name,
        "prefix_hash": prefix_hash,
        "adapter_profile": adapter_profile,
        "created_at_epoch": created_at_epoch,
        "message_count": message_count,
    }


# --------------------------------------------------------------------------
# PrefixCandidate
# --------------------------------------------------------------------------


def test_prefix_candidate_as_dict_roundtrip() -> None:
    cand = PrefixCandidate(
        org_id=7,
        alias_name="alias-z",
        prefix_hash="deadbeef",
        occurrence_count=12,
        sample_message_count=4,
        last_seen_at=1234.9,
        adapter_profile="byte_reasoning",
    )
    out = cand.as_dict()
    assert out == {
        "org_id": 7,
        "alias_name": "alias-z",
        "prefix_hash": "deadbeef",
        "occurrence_count": 12,
        "sample_message_count": 4,
        # float is truncated to int
        "last_seen_at": 1234,
        "adapter_profile": "byte_reasoning",
    }


def test_prefix_candidate_as_dict_last_seen_int_cast() -> None:
    cand = PrefixCandidate(
        org_id=1,
        alias_name="a",
        prefix_hash="h",
        occurrence_count=1,
        sample_message_count=0,
        last_seen_at=99.999,
        adapter_profile="byte_compatible",
    )
    assert cand.as_dict()["last_seen_at"] == 99
    assert isinstance(cand.as_dict()["last_seen_at"], int)


# --------------------------------------------------------------------------
# _is_cacheable_profile
# --------------------------------------------------------------------------


def test_is_cacheable_profile_accepts_compatible() -> None:
    assert is_cacheable_profile("byte_compatible") is True


def test_is_cacheable_profile_accepts_reasoning() -> None:
    assert is_cacheable_profile("byte_reasoning") is True


def test_is_cacheable_profile_rejects_anthropic() -> None:
    assert is_cacheable_profile("byte_anthropic") is False


def test_is_cacheable_profile_rejects_empty() -> None:
    assert is_cacheable_profile("") is False


# --------------------------------------------------------------------------
# collect_warmup_candidates
# --------------------------------------------------------------------------


def test_collect_empty_input_returns_empty() -> None:
    assert collect_warmup_candidates(recent_requests=[]) == []


def test_collect_basic_aggregation_counts_occurrences() -> None:
    rows = [_row() for _ in range(5)]
    candidates = collect_warmup_candidates(recent_requests=rows, min_occurrences=3)
    assert len(candidates) == 1
    cand = candidates[0]
    assert isinstance(cand, PrefixCandidate)
    assert cand.org_id == 1
    assert cand.alias_name == "alias-a"
    assert cand.prefix_hash == "hash-a"
    assert cand.occurrence_count == 5
    assert cand.adapter_profile == "byte_compatible"


def test_collect_filters_below_min_occurrences() -> None:
    rows = [_row() for _ in range(2)]
    assert collect_warmup_candidates(recent_requests=rows, min_occurrences=3) == []


def test_collect_min_occurrences_boundary_inclusive() -> None:
    rows = [_row() for _ in range(3)]
    candidates = collect_warmup_candidates(recent_requests=rows, min_occurrences=3)
    assert len(candidates) == 1
    assert candidates[0].occurrence_count == 3


def test_collect_skips_non_cacheable_profile() -> None:
    rows = [_row(adapter_profile="byte_anthropic") for _ in range(5)]
    assert collect_warmup_candidates(recent_requests=rows, min_occurrences=3) == []


def test_collect_skips_missing_prefix_hash() -> None:
    rows = [_row(prefix_hash="") for _ in range(5)]
    assert collect_warmup_candidates(recent_requests=rows, min_occurrences=3) == []


def test_collect_skips_missing_alias_name() -> None:
    rows = [_row(alias_name="") for _ in range(5)]
    assert collect_warmup_candidates(recent_requests=rows, min_occurrences=3) == []


def test_collect_skips_nonpositive_org_id() -> None:
    rows = [_row(org_id=0) for _ in range(5)]
    assert collect_warmup_candidates(recent_requests=rows, min_occurrences=3) == []


def test_collect_handles_missing_keys_with_defaults() -> None:
    # Rows with all keys absent should be skipped (org_id defaults to 0).
    rows = [{} for _ in range(5)]
    assert collect_warmup_candidates(recent_requests=rows, min_occurrences=3) == []


def test_collect_last_seen_is_max_epoch() -> None:
    rows = [
        _row(created_at_epoch=100.0),
        _row(created_at_epoch=300.0),
        _row(created_at_epoch=200.0),
    ]
    candidates = collect_warmup_candidates(recent_requests=rows, min_occurrences=3)
    assert candidates[0].last_seen_at == 300.0


def test_collect_last_seen_defaults_zero_when_missing() -> None:
    rows = [_row(created_at_epoch=0.0) for _ in range(3)]
    # explicitly drop the epoch key so the `or 0.0` fallback runs
    for r in rows:
        del r["created_at_epoch"]
    candidates = collect_warmup_candidates(recent_requests=rows, min_occurrences=3)
    assert candidates[0].last_seen_at == 0.0


def test_collect_sample_message_count_from_first_row() -> None:
    rows = [_row(message_count=11), _row(message_count=22), _row(message_count=33)]
    candidates = collect_warmup_candidates(recent_requests=rows, min_occurrences=3)
    assert candidates[0].sample_message_count == 11


def test_collect_sample_message_count_defaults_zero() -> None:
    rows = [_row() for _ in range(3)]
    for r in rows:
        del r["message_count"]
    candidates = collect_warmup_candidates(recent_requests=rows, min_occurrences=3)
    assert candidates[0].sample_message_count == 0


def test_collect_separates_distinct_buckets() -> None:
    rows = (
        [_row(prefix_hash="h1") for _ in range(4)]
        + [_row(prefix_hash="h2") for _ in range(3)]
    )
    candidates = collect_warmup_candidates(recent_requests=rows, min_occurrences=3)
    hashes = {c.prefix_hash for c in candidates}
    assert hashes == {"h1", "h2"}


def test_collect_respects_top_n_cap() -> None:
    rows: list[dict[str, object]] = []
    # 5 distinct prefixes, each above min_occurrences
    for i in range(5):
        rows.extend(_row(prefix_hash=f"h{i}") for _ in range(4))
    candidates = collect_warmup_candidates(
        recent_requests=rows, top_n=2, min_occurrences=3
    )
    assert len(candidates) == 2


def test_collect_orders_by_occurrence_desc() -> None:
    rows = (
        [_row(prefix_hash="rare") for _ in range(3)]
        + [_row(prefix_hash="common") for _ in range(10)]
    )
    candidates = collect_warmup_candidates(recent_requests=rows, min_occurrences=3)
    assert candidates[0].prefix_hash == "common"
    assert candidates[0].occurrence_count == 10


def test_collect_mixed_cacheable_and_non_cacheable() -> None:
    rows = (
        [_row(prefix_hash="keep", adapter_profile="byte_reasoning") for _ in range(4)]
        + [_row(prefix_hash="drop", adapter_profile="gemini") for _ in range(9)]
    )
    candidates = collect_warmup_candidates(recent_requests=rows, min_occurrences=3)
    assert len(candidates) == 1
    assert candidates[0].prefix_hash == "keep"


# --------------------------------------------------------------------------
# schedule_warmup
# --------------------------------------------------------------------------


def _make_candidate(prefix_hash: str = "h") -> PrefixCandidate:
    return PrefixCandidate(
        org_id=1,
        alias_name="alias-a",
        prefix_hash=prefix_hash,
        occurrence_count=5,
        sample_message_count=3,
        last_seen_at=1000.0,
        adapter_profile="byte_compatible",
    )


def test_schedule_warmup_no_candidates() -> None:
    result = asyncio.run(schedule_warmup([], warmup_caller=None))
    assert result == {
        "status": "no_candidates",
        "issued": 0,
        "succeeded": 0,
        "failed": 0,
    }


def test_schedule_warmup_all_succeed() -> None:
    calls: list[tuple[int, str, str]] = []

    async def caller(org_id: int, alias_name: str, prefix_hash: str, occurrence_count: int = 0) -> dict[str, object]:
        calls.append((org_id, alias_name, prefix_hash))
        return {"ok": True}

    candidates = [_make_candidate(f"h{i}") for i in range(3)]
    result = asyncio.run(schedule_warmup(candidates, warmup_caller=caller, concurrency=2))
    assert result["status"] == "completed"
    assert result["issued"] == 3
    assert result["succeeded"] == 3
    assert result["failed"] == 0
    assert "elapsed_ms" in result
    assert isinstance(result["elapsed_ms"], int)
    assert result["elapsed_ms"] >= 0
    assert len(calls) == 3
    # arguments are forwarded from the candidate
    assert calls[0][0] == 1
    assert calls[0][1] == "alias-a"


def test_schedule_warmup_all_fail() -> None:
    async def caller(org_id: int, alias_name: str, prefix_hash: str, occurrence_count: int = 0) -> dict[str, object]:
        raise RuntimeError("boom")

    candidates = [_make_candidate(f"h{i}") for i in range(4)]
    result = asyncio.run(schedule_warmup(candidates, warmup_caller=caller))
    assert result["status"] == "completed"
    assert result["issued"] == 4
    assert result["succeeded"] == 0
    assert result["failed"] == 4


def test_schedule_warmup_mixed_outcomes() -> None:
    async def caller(org_id: int, alias_name: str, prefix_hash: str, occurrence_count: int = 0) -> dict[str, object]:
        if prefix_hash == "bad":
            raise ValueError("nope")
        return {"ok": True}

    candidates = [
        _make_candidate("good1"),
        _make_candidate("bad"),
        _make_candidate("good2"),
    ]
    result = asyncio.run(schedule_warmup(candidates, warmup_caller=caller))
    assert result["issued"] == 3
    assert result["succeeded"] == 2
    assert result["failed"] == 1


def test_schedule_warmup_concurrency_floor_at_one() -> None:
    # concurrency <= 0 should be clamped to at least 1 (Semaphore(max(1, ...))).
    async def caller(org_id: int, alias_name: str, prefix_hash: str, occurrence_count: int = 0) -> dict[str, object]:
        return {"ok": True}

    candidates = [_make_candidate(f"h{i}") for i in range(2)]
    result = asyncio.run(schedule_warmup(candidates, warmup_caller=caller, concurrency=0))
    assert result["succeeded"] == 2
    assert result["failed"] == 0


def test_schedule_warmup_bounded_concurrency_not_exceeded() -> None:
    state = {"current": 0, "peak": 0}

    async def caller(org_id: int, alias_name: str, prefix_hash: str, occurrence_count: int = 0) -> dict[str, object]:
        state["current"] += 1
        state["peak"] = max(state["peak"], state["current"])
        await asyncio.sleep(0)  # yield to let others interleave
        state["current"] -= 1
        return {"ok": True}

    candidates = [_make_candidate(f"h{i}") for i in range(6)]
    result = asyncio.run(schedule_warmup(candidates, warmup_caller=caller, concurrency=2))
    assert result["succeeded"] == 6
    assert state["peak"] <= 2


def test_schedule_warmup_single_candidate() -> None:
    async def caller(org_id: int, alias_name: str, prefix_hash: str, occurrence_count: int = 0) -> dict[str, object]:
        return {"ok": True}

    result = asyncio.run(
        schedule_warmup([_make_candidate()], warmup_caller=caller, concurrency=1)
    )
    assert result["issued"] == 1
    assert result["succeeded"] == 1
