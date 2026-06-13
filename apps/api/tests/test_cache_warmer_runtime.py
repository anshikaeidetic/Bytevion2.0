"""Unit tests for the Byte Cache Warmer warmup-caller runtime.

The runtime takes only injected callables (``WarmupDeps``); these tests bind
recording fakes so we can assert the never-worse behavior without touching the
DB, the provider client, or the embedder. Every test verifies the caller only
ever WRITES and never raises.

The rebuilt runtime replays a CAPTURED SNAPSHOT of the exact prefix live
traffic sends (messages slice + tools + the request's final prompt_cache_key)
instead of synthesizing a single concatenated system message under its own key
-- the old shape never token-matched live traffic, so every warm write was paid
and never read. It also performs NO semantic pre-record: a prefix is a prompt,
not an answer, and the old pre-record could serve prompt text as a billed
response.
"""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
from dataclasses import dataclass, field
from typing import Any

from byte_cache_warmer.engine import PrefixCandidate, schedule_warmup
from byte_cache_warmer.runtime import (
    WARMUP_MAX_TOKENS,
    WarmupDeps,
    build_warmup_caller,
    warmup_cache_key,
)

# --------------------------------------------------------------------------
# Recording fakes
# --------------------------------------------------------------------------


def _snapshot(
    *,
    prefix_hash: str = "abc123def456",
    prompt_cache_key: str = "byte_oai_7_route_aaaa",
    tools: list[dict[str, Any]] | None = None,
    prefix_tokens: int = 320,
) -> dict[str, Any]:
    """A captured warm-prefix snapshot in the shape the execute path stages."""
    return {
        "prefix_hash": prefix_hash,
        "prompt_cache_key": prompt_cache_key,
        "messages": [
            {"role": "system", "content": "SYSTEM PREFIX: you are a careful assistant."},
            {"role": "system", "content": "Policy: preserve source identifiers."},
        ],
        "tools": list(tools or []),
        "prefix_tokens": prefix_tokens,
    }


@dataclass
class FakeDeps:
    """A recording stand-in that produces a real ``WarmupDeps`` via ``build``.

    Each knob flips one dependency to raise / return a degraded value so the
    never-worse paths can be exercised in isolation.
    """

    amortized_value: bool = True
    amortized_raises: bool = False
    snapshot_value: dict[str, Any] | None = field(default_factory=_snapshot)
    snapshot_raises: bool = False
    resolve_value: Any = ("alias-obj", "endpoint-obj")
    resolve_raises: bool = False
    warm_raises: bool = False
    embed_value: Any = field(default_factory=lambda: [0.1, 0.2, 0.3])
    embed_raises: bool = False
    kv_event_raises: bool = False
    max_warm_tokens: int = 0

    # Recorded interactions.
    amortized_calls: list[dict[str, Any]] = field(default_factory=list)
    snapshot_calls: list[tuple] = field(default_factory=list)
    resolve_calls: list[tuple] = field(default_factory=list)
    warm_calls: list[dict[str, Any]] = field(default_factory=list)
    embed_calls: list[str] = field(default_factory=list)
    kv_calls: list[dict[str, Any]] = field(default_factory=list)

    def _settings(self) -> Any:
        deps_self = self

        class _S:
            max_warm_tokens = deps_self.max_warm_tokens

        return _S()

    def build(self) -> WarmupDeps:
        def amortized(candidate: dict[str, Any]) -> bool:
            self.amortized_calls.append(candidate)
            if self.amortized_raises:
                raise RuntimeError("amortization boom")
            return self.amortized_value

        def recent_prefix_snapshot(org_id: int, alias_name: str, prefix_hash: str) -> dict[str, Any] | None:
            self.snapshot_calls.append((org_id, alias_name, prefix_hash))
            if self.snapshot_raises:
                raise RuntimeError("snapshot boom")
            return self.snapshot_value

        def resolve_alias(org_id: int, alias_name: str) -> Any:
            self.resolve_calls.append((org_id, alias_name))
            if self.resolve_raises:
                raise RuntimeError("resolve boom")
            return self.resolve_value

        async def warm_completion(
            org_id: int, alias: Any, endpoint: Any, snapshot: dict[str, Any], prompt_cache_key: str
        ) -> dict[str, Any]:
            # Model the provider payload the integrator's binding builds from the snapshot,
            # so the test can assert the byte-identical replay contract.
            payload: dict[str, Any] = {
                "max_tokens": WARMUP_MAX_TOKENS,
                "messages": list(snapshot.get("messages") or []),
                "stream": False,
            }
            if snapshot.get("tools"):
                payload["tools"] = snapshot["tools"]
            if prompt_cache_key:
                payload["prompt_cache_key"] = prompt_cache_key
            self.warm_calls.append(
                {
                    "org_id": org_id,
                    "alias": alias,
                    "endpoint": endpoint,
                    "snapshot": snapshot,
                    "prompt_cache_key": prompt_cache_key,
                    "payload": payload,
                }
            )
            if self.warm_raises:
                raise RuntimeError("warm boom")
            return {"usage": {"cache_creation_input_tokens": 128}}

        def embed_text(text: str) -> Any:
            self.embed_calls.append(text)
            if self.embed_raises:
                raise RuntimeError("embed boom")
            return self.embed_value

        def record_kv_event(
            org_id: int, alias_name: str, prefix_hash: str, write_tokens: int, ttl_class: str, state: str
        ) -> None:
            self.kv_calls.append(
                {
                    "org_id": org_id,
                    "alias_name": alias_name,
                    "prefix_hash": prefix_hash,
                    "write_tokens": write_tokens,
                    "ttl_class": ttl_class,
                    "state": state,
                }
            )
            if self.kv_event_raises:
                raise RuntimeError("kv boom")

        return WarmupDeps(
            resolve_alias=resolve_alias,
            warm_completion=warm_completion,
            recent_prefix_snapshot=recent_prefix_snapshot,
            embed_text=embed_text,
            record_kv_event=record_kv_event,
            amortized=amortized,
            settings=self._settings(),
        )


def _run(deps: WarmupDeps, org_id: int = 7, alias: str = "alias-a", prefix_hash: str = "abc123def456") -> dict[str, Any]:
    caller = build_warmup_caller(deps)
    return asyncio.run(caller(org_id, alias, prefix_hash))


# --------------------------------------------------------------------------
# warmup_cache_key (fallback only -- the captured key is authoritative)
# --------------------------------------------------------------------------


def test_warmup_cache_key_format() -> None:
    assert warmup_cache_key("abc123") == "byte_pfx_abc123"


def test_warmup_cache_key_truncates_to_24() -> None:
    long_hash = "f" * 64
    key = warmup_cache_key(long_hash)
    assert key == "byte_pfx_" + "f" * 24
    assert key.startswith("byte_pfx_")


def test_warmup_cache_key_handles_empty() -> None:
    assert warmup_cache_key("") == "byte_pfx_"
    assert warmup_cache_key(None) == "byte_pfx_"  # type: ignore[arg-type]


def test_warmup_max_tokens_is_one_or_less() -> None:
    # The never-worse output cap: the provider warm must never pay for output.
    assert WARMUP_MAX_TOKENS <= 1


# --------------------------------------------------------------------------
# Happy path: provider + embedding writes fire off the snapshot
# --------------------------------------------------------------------------


def test_happy_path_both_writes_fire() -> None:
    fake = FakeDeps()
    result = _run(fake.build())

    assert result["warmed"] is True
    assert result["provider_warmed"] is True
    assert result["embed_warmed"] is True
    assert result["skipped_reason"] == ""
    assert result["prefix_hash"] == "abc123def456"

    # Each write was invoked exactly once.
    assert len(fake.warm_calls) == 1
    assert len(fake.embed_calls) == 1
    assert len(fake.kv_calls) == 1


def test_warm_replays_snapshot_with_captured_key() -> None:
    """The probe carries the snapshot's EXACT message slice and the request's captured
    prompt_cache_key (the old runtime's synthesized byte_pfx_ key never matched the live
    plan writer's key, so the warm write was never read)."""
    snapshot = _snapshot(prompt_cache_key="byte_oai_7_route_aaaa")
    fake = FakeDeps(snapshot_value=snapshot)
    _run(fake.build(), prefix_hash="abc123def456")

    warm = fake.warm_calls[0]
    assert warm["prompt_cache_key"] == "byte_oai_7_route_aaaa"
    assert warm["snapshot"] is snapshot
    # Byte-identical replay: the messages are the snapshot's, not a synthesized system turn.
    assert warm["payload"]["messages"] == snapshot["messages"]
    assert warm["payload"]["max_tokens"] <= 1
    assert warm["payload"]["stream"] is False


def test_warm_falls_back_to_prefix_key_when_snapshot_key_empty() -> None:
    fake = FakeDeps(snapshot_value=_snapshot(prompt_cache_key=""))
    _run(fake.build(), prefix_hash="abc123def456")
    assert fake.warm_calls[0]["prompt_cache_key"] == warmup_cache_key("abc123def456")


def test_warm_forwards_tools_when_present() -> None:
    tools = [{"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}]
    fake = FakeDeps(snapshot_value=_snapshot(tools=tools))
    _run(fake.build())
    assert fake.warm_calls[0]["payload"]["tools"] == tools


def test_happy_path_forwards_resolved_alias_and_endpoint() -> None:
    fake = FakeDeps(resolve_value=("ALIAS", "ENDPOINT"))
    _run(fake.build(), org_id=42, alias="my-alias")

    warm = fake.warm_calls[0]
    assert warm["org_id"] == 42
    assert warm["alias"] == "ALIAS"
    assert warm["endpoint"] == "ENDPOINT"
    assert fake.resolve_calls == [(42, "my-alias")]


def test_happy_path_records_warm_kv_event_with_snapshot_tokens() -> None:
    fake = FakeDeps(snapshot_value=_snapshot(prefix_tokens=320))
    _run(fake.build(), org_id=9, alias="a", prefix_hash="hash-xyz")

    kv = fake.kv_calls[0]
    assert kv["org_id"] == 9
    assert kv["alias_name"] == "a"
    assert kv["prefix_hash"] == "hash-xyz"
    assert kv["state"] == "warm"
    assert kv["ttl_class"] == "1h"
    # The captured token count is authoritative for the warm event.
    assert kv["write_tokens"] == 320


def test_kv_event_estimates_tokens_when_snapshot_count_missing() -> None:
    fake = FakeDeps(snapshot_value=_snapshot(prefix_tokens=0))
    _run(fake.build())
    assert fake.kv_calls[0]["write_tokens"] >= 1


def test_kv_event_respects_max_warm_tokens_cap() -> None:
    fake = FakeDeps(snapshot_value=_snapshot(prefix_tokens=4000), max_warm_tokens=10)
    _run(fake.build())
    assert fake.kv_calls[0]["write_tokens"] == 10


def test_caller_signature_matches_schedule_warmup_contract() -> None:
    # build_warmup_caller returns an async callable of (org_id, alias_name, prefix_hash).
    caller = build_warmup_caller(FakeDeps().build())
    assert inspect.iscoroutinefunction(caller)


# --------------------------------------------------------------------------
# No semantic pre-record: the answer cache is never touched by the warmer
# --------------------------------------------------------------------------


def test_runtime_has_no_semantic_pre_record() -> None:
    """The old Write 2 seeded the per-(org, alias) semantic ANSWER cache with the prefix text
    (prompt == content, zero completion tokens) -- a non-answer a later similar request could be
    SERVED. The rebuilt runtime has no such dependency and reports no such write."""
    field_names = {f.name for f in dataclasses.fields(WarmupDeps)}
    assert "record_semantic" not in field_names
    result = _run(FakeDeps().build())
    assert "semantic_warmed" not in result


def test_result_shape_is_writes_only() -> None:
    fake = FakeDeps()
    result = _run(fake.build())
    assert set(result.keys()) == {
        "prefix_hash",
        "warmed",
        "provider_warmed",
        "embed_warmed",
        "skipped_reason",
    }


# --------------------------------------------------------------------------
# Amortization gate: False -> pure no-op
# --------------------------------------------------------------------------


def test_amortization_false_skips_everything() -> None:
    fake = FakeDeps(amortized_value=False)
    result = _run(fake.build())

    assert result["warmed"] is False
    assert result["skipped_reason"] == "amortization"
    assert result["provider_warmed"] is False
    assert result["embed_warmed"] is False

    # Gate consulted; nothing else touched.
    assert len(fake.amortized_calls) == 1
    assert fake.snapshot_calls == []
    assert fake.resolve_calls == []
    assert fake.warm_calls == []
    assert fake.embed_calls == []
    assert fake.kv_calls == []


def test_amortization_gate_receives_warmup_identity() -> None:
    fake = FakeDeps(amortized_value=False)
    _run(fake.build(), org_id=3, alias="route-x", prefix_hash="h9")
    assert fake.amortized_calls[0] == {"org_id": 3, "alias_name": "route-x", "prefix_hash": "h9", "occurrence_count": 0}


def test_amortization_gate_raising_is_treated_as_skip() -> None:
    fake = FakeDeps(amortized_raises=True)
    result = _run(fake.build())
    # A raising gate degrades to "do not warm" and never propagates.
    assert result["warmed"] is False
    assert result["skipped_reason"] == "amortization"
    assert fake.warm_calls == []
    assert fake.embed_calls == []


# --------------------------------------------------------------------------
# Never-worse: each dependency raising is swallowed; partial success reported
# --------------------------------------------------------------------------


def test_warm_completion_raising_is_swallowed() -> None:
    fake = FakeDeps(warm_raises=True)
    result = _run(fake.build())
    # Provider warm failed, but the embedding write still ran.
    assert result["provider_warmed"] is False
    assert result["embed_warmed"] is True
    assert result["warmed"] is True
    # The warm KV event is only recorded after a successful warm.
    assert fake.kv_calls == []


def test_embed_text_raising_is_swallowed() -> None:
    fake = FakeDeps(embed_raises=True)
    result = _run(fake.build())
    assert result["embed_warmed"] is False
    assert result["provider_warmed"] is True
    assert result["warmed"] is True


def test_kv_event_raising_does_not_undo_provider_warm() -> None:
    fake = FakeDeps(kv_event_raises=True)
    result = _run(fake.build())
    # The warm itself succeeded; a telemetry failure is swallowed.
    assert result["provider_warmed"] is True
    assert result["warmed"] is True


def test_all_dependencies_raising_still_returns() -> None:
    fake = FakeDeps(
        snapshot_raises=True,
        resolve_raises=True,
        warm_raises=True,
        embed_raises=True,
        kv_event_raises=True,
    )
    # Must not raise; snapshot failure means there is nothing to warm with.
    result = _run(fake.build())
    assert result["warmed"] is False
    assert result["provider_warmed"] is False
    assert result["embed_warmed"] is False
    assert result["skipped_reason"] == ""


# --------------------------------------------------------------------------
# Never-worse: missing alias / missing snapshot / model-less embedder
# --------------------------------------------------------------------------


def test_missing_alias_skips_provider_but_runs_embed() -> None:
    fake = FakeDeps(resolve_value=None)
    result = _run(fake.build())

    assert result["provider_warmed"] is False
    assert result["embed_warmed"] is True
    assert result["warmed"] is True
    # No provider call, and therefore no warm KV event.
    assert fake.warm_calls == []
    assert fake.kv_calls == []


def test_resolve_raising_skips_provider_but_runs_embed() -> None:
    fake = FakeDeps(resolve_raises=True)
    result = _run(fake.build())
    assert result["provider_warmed"] is False
    assert result["embed_warmed"] is True
    assert fake.warm_calls == []


def test_missing_snapshot_noops_all_writes() -> None:
    fake = FakeDeps(snapshot_value=None)
    result = _run(fake.build())
    # Nothing byte-identical to warm with -> every snapshot-dependent write is skipped.
    assert result["warmed"] is False
    assert result["provider_warmed"] is False
    assert result["embed_warmed"] is False
    assert fake.resolve_calls == []
    assert fake.warm_calls == []
    assert fake.embed_calls == []


def test_snapshot_without_messages_is_treated_as_missing() -> None:
    fake = FakeDeps(snapshot_value={"prefix_hash": "h", "messages": [], "tools": []})
    result = _run(fake.build())
    assert result["warmed"] is False
    assert fake.warm_calls == []
    assert fake.embed_calls == []


def test_modelless_embedder_noops_embed_step() -> None:
    fake = FakeDeps(embed_value=None)
    result = _run(fake.build())
    # embed_text returning None (no local embedder) is a clean no-op.
    assert result["embed_warmed"] is False
    # Provider warm still succeeded.
    assert result["provider_warmed"] is True
    assert result["warmed"] is True
    # The embedder was still consulted (it just declined).
    assert len(fake.embed_calls) == 1


def test_empty_embedding_vector_does_not_count_as_warmed() -> None:
    fake = FakeDeps(embed_value=[])
    result = _run(fake.build())
    assert result["embed_warmed"] is False


def test_embed_receives_snapshot_text() -> None:
    fake = FakeDeps()
    _run(fake.build())
    assert "SYSTEM PREFIX" in fake.embed_calls[0]
    assert "Policy: preserve source identifiers." in fake.embed_calls[0]


# --------------------------------------------------------------------------
# schedule_warmup drives build_warmup_caller over candidates
# --------------------------------------------------------------------------


def _candidate(prefix_hash: str, org_id: int = 1, alias: str = "alias-a") -> PrefixCandidate:
    return PrefixCandidate(
        org_id=org_id,
        alias_name=alias,
        prefix_hash=prefix_hash,
        occurrence_count=5,
        sample_message_count=3,
        last_seen_at=1000.0,
        adapter_profile="byte_compatible",
    )


def test_schedule_warmup_drives_caller_over_candidates() -> None:
    fake = FakeDeps(snapshot_value=_snapshot(prompt_cache_key=""))
    caller = build_warmup_caller(fake.build())
    candidates = [_candidate(f"hash{i:024d}") for i in range(4)]

    summary = asyncio.run(schedule_warmup(candidates, warmup_caller=caller, concurrency=2))

    assert summary["status"] == "completed"
    assert summary["issued"] == 4
    assert summary["succeeded"] == 4
    assert summary["failed"] == 0
    # Every candidate produced one provider warm + one embedding write.
    assert len(fake.warm_calls) == 4
    assert len(fake.embed_calls) == 4
    # With no captured key, the per-candidate fallback key was forwarded.
    keys = {c["prompt_cache_key"] for c in fake.warm_calls}
    assert keys == {warmup_cache_key(f"hash{i:024d}") for i in range(4)}


def test_schedule_warmup_with_amortization_off_issues_no_writes() -> None:
    fake = FakeDeps(amortized_value=False)
    caller = build_warmup_caller(fake.build())
    candidates = [_candidate(f"h{i}") for i in range(3)]

    summary = asyncio.run(schedule_warmup(candidates, warmup_caller=caller, concurrency=2))

    # The caller returns cleanly (it does not raise) so schedule counts success,
    # but it performed no writes.
    assert summary["succeeded"] == 3
    assert summary["failed"] == 0
    assert fake.warm_calls == []
    assert fake.embed_calls == []


def test_schedule_warmup_respects_bounded_concurrency_via_caller() -> None:
    state = {"current": 0, "peak": 0}
    base = FakeDeps().build()

    async def warm_completion(org_id, alias, endpoint, snapshot, prompt_cache_key):  # type: ignore[no-untyped-def]
        state["current"] += 1
        state["peak"] = max(state["peak"], state["current"])
        await asyncio.sleep(0)
        state["current"] -= 1
        return {}

    deps = WarmupDeps(
        resolve_alias=base.resolve_alias,
        warm_completion=warm_completion,
        recent_prefix_snapshot=base.recent_prefix_snapshot,
        embed_text=base.embed_text,
        record_kv_event=base.record_kv_event,
        amortized=base.amortized,
        settings=base.settings,
    )
    caller = build_warmup_caller(deps)
    candidates = [_candidate(f"h{i:024d}") for i in range(8)]

    summary = asyncio.run(schedule_warmup(candidates, warmup_caller=caller, concurrency=2))
    assert summary["succeeded"] == 8
    assert state["peak"] <= 2


def test_schedule_warmup_no_candidates_short_circuits() -> None:
    fake = FakeDeps()
    caller = build_warmup_caller(fake.build())
    summary = asyncio.run(schedule_warmup([], warmup_caller=caller))
    assert summary["status"] == "no_candidates"
    assert fake.warm_calls == []
