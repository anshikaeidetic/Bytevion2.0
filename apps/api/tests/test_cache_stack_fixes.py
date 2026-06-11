"""Cache-stack deep-fix regression tests (lane B-4).

Pins the behaviors the old code got wrong:

* **Warmer rebuild (Fix 1)** -- the off-peak cache warmer used to be write-only end-to-end:
  it reconstructed a wrong-shaped prefix from chat-history rows (gateway traffic had none),
  sent ONE concatenated system message under its own ``byte_pfx_`` key (the live plan writer's
  key always differed), and its warm KV events were never read by the live ledger. The rebuilt
  flow captures the EXACT outgoing prefix on the execute path (snapshot + re-hash), persists it
  encrypted, replays it byte-identically at warm time, and folds the warm write into the same
  cross-call ledger the live planner reads (``warm_observed``).
* **D6** -- the window-budget re-add loop could keep a tool turn whose declaring assistant turn
  fell out of budget (silent content loss after the pairing backstop dropped the orphan).
* **D7** -- the tool-result binding block inserted a duplicate answer for an already-answered
  tool_call_id, and counted demoted (hint-only) turns as "bound".
"""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any
from uuid import uuid4

import byte_api.services as svc
import byte_api.warmup_job as wj
import pytest
from byte_api.app import create_app
from byte_api.crypto import decrypt_text, encrypt_text
from byte_api.db import SessionLocal, engine, init_db
from byte_api.models import ByteKVCacheEvent, ByteRequest, ByteWarmPrefix, Organization
from byte_api.schemas import ChatRequest
from byte_api.single_model_governor import model_capability_profile
from byte_kv_cache.provider_plan import empty_ledger_snapshot, update_ledger_snapshot
from byte_prefix_engine.engine import canonicalize_prefix
from fastapi.testclient import TestClient
from sqlalchemy import select

# ---------------------------------------------------------------------------
# Schema bootstrap (mirrors test_cov_services)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module", autouse=True)
def _ensure_schema() -> None:
    asyncio.run(init_db())


@pytest.fixture(autouse=True)
def _fresh_engine_pool() -> None:
    asyncio.run(engine.dispose())


@pytest.fixture(autouse=True)
def _clear_warm_throttle() -> None:
    svc._WARM_PREFIX_UPSERT_AT.clear()
    yield
    svc._WARM_PREFIX_UPSERT_AT.clear()


# ===========================================================================
# Fix 1 / capture: _capture_warm_prefix_snapshot
# ===========================================================================


def _immutable_metrics(stable_count: int = 2, stable_tokens: int = 300) -> dict[str, Any]:
    return {
        "status": "immutable",
        "stable_message_count": stable_count,
        "stable_tokens": stable_tokens,
        "prefix_hash": "metrics-hash-not-authoritative",
    }


def _payload_with_messages() -> dict[str, Any]:
    return {
        "model_ref": "byte-model",
        "adapter_profile": "byte_compatible",
        "prompt_cache_key": "byte_oai_7_route_aaaa",
        "messages": [
            {"role": "system", "content": "Stable policy: preserve identifiers."},
            {"role": "system", "content": "Stable context: project conventions."},
            {"role": "user", "content": "volatile question"},
        ],
        "tools": [{"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}],
    }


def test_capture_slices_per_metrics_and_rehashes() -> None:
    payload = _payload_with_messages()
    optimizations: dict[str, Any] = {"prefix_immutability_metrics": _immutable_metrics(stable_count=2)}
    svc._capture_warm_prefix_snapshot(payload, optimizations)
    snapshot = optimizations["warm_prefix_snapshot"]
    assert snapshot["messages"] == payload["messages"][:2]
    assert snapshot["tools"] == payload["tools"]
    assert snapshot["prompt_cache_key"] == "byte_oai_7_route_aaaa"
    assert snapshot["prefix_tokens"] == 300
    # Content-addressed: the stored hash is the re-hash of the EXACT outgoing slice, not the
    # (possibly stale) hash an earlier pipeline stage computed.
    assert snapshot["prefix_hash"] == canonicalize_prefix(payload["messages"][:2])[1]
    assert snapshot["prefix_hash"] != "metrics-hash-not-authoritative"


def test_capture_skips_when_not_immutable_or_metrics_missing() -> None:
    payload = _payload_with_messages()
    for optimizations in (
        {},
        {"prefix_immutability_metrics": {"status": "below_threshold", "stable_message_count": 2}},
        {"prefix_immutability_metrics": {"status": "immutable", "stable_message_count": 0}},
    ):
        opt = dict(optimizations)
        svc._capture_warm_prefix_snapshot(payload, opt)
        assert "warm_prefix_snapshot" not in opt


def test_capture_snapshot_is_decoupled_from_later_payload_mutation() -> None:
    payload = _payload_with_messages()
    optimizations: dict[str, Any] = {"prefix_immutability_metrics": _immutable_metrics(stable_count=1)}
    svc._capture_warm_prefix_snapshot(payload, optimizations)
    before = json.dumps(optimizations["warm_prefix_snapshot"], sort_keys=True)
    payload["messages"][0]["content"] = "MUTATED AFTER CAPTURE"
    payload["tools"][0]["function"]["name"] = "mutated"
    assert json.dumps(optimizations["warm_prefix_snapshot"], sort_keys=True) == before


def test_capture_records_empty_key_when_no_provider_directive() -> None:
    payload = _payload_with_messages()
    payload.pop("prompt_cache_key")
    optimizations: dict[str, Any] = {"prefix_immutability_metrics": _immutable_metrics(stable_count=1)}
    svc._capture_warm_prefix_snapshot(payload, optimizations)
    assert optimizations["warm_prefix_snapshot"]["prompt_cache_key"] == ""


# ===========================================================================
# Fix 1 / persist: _upsert_warm_prefix (sqlite)
# ===========================================================================


def test_upsert_warm_prefix_persists_encrypted_and_throttles() -> None:
    async def _run() -> dict[str, Any]:
        async with SessionLocal() as session:
            org = await svc.ensure_org(session)
            alias_name = f"warm-alias-{uuid4().hex[:8]}"
            payload = _payload_with_messages()
            optimizations: dict[str, Any] = {"prefix_immutability_metrics": _immutable_metrics(stable_count=2)}
            svc._capture_warm_prefix_snapshot(payload, optimizations)
            snapshot = optimizations["warm_prefix_snapshot"]

            await svc._upsert_warm_prefix(session, org_id=org.id, alias_name=alias_name, adapter_profile="byte_compatible", optimizations=optimizations)
            await session.commit()
            # Second upsert inside the throttle window is a no-op (one durable write per window).
            await svc._upsert_warm_prefix(session, org_id=org.id, alias_name=alias_name, adapter_profile="byte_compatible", optimizations=optimizations)
            await session.commit()
            row = (
                await session.execute(
                    select(ByteWarmPrefix).where(ByteWarmPrefix.org_id == org.id).where(ByteWarmPrefix.alias == alias_name)
                )
            ).scalar_one()
            throttled_seen = int(row.seen_count)
            # Outside the window (throttle cleared) the same prefix refreshes the row in place.
            svc._WARM_PREFIX_UPSERT_AT.clear()
            await svc._upsert_warm_prefix(session, org_id=org.id, alias_name=alias_name, adapter_profile="byte_compatible", optimizations=optimizations)
            await session.commit()
            await session.refresh(row)
            decrypted = json.loads(decrypt_text(row.snapshot_cipher))
            return {
                "throttled_seen": throttled_seen,
                "seen": int(row.seen_count),
                "prefix_hash": row.prefix_hash,
                "key": row.prompt_cache_key,
                "decrypted": decrypted,
                "snapshot": snapshot,
                "cipher": row.snapshot_cipher,
                "tokens": int(row.prefix_tokens),
            }

    out = asyncio.run(_run())
    assert out["throttled_seen"] == 1
    assert out["seen"] == 2
    assert out["prefix_hash"] == out["snapshot"]["prefix_hash"]
    assert out["key"] == "byte_oai_7_route_aaaa"
    assert out["tokens"] == 300
    # Snapshot body is encrypted at rest and round-trips exactly.
    assert out["cipher"].startswith("gAAAA")
    assert out["decrypted"]["messages"] == out["snapshot"]["messages"]
    assert out["decrypted"]["tools"] == out["snapshot"]["tools"]


def test_upsert_warm_prefix_skips_short_ttl_profiles_and_missing_snapshot() -> None:
    async def _run() -> int:
        async with SessionLocal() as session:
            org = await svc.ensure_org(session)
            alias_name = f"warm-skip-{uuid4().hex[:8]}"
            payload = _payload_with_messages()
            optimizations: dict[str, Any] = {"prefix_immutability_metrics": _immutable_metrics(stable_count=1)}
            svc._capture_warm_prefix_snapshot(payload, optimizations)
            # Short-TTL adapter family: not worth warming -> no row.
            await svc._upsert_warm_prefix(session, org_id=org.id, alias_name=alias_name, adapter_profile="byte_messages", optimizations=optimizations)
            # No snapshot staged -> no row.
            await svc._upsert_warm_prefix(session, org_id=org.id, alias_name=alias_name, adapter_profile="byte_compatible", optimizations={})
            await session.commit()
            rows = (
                await session.execute(
                    select(ByteWarmPrefix).where(ByteWarmPrefix.org_id == org.id).where(ByteWarmPrefix.alias == alias_name)
                )
            ).scalars().all()
            return len(rows)

    assert asyncio.run(_run()) == 0


# ===========================================================================
# Fix 1 / warm probe: _load_warm_snapshots + the job's warm_completion binding
# ===========================================================================


class _Candidate:
    def __init__(self, alias_name: str, prefix_hash: str) -> None:
        self.alias_name = alias_name
        self.prefix_hash = prefix_hash


def test_load_warm_snapshots_decrypts_and_skips_garbage() -> None:
    async def _run() -> dict[str, Any]:
        async with SessionLocal() as session:
            org = await svc.ensure_org(session)
            alias_name = f"warm-load-{uuid4().hex[:8]}"
            good_hash = f"hash-{uuid4().hex[:12]}"
            bad_hash = f"hash-{uuid4().hex[:12]}"
            body = {"messages": [{"role": "system", "content": "captured prefix"}], "tools": []}
            session.add(ByteWarmPrefix(org_id=org.id, alias=alias_name, prefix_hash=good_hash, adapter_profile="byte_compatible", prompt_cache_key="byte_oai_k", snapshot_cipher=encrypt_text(json.dumps(body)), prefix_tokens=42, seen_count=3))
            session.add(ByteWarmPrefix(org_id=org.id, alias=alias_name, prefix_hash=bad_hash, adapter_profile="byte_compatible", prompt_cache_key="", snapshot_cipher="not-encrypted-garbage", prefix_tokens=1, seen_count=1))
            await session.commit()
            out = await wj._load_warm_snapshots(
                session=session,
                org_id=int(org.id),
                candidates=[_Candidate(alias_name, good_hash), _Candidate(alias_name, bad_hash), _Candidate(alias_name, "absent")],
                ByteWarmPrefix=ByteWarmPrefix,
            )
            return {"out": out, "good": good_hash, "bad": bad_hash}

    result = asyncio.run(_run())
    out = result["out"]
    assert set(out.keys()) == {result["good"]}
    snap = out[result["good"]]
    assert snap["messages"] == [{"role": "system", "content": "captured prefix"}]
    assert snap["prompt_cache_key"] == "byte_oai_k"
    assert snap["prefix_tokens"] == 42


class _FakeCipherObj:
    def __init__(self, **kw: str) -> None:
        for key, value in kw.items():
            setattr(self, key, value)


class _FakeSession:
    def __init__(self) -> None:
        self.added: list[Any] = []

    def add(self, row: Any) -> None:
        self.added.append(row)


def _job_deps(monkeypatch: pytest.MonkeyPatch, *, snapshot: dict[str, Any], ledger: dict[str, Any] | None = None, captured: list[dict[str, Any]] | None = None) -> tuple[Any, _FakeSession, dict[str, dict[str, Any]]]:
    """Bind the real warmup-job deps with a fake provider client + fake session."""
    from byte_api import native_adapters

    captured_payloads = captured if captured is not None else []

    async def fake_complete(payload: dict[str, Any], timeout: float) -> Any:
        captured_payloads.append(payload)

        class _R:
            finish_reason = "stop"
            usage = {"prompt_tokens": 5, "completion_tokens": 1}

        return _R()

    monkeypatch.setattr(native_adapters, "complete", fake_complete)

    class _Settings:
        cache_warmer_max_warm_tokens = 1
        request_timeout_seconds = 5.0

    alias = _FakeCipherObj(model_cipher=encrypt_text("byte-warm-model"))
    endpoint = _FakeCipherObj(endpoint_cipher=encrypt_text("http://127.0.0.1:9/v1"), secret_cipher=encrypt_text("sk-test"), adapter_profile="byte_compatible")
    fake_session = _FakeSession()
    ledger_by_alias = {"alias-a": dict(ledger if ledger is not None else empty_ledger_snapshot())}
    deps = wj._build_deps(
        session=fake_session,
        org_id=7,
        settings=_Settings(),
        snapshot_by_hash={str(snapshot.get("prefix_hash") or "h"): snapshot},
        ledger_by_alias=ledger_by_alias,
        alias_by_name={"alias-a": (alias, endpoint)},
        ByteKVCacheEvent=ByteKVCacheEvent,
        warm_max_tokens=1,
    )
    return deps, fake_session, ledger_by_alias


def test_job_warm_completion_replays_exact_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    """The warm probe body is the captured slice VERBATIM -- multiple messages with their roles,
    the tools array, the stored key, max_tokens=1, stream False. The old binding collapsed the
    prefix to ONE synthesized system turn under a byte_pfx_ key, which never token-matched live
    traffic (paid writes nothing ever read)."""
    captured: list[dict[str, Any]] = []
    snapshot = {
        "prefix_hash": "h",
        "prompt_cache_key": "byte_oai_7_route_live",
        "messages": [
            {"role": "system", "content": "policy block"},
            {"role": "system", "content": "context block"},
        ],
        "tools": [{"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}],
        "prefix_tokens": 99,
    }
    deps, _session, _ledgers = _job_deps(monkeypatch, snapshot=snapshot, captured=captured)
    result = asyncio.run(deps.warm_completion(7, *deps.resolve_alias(7, "alias-a"), snapshot, "byte_oai_7_route_live"))
    assert result["finish_reason"] == "stop"
    body = captured[0]
    assert body["messages"] == snapshot["messages"]  # exact slice, NOT a concatenated system turn
    assert body["tools"] == snapshot["tools"]
    assert body["prompt_cache_key"] == "byte_oai_7_route_live"
    assert body["max_tokens"] == 1
    assert body["stream"] is False
    assert body["model_ref"] == "byte-warm-model"
    assert body["adapter_profile"] == "byte_compatible"


def test_job_warm_completion_omits_empty_key_and_empty_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[dict[str, Any]] = []
    snapshot = {"prefix_hash": "h", "prompt_cache_key": "", "messages": [{"role": "system", "content": "p"}], "tools": [], "prefix_tokens": 5}
    deps, _session, _ledgers = _job_deps(monkeypatch, snapshot=snapshot, captured=captured)
    asyncio.run(deps.warm_completion(7, *deps.resolve_alias(7, "alias-a"), snapshot, ""))
    body = captured[0]
    assert "prompt_cache_key" not in body
    assert "tools" not in body


def test_job_record_kv_event_folds_prior_ledger(monkeypatch: pytest.MonkeyPatch) -> None:
    """The warm event carries the PRIOR cross-call ledger folded with the warm write (is_warm,
    age reset, accumulated write tokens) -- the old binding wrote no ledger at all, so the live
    planner read a cold snapshot even right after a warm pass."""
    prior = update_ledger_snapshot(empty_ledger_snapshot(), read_tokens=10, ttl_class="1h")
    snapshot = {"prefix_hash": "h", "prompt_cache_key": "k", "messages": [{"role": "system", "content": "p"}], "tools": [], "prefix_tokens": 5}
    deps, fake_session, ledgers = _job_deps(monkeypatch, snapshot=snapshot, ledger=prior)

    deps.record_kv_event(7, "alias-a", "hash-1", 50, "1h", "warm")
    assert len(fake_session.added) == 1
    event = fake_session.added[0]
    assert event.policy_slug == "byte_cache_warmer"
    assert event.surface == "byte_warmup"
    assert event.provider_write_tokens == 50
    folded = json.loads(event.provider_ledger_json)
    expected = update_ledger_snapshot(prior, write_tokens=50, ttl_class="1h")
    assert folded == expected
    assert folded["is_warm"] is True
    assert folded["observed_write_tokens"] == 50
    # Back-to-back warms keep folding into ONE continuous ledger (not forking from the prior).
    deps.record_kv_event(7, "alias-a", "hash-2", 30, "1h", "warm")
    folded2 = json.loads(fake_session.added[1].provider_ledger_json)
    assert folded2["observed_write_tokens"] == 80
    assert ledgers["alias-a"] == folded2


def test_load_prior_ledgers_reads_across_both_writers() -> None:
    async def _run() -> dict[str, Any]:
        async with SessionLocal() as session:
            org = await svc.ensure_org(session)
            alias_name = f"ledger-{uuid4().hex[:8]}"
            live_ledger = update_ledger_snapshot(empty_ledger_snapshot(), read_tokens=5, ttl_class="1h")
            warm_ledger = update_ledger_snapshot(live_ledger, write_tokens=40, ttl_class="1h")
            session.add(ByteKVCacheEvent(org_id=org.id, policy_slug="default", alias=alias_name, surface="byte", provider_ledger_json=json.dumps(live_ledger, sort_keys=True)))
            await session.flush()
            session.add(ByteKVCacheEvent(org_id=org.id, policy_slug="byte_cache_warmer", alias=alias_name, surface="byte_warmup", provider_ledger_json=json.dumps(warm_ledger, sort_keys=True)))
            await session.commit()
            out = await wj._load_prior_ledgers(session=session, org_id=int(org.id), candidates=[_Candidate(alias_name, "h")], ByteKVCacheEvent=ByteKVCacheEvent)
            return {"out": out.get(alias_name), "warm": warm_ledger}

    result = asyncio.run(_run())
    assert result["out"] == result["warm"]


# ===========================================================================
# Fix 1 / read path: the LIVE plan reads the warm event (warm_observed)
# ===========================================================================


def test_live_kv_plan_reads_warm_event_as_warm_observed() -> None:
    """The live ledger read now spans policy_slug IN (live policy, "byte_cache_warmer"), so the
    first real request after a warm pass plans against the warm ledger. Old filter
    (policy_slug == live policy only) never saw warm events: the state stayed cold."""

    async def _run() -> str:
        async with SessionLocal() as session:
            org = await svc.ensure_org(session)
            alias_name = f"warmread-{uuid4().hex[:8]}"
            warm_ledger = update_ledger_snapshot(empty_ledger_snapshot(), write_tokens=300, ttl_class="1h")
            session.add(
                ByteKVCacheEvent(
                    org_id=org.id,
                    policy_slug="byte_cache_warmer",
                    alias=alias_name,
                    surface="byte_warmup",
                    provider_cache_state="warmed",
                    provider_write_tokens=300,
                    provider_ttl_class="1h",
                    provider_ledger_json=json.dumps(warm_ledger, sort_keys=True),
                )
            )
            await session.commit()
            plan = await svc.execute_kv_cache_plan(
                session,
                alias=alias_name,
                messages=[{"role": "user", "content": "short cold question"}],
                surface="byte",
                org_id=org.id,
                capability=model_capability_profile("byte_compatible", "gpt-4o"),
                model_ref="gpt-4o",
                prices={"input_price_per_million": 5.0, "cached_input_price_ratio": 0.5},
                provider_cache_signals=True,
            )
            return str(plan["provider_cache_state"])

    assert asyncio.run(_run()) == "warm_observed"


def test_kv_cache_health_counts_warmed_and_excludes_them_from_hit_rate() -> None:
    """Warm-probe rows are counted separately (warmed_events) and EXCLUDED from the rolling
    avg_hit_rate -- their structurally-zero hit rate used to dilute the live average exactly
    when the warmer was active."""

    async def _run() -> dict[str, Any]:
        async with SessionLocal() as session:
            org = Organization(name="Warm Health", slug=f"warm-health-{uuid4().hex[:8]}")
            session.add(org)
            await session.flush()
            session.add(ByteKVCacheEvent(org_id=org.id, policy_slug="default", alias="a", surface="byte", hit_rate=0.8))
            session.add(ByteKVCacheEvent(org_id=org.id, policy_slug="byte_cache_warmer", alias="a", surface="byte_warmup", hit_rate=0.0, provider_cache_state="warmed"))
            session.add(ByteKVCacheEvent(org_id=org.id, policy_slug="byte_cache_warmer", alias="a", surface="byte_warmup", hit_rate=0.0, provider_cache_state="warmed"))
            await session.commit()
            return await svc.kv_cache_health(session, org.id)

    health = asyncio.run(_run())
    assert health["warmed_events"] == 2
    assert health["events"] == 3
    assert health["avg_hit_rate"] == pytest.approx(0.8)  # old code: (0.8 + 0 + 0) / 3


# ===========================================================================
# D6: atomic tool-pair re-add in the window budget
# ===========================================================================


def _patch_token_math(monkeypatch: pytest.MonkeyPatch, budget: int) -> None:
    from byte_api import byte_tokenizer

    monkeypatch.setattr(
        byte_tokenizer,
        "count_tokens",
        lambda msgs, model_ref="", adapter_profile="": sum(len(str(m.get("content") or "")) for m in msgs if isinstance(m, dict)),
    )
    monkeypatch.setattr(byte_tokenizer, "effective_window", lambda model_ref, *, max_tokens_reserved=1024: budget)


def _tool_transcript() -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": "s" * 10},
        {"role": "user", "content": "u" * 20},
        {"role": "assistant", "content": "a" * 60, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "r" * 30},
        {"role": "user", "content": "q" * 30},
    ]


def _assert_no_orphan_tool_turns(messages: list[dict[str, Any]]) -> None:
    declared: set[str] = set()
    for msg in messages:
        if msg.get("role") == "assistant":
            declared.update(str(c.get("id")) for c in (msg.get("tool_calls") or []) if isinstance(c, dict))
        if msg.get("role") == "tool":
            assert str(msg.get("tool_call_id")) in declared, f"orphan tool turn {msg.get('tool_call_id')}"


def test_window_budget_drops_tool_pair_atomically(monkeypatch: pytest.MonkeyPatch) -> None:
    """Budget 100: system(10)+final user(30) keep 40; the tool turn (30) alone used to be
    re-added (70 <= 100) while its declaring assistant (60) broke the budget -- an orphan tool
    turn the adapter backstop then silently dropped. The pair is now one atomic unit: it does
    not fit, so BOTH are dropped and the sent transcript matches the counted one."""
    _patch_token_math(monkeypatch, budget=100)
    messages = _tool_transcript()
    payload = {"model_ref": "byte-model", "adapter_profile": "byte_compatible", "max_tokens": 16}
    optimizations: dict[str, Any] = {}
    out = svc._enforce_window_budget(payload, messages, optimizations)
    assert optimizations["window_budget_metrics"]["status"] == "trimmed"
    # Old code kept the tool turn without its assistant: assert the pair dropped together.
    assert not any(m.get("role") == "tool" for m in out)
    assert not any(m.get("role") == "assistant" for m in out)
    _assert_no_orphan_tool_turns(out)
    assert sum(len(str(m.get("content") or "")) for m in out) <= 100
    assert [m["role"] for m in out] == ["system", "user"]


def test_window_budget_keeps_tool_pair_atomically_when_it_fits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Budget 140: the assistant+tool unit (90) fits on top of the kept 40 -> both survive,
    adjacent and well-paired; the older plain user turn (20) is what falls out."""
    _patch_token_math(monkeypatch, budget=140)
    messages = _tool_transcript()
    payload = {"model_ref": "byte-model", "adapter_profile": "byte_compatible", "max_tokens": 16}
    optimizations: dict[str, Any] = {}
    out = svc._enforce_window_budget(payload, messages, optimizations)
    assert optimizations["window_budget_metrics"]["status"] == "trimmed"
    roles = [m["role"] for m in out]
    assert roles == ["system", "assistant", "tool", "user"]
    _assert_no_orphan_tool_turns(out)
    assert sum(len(str(m.get("content") or "")) for m in out) <= 140


def test_window_budget_within_budget_is_untouched(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_token_math(monkeypatch, budget=1000)
    messages = _tool_transcript()
    payload = {"model_ref": "byte-model", "adapter_profile": "byte_compatible", "max_tokens": 16}
    optimizations: dict[str, Any] = {}
    out = svc._enforce_window_budget(payload, messages, optimizations)
    assert out == messages
    assert optimizations["window_budget_metrics"]["status"] == "within_budget"


# ===========================================================================
# D7: tool-result binding nits
# ===========================================================================


def _tool_request(tool_name: str, call_id: str | None = None) -> ChatRequest:
    item: dict[str, Any] = {"tool_name": tool_name, "args": {"q": tool_name}, "result": f"deterministic result for {tool_name}"}
    if call_id:
        item["tool_call_id"] = call_id
    return ChatRequest(model="byte-default", messages=[{"role": "user", "content": "q"}], metadata={"tool_results": [item]})


def test_binding_skips_already_answered_call_id() -> None:
    """A bound turn whose tool_call_id the transcript ALREADY answers is skipped outright --
    the old code inserted a SECOND tool turn for the same id (a duplicate answer)."""

    async def _run() -> dict[str, Any]:
        async with SessionLocal() as session:
            org = await svc.ensure_org(session)
            tool_name = f"lookup_{uuid4().hex[:8]}"
            # Seed the cache row (first sight stores).
            await svc._apply_tool_result_cache(session, org_id=org.id, request=_tool_request(tool_name), messages=[{"role": "user", "content": "q"}], optimizations={"tool_result_cache": True})
            await session.commit()
            transcript = [
                {"role": "user", "content": "do the thing"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "call_9", "type": "function", "function": {"name": tool_name, "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "call_9", "content": "already answered inline"},
                {"role": "user", "content": "and now?"},
            ]
            optimizations: dict[str, Any] = {"tool_result_cache": True}
            out = await svc._apply_tool_result_cache(session, org_id=org.id, request=_tool_request(tool_name, call_id="call_9"), messages=transcript, optimizations=optimizations)
            return {"out": out, "metrics": optimizations["tool_result_cache_metrics"]}

    result = asyncio.run(_run())
    answers = [m for m in result["out"] if m.get("role") == "tool" and m.get("tool_call_id") == "call_9"]
    assert len(answers) == 1  # old code: 2 (duplicate answer inserted after the assistant turn)
    assert answers[0]["content"] == "already answered inline"
    assert result["metrics"]["bound"] == 0


def test_binding_metrics_counted_after_demotion() -> None:
    """A bound turn whose declaring assistant turn is absent is demoted to a reused-result hint;
    it must count as reused-via-hint, NOT as bound (the old code computed ``bound`` before the
    demotion, overstating the binding layer)."""

    async def _run() -> dict[str, Any]:
        async with SessionLocal() as session:
            org = await svc.ensure_org(session)
            tool_name = f"lookup_{uuid4().hex[:8]}"
            await svc._apply_tool_result_cache(session, org_id=org.id, request=_tool_request(tool_name), messages=[{"role": "user", "content": "q"}], optimizations={"tool_result_cache": True})
            await session.commit()
            transcript = [{"role": "user", "content": "no assistant tool_calls turn here"}]
            optimizations: dict[str, Any] = {"tool_result_cache": True}
            out = await svc._apply_tool_result_cache(session, org_id=org.id, request=_tool_request(tool_name, call_id="call_77"), messages=transcript, optimizations=optimizations)
            return {"out": out, "metrics": optimizations["tool_result_cache_metrics"]}

    result = asyncio.run(_run())
    metrics = result["metrics"]
    assert metrics["bound"] == 0  # old code: 1 (the demoted turn still counted as bound)
    assert metrics["reused"] == 1
    assert metrics["status"] == "hit"
    # Delivered as a hint, not as an unpairable tool turn.
    assert not any(m.get("role") == "tool" for m in result["out"])
    assert result["out"][0]["role"] == "system"
    assert "call_77" in str(result["out"][0]["content"])


def test_binding_placement_still_pairs_declared_unanswered_calls() -> None:
    """Regression guard: the normal case (declared, unanswered) still binds the cached result
    immediately after the declaring assistant turn and counts it as bound."""

    async def _run() -> dict[str, Any]:
        async with SessionLocal() as session:
            org = await svc.ensure_org(session)
            tool_name = f"lookup_{uuid4().hex[:8]}"
            await svc._apply_tool_result_cache(session, org_id=org.id, request=_tool_request(tool_name), messages=[{"role": "user", "content": "q"}], optimizations={"tool_result_cache": True})
            await session.commit()
            transcript = [
                {"role": "user", "content": "do the thing"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "call_5", "type": "function", "function": {"name": tool_name, "arguments": "{}"}}]},
                {"role": "user", "content": "follow-up"},
            ]
            optimizations: dict[str, Any] = {"tool_result_cache": True}
            out = await svc._apply_tool_result_cache(session, org_id=org.id, request=_tool_request(tool_name, call_id="call_5"), messages=transcript, optimizations=optimizations)
            return {"out": out, "metrics": optimizations["tool_result_cache_metrics"]}

    result = asyncio.run(_run())
    metrics = result["metrics"]
    assert metrics["bound"] == 1
    assert metrics["reused"] == 1
    roles = [m.get("role") for m in result["out"]]
    assert roles == ["user", "assistant", "tool", "user"]
    assert result["out"][2]["tool_call_id"] == "call_5"
    _assert_no_orphan_tool_turns(result["out"])


# ===========================================================================
# Fix 1 end-to-end: execute path captures -> warm probe replays -> live plan reads
# ===========================================================================

_CAPTURED_BODIES: list[dict[str, Any]] = []


def _read_body(handler: BaseHTTPRequestHandler) -> dict[str, Any]:
    length = int(handler.headers.get("Content-Length", "0") or 0)
    if length <= 0:
        return {}
    return json.loads(handler.rfile.read(length).decode("utf-8"))


def _send(handler: BaseHTTPRequestHandler, payload: dict[str, Any], status: int = 200) -> None:
    body = json.dumps(payload).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


class _CapturingHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path != "/v1/models":
            self.send_response(404)
            self.end_headers()
            return
        _send(self, {"data": [{"id": "byte-warm-model", "label": "Byte Warm Model", "context_window": 8192, "pricing": {"input_per_1m": 0.25, "output_per_1m": 0.75, "currency": "USD"}}]})

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        payload = _read_body(self)
        _CAPTURED_BODIES.append(payload)
        usage = {"prompt_tokens": 9, "completion_tokens": 6, "total_tokens": 15}
        if payload.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for chunk in (
                {"choices": [{"delta": {"content": "Streamed "}, "finish_reason": None}]},
                {"choices": [{"delta": {"content": "policy summary."}, "finish_reason": None}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": usage},
            ):
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            return
        _send(self, {
            "id": "byte-warm",
            "object": "chat.completion",
            "model": str(payload.get("model") or "byte-warm-model"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "A deterministic answer body."}, "finish_reason": "stop"}],
            "usage": usage,
        })

    def log_message(self, *_args: Any) -> None:
        return


class _Server:
    def __enter__(self) -> str:
        self.server = HTTPServer(("127.0.0.1", 0), _CapturingHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_port}/v1"

    def __exit__(self, *_args: Any) -> None:
        self.server.shutdown()
        self.thread.join(timeout=2)


def _signup(client: TestClient) -> tuple[dict[str, str], dict[str, Any]]:
    suffix = uuid4().hex[:10]
    response = client.post(
        "/api/v1/auth/signup",
        json={"email": f"warm-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"Byte Warm {suffix}"},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    return {"Authorization": f"Bearer {payload['access_token']}"}, payload


def _enable_model(client: TestClient, headers: dict[str, str], base_url: str) -> str:
    created = client.post(
        "/api/v1/model-connections",
        headers=headers,
        json={"label": "warm provider", "base_url": base_url, "api_key": f"sk-warm-{uuid4().hex}", "gateway_mode": "byte_compatible", "auto_fetch": False},
    )
    assert created.status_code == 200, created.text
    fetched = client.post(f"/api/v1/model-connections/{created.json()['id']}/fetch-models", headers=headers)
    assert fetched.status_code == 200, fetched.text
    models = client.get("/api/v1/models", headers=headers).json()["models"]
    model = next(item for item in models if item["pricing_status"] == "verified")
    enabled = client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True})
    assert enabled.status_code == 200, enabled.text
    return model["byte_alias"]


_STABLE_SYSTEM = "\n".join(
    f"Policy line {i}: preserve identifiers, source references, and the answer contract exactly as specified."
    for i in range(140)
)


def test_warm_prefix_end_to_end_capture_replay_and_ledger_read() -> None:
    """The full rebuilt loop: three live requests capture + persist the outgoing prefix; the
    off-peak job replays it byte-identically under the live key; the warm KV event folds the
    ledger; the next live plan reads it as warm_observed. Encodes all four old breaks (key
    mismatch, wrong-shaped probe body, history-only sourcing, write-only warm events)."""
    _CAPTURED_BODIES.clear()
    with _Server() as base_url, TestClient(create_app()) as client:
        headers, payload = _signup(client)
        org_id = int(payload["org"]["id"])
        alias_name = _enable_model(client, headers, base_url)

        async def _drive() -> dict[str, Any]:
            async with SessionLocal() as session:
                for topic in ("alpha", "beta", "gamma"):
                    request = ChatRequest(
                        model=alias_name,
                        messages=[
                            {"role": "system", "content": _STABLE_SYSTEM},
                            {"role": "user", "content": f"Question about {topic}: summarize the policy implications."},
                        ],
                        max_tokens=64,
                    )
                    content, _metrics = await svc.execute_chat(session, request, surface="byte", org_id=org_id)
                    assert isinstance(content, str)

                rows = (
                    await session.execute(select(ByteWarmPrefix).where(ByteWarmPrefix.org_id == org_id))
                ).scalars().all()
                assert len(rows) == 1, f"expected one captured warm prefix, got {len(rows)}"
                row = rows[0]
                snapshot_body = json.loads(decrypt_text(row.snapshot_cipher))
                live_bodies = [b for b in _CAPTURED_BODIES if int(b.get("max_tokens") or 0) != 1]
                assert live_bodies, "expected live provider calls"
                stable_count = len(snapshot_body["messages"])
                request_rows = (
                    await session.execute(
                        select(ByteRequest).where(ByteRequest.org_id == org_id).where(ByteRequest.prefix_hash == row.prefix_hash)
                    )
                ).scalars().all()

                # ---- warm pass -------------------------------------------------
                warm_summary = await wj.run_warmup()

                warm_events = (
                    await session.execute(
                        select(ByteKVCacheEvent)
                        .where(ByteKVCacheEvent.org_id == org_id)
                        .where(ByteKVCacheEvent.policy_slug == "byte_cache_warmer")
                    )
                ).scalars().all()

                warm_bodies = [b for b in _CAPTURED_BODIES if int(b.get("max_tokens") or 0) == 1]

                plan = await svc.execute_kv_cache_plan(
                    session,
                    alias=alias_name,
                    messages=[{"role": "user", "content": "first real request after the warm pass"}],
                    surface="byte",
                    org_id=org_id,
                    capability=model_capability_profile("byte_compatible", "byte-warm-model"),
                    model_ref="byte-warm-model",
                    prices={"input_price_per_million": 0.25, "cached_input_price_ratio": 0.5},
                    provider_cache_signals=True,
                )
                return {
                    "row_adapter": row.adapter_profile,
                    "row_hash": row.prefix_hash,
                    "row_key": row.prompt_cache_key,
                    "row_seen": int(row.seen_count),
                    "snapshot_body": snapshot_body,
                    "stable_count": stable_count,
                    "live_first_slice": live_bodies[0]["messages"][:stable_count],
                    "request_rows": len(request_rows),
                    "warm_summary": warm_summary,
                    "warm_events": len(warm_events),
                    "warm_ledgers": [json.loads(e.provider_ledger_json or "{}") for e in warm_events],
                    "warm_bodies": warm_bodies,
                    "plan_state": str(plan["provider_cache_state"]),
                }

        out = asyncio.run(_drive())

    # Capture half: the persisted snapshot IS the leading slice of the live provider body.
    assert out["row_adapter"] == "byte_compatible"
    assert out["snapshot_body"]["messages"] == out["live_first_slice"]
    assert out["row_hash"] == canonicalize_prefix(out["snapshot_body"]["messages"])[1]
    # The request rows the collector keys on advertise the SAME hash the snapshot row carries
    # (the old sourcing read chat-history rows that gateway traffic never wrote).
    assert out["request_rows"] >= 3
    # The hot prefix wrote ONE row (TTL-throttled), refreshed in place.
    assert out["row_seen"] == 1

    # Warm half: the probe replayed the snapshot byte-identically under the captured live key.
    assert out["warm_summary"]["status"] == "completed"
    assert out["warm_summary"]["succeeded"] >= 1
    assert out["warm_bodies"], "expected a max_tokens=1 warm probe against the provider"
    warm_body = out["warm_bodies"][0]
    assert warm_body["messages"] == out["snapshot_body"]["messages"]
    if out["row_key"]:
        assert warm_body["prompt_cache_key"] == out["row_key"]
    # Ledger half: the warm event folded a warm ledger and the live plan read it.
    assert out["warm_events"] >= 1
    assert any(ledger.get("is_warm") for ledger in out["warm_ledgers"])
    assert out["plan_state"] == "warm_observed"


def test_stream_execute_path_captures_warm_prefix_too() -> None:
    """The capture is wired on BOTH provider call sites: the streaming path persists the same
    snapshot row a non-streaming request would."""
    _CAPTURED_BODIES.clear()
    with _Server() as base_url, TestClient(create_app()) as client:
        headers, payload = _signup(client)
        org_id = int(payload["org"]["id"])
        alias_name = _enable_model(client, headers, base_url)

        async def _drive() -> dict[str, Any]:
            async with SessionLocal() as session:
                request = ChatRequest(
                    model=alias_name,
                    messages=[
                        {"role": "system", "content": _STABLE_SYSTEM},
                        {"role": "user", "content": "Stream a short summary of the policy."},
                    ],
                    max_tokens=64,
                    stream=True,
                )
                events = [event async for event in svc.execute_chat_stream_events(session, request, "byte_stream", org_id=org_id)]
                rows = (
                    await session.execute(select(ByteWarmPrefix).where(ByteWarmPrefix.org_id == org_id))
                ).scalars().all()
                return {"events": len(events), "rows": rows, "row_count": len(rows)}

        out = asyncio.run(_drive())

    assert out["events"] >= 1
    assert out["row_count"] == 1
    row = out["rows"][0]
    snapshot_body = json.loads(decrypt_text(row.snapshot_cipher))
    assert snapshot_body["messages"], "stream path must persist the captured prefix slice"
    assert row.prefix_hash == canonicalize_prefix(snapshot_body["messages"])[1]
