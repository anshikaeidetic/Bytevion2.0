"""Proof-of-wiring tests for the four module layers made live in apps/api.

These do NOT re-test the modules' internals (those have full unit suites); they assert that the LIVE
consumers actually call into them with the never-worse contract:

1. Stream interceptor: an early-stop cancels the provider stream (provider_stream_closed True, upstream
   aclose() invoked) AND k=0 is byte-identical (yielded deltas == provider deltas).
2. Multimodal coalesce: prepare_chat_payload dedups the staged vision images end-to-end; shadow mode
   records metrics without mutating the staged list.
3. Cache warmer: collect_warmup_candidates reads the three newly-populated ByteRequest fields from real
   rows.
4. Embedding cache: warm-start serves a vector from the persistent store with no recompute; persist=0 is
   byte-identical to the pure-L1 LRU.
"""

from __future__ import annotations

import asyncio
from typing import Any
from uuid import uuid4

import byte_api.services as svc
import pytest
from byte_api.db import SessionLocal, engine, init_db
from byte_api.native_adapters import ByteNativeDelta
from byte_api.schemas import ChatRequest


@pytest.fixture(scope="module", autouse=True)
def _ensure_schema() -> None:
    asyncio.run(init_db())


@pytest.fixture(autouse=True)
def _fresh_engine_pool() -> None:
    asyncio.run(engine.dispose())


def _chat_request(content: str = "hello there", **kwargs: Any) -> ChatRequest:
    return ChatRequest(model="byte-default", messages=[{"role": "user", "content": content}], **kwargs)


async def _seed_alias(session: Any, *, adapter_profile: str = "byte_compatible") -> tuple[int, str]:
    # Unique label/alias per call: the module-scoped sqlite DB persists rows across tests, so reusing a
    # fixed label trips the BYTE_ENDPOINT_LABEL_EXISTS guard.
    suffix = uuid4().hex[:8]
    org = await svc.ensure_org(session)
    endpoint = await svc.create_endpoint(
        session, f"byte-proof-ep-{suffix}", "https://provider.test/v1", "secret", adapter_profile, org_id=org.id
    )
    alias_name = f"byte-proof-alias-{suffix}"
    alias = await svc.create_alias(session, endpoint.id, alias_name, "model-ref", 0.1, 0.2, org_id=org.id)
    return org.id, alias.alias


# ---------------------------------------------------------------------------
# 1) Stream interceptor: early-stop cancel + k=0 byte-identical
# ---------------------------------------------------------------------------


class _RecordingStream:
    """A stub native_stream that records whether aclose() (GeneratorExit) reached it."""

    def __init__(self, deltas: list[str]) -> None:
        self.deltas = deltas
        self.closed = False
        self.emitted: list[str] = []

    def __call__(self, payload: dict[str, Any], timeout_seconds: float):
        async def _gen():
            try:
                for d in self.deltas:
                    self.emitted.append(d)
                    yield ByteNativeDelta(delta=d)
                yield ByteNativeDelta(usage={"prompt_tokens": 4, "completion_tokens": 9}, finish_reason="stop", done=True)
            except GeneratorExit:
                # The interceptor cancelled us: this is the proof the upstream was actually closed.
                self.closed = True
                raise

        return _gen()


def _drain_stream(request: ChatRequest, stub: _RecordingStream, org_id: int) -> list[dict[str, Any]]:
    async def _run() -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        async with SessionLocal() as session:
            async for event in svc.execute_chat_stream_events(session, request, surface="byte_stream", org_id=org_id):
                out.append(event)
        return out

    saved = svc.native_stream
    svc.native_stream = stub
    try:
        return asyncio.run(_run())
    finally:
        svc.native_stream = saved


def test_stream_early_stop_cancels_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(svc.get_settings(), "stream_interceptor_cancel", True, raising=False)
    monkeypatch.setattr(svc.get_settings(), "stream_interceptor_lookahead_k", 0, raising=False)
    # P2-1: the verified-parse JSON close is the one remaining instant cut (filler now
    # needs an end-of-budget match). A complete JSON root that parses terminates the
    # stream; we break, and the enclosing contextlib.aclosing() closes the provider
    # generator -- so the trailing tokens are never generated or billed. The stub
    # records the GeneratorExit that the cancel throws into it.
    import json as _json

    body = _json.dumps({
        "city": "The capital city has a long history spanning seven centuries of river trade",
        "rivers": ["north", "south"],
        "population": 815000,
        "districts": 12,
        "famous_for": "bridges, public archives and the winter market on the old square",
    })
    assert len(body) > 200  # clears every intent's min_content_chars floor
    deltas = [body[:120], body[120:], "TRAILING-SHOULD-NOT-APPEAR-1", "TRAILING-SHOULD-NOT-APPEAR-2"]
    stub = _RecordingStream(deltas)

    async def _setup() -> int:
        async with SessionLocal() as session:
            org_id, _ = await _seed_alias(session)
            return org_id

    org_id = asyncio.run(_setup())
    request = _chat_request("tell me about the city")
    events = _drain_stream(request, stub, org_id)

    # The upstream generator was closed (cancelled) -> the cut tokens were never billed.
    assert stub.closed is True
    # The trailing tokens after the early stop were never generated (stub stopped being pulled) and never
    # yielded to the client.
    assert "TRAILING-SHOULD-NOT-APPEAR" not in "".join(stub.emitted)
    joined = "".join(str(e.get("delta") or "") for e in events)
    assert "TRAILING-SHOULD-NOT-APPEAR" not in joined


def test_stream_k0_is_byte_identical(monkeypatch: pytest.MonkeyPatch) -> None:
    # With k=0 and no early-stop trigger (short prose), the yielded deltas must equal the provider deltas
    # exactly -- the shaping path is a pure pass-through.
    monkeypatch.setattr(svc.get_settings(), "stream_interceptor_lookahead_k", 0, raising=False)
    deltas = ["Hello", ", ", "world", "."]
    stub = _RecordingStream(deltas)

    async def _setup() -> int:
        async with SessionLocal() as session:
            org_id, _ = await _seed_alias(session)
            return org_id

    org_id = asyncio.run(_setup())
    request = _chat_request("say hi")
    events = _drain_stream(request, stub, org_id)
    yielded = [str(e["delta"]) for e in events if "delta" in e and e.get("delta")]
    assert yielded == deltas
    assert stub.closed is False  # short prose never triggers an early stop


# ---------------------------------------------------------------------------
# 2) Multimodal coalesce: end-to-end dedup in prepare_chat_payload
# ---------------------------------------------------------------------------


def _png_b64_red() -> str:
    # Tiny valid 1x1 PNG so the exact-dedup sha256 path collapses two identical tiles.
    import base64

    raw = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    )
    return base64.b64encode(raw).decode("ascii")


def test_coalesce_dedups_payload_end_to_end(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(svc.get_settings(), "multimodal_coalesce_enabled", True, raising=False)
    monkeypatch.setattr(svc.get_settings(), "multimodal_coalesce_shadow", False, raising=False)
    same = _png_b64_red()
    images = [
        {"b64": same, "media_type": "image/png"},
        {"b64": same, "media_type": "image/png"},  # exact duplicate -> dropped
    ]

    async def _run() -> dict[str, Any]:
        async with SessionLocal() as session:
            org_id, _ = await _seed_alias(session)
            request = _chat_request("describe these", metadata={"byte_vision_images": images})
            _decision, _model, _alias, _payload, _comp, _kv, optimizations = await svc.prepare_chat_payload(
                session, request, surface="byte", org_id=org_id
            )
            return optimizations

    optimizations = asyncio.run(_run())
    metrics = optimizations.get("media_coalesce_metrics") or {}
    assert metrics.get("status") == "active"
    assert metrics.get("items_in") == 2
    # The duplicate tile was dropped from the staged list the provider reads.
    assert len(optimizations.get("byte_vision_images") or []) == 1
    assert metrics.get("items_dropped") == 1


def test_coalesce_shadow_records_metrics_without_mutating(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(svc.get_settings(), "multimodal_coalesce_enabled", True, raising=False)
    monkeypatch.setattr(svc.get_settings(), "multimodal_coalesce_shadow", True, raising=False)
    same = _png_b64_red()
    images = [
        {"b64": same, "media_type": "image/png"},
        {"b64": same, "media_type": "image/png"},
    ]

    async def _run() -> dict[str, Any]:
        async with SessionLocal() as session:
            org_id, _ = await _seed_alias(session)
            request = _chat_request("describe these", metadata={"byte_vision_images": images})
            *_rest, optimizations = await svc.prepare_chat_payload(session, request, surface="byte", org_id=org_id)
            return optimizations

    optimizations = asyncio.run(_run())
    metrics = optimizations.get("media_coalesce_metrics") or {}
    # Shadow measures the saving but leaves the staged list untouched.
    assert metrics.get("status") == "shadow"
    assert metrics.get("items_dropped") == 1
    assert len(optimizations.get("byte_vision_images") or []) == 2


# ---------------------------------------------------------------------------
# 3) Cache warmer: collector reads the three populated ByteRequest fields
# ---------------------------------------------------------------------------


def test_cache_warmer_collects_from_real_byte_requests() -> None:
    from byte_api.models import ByteRequest
    from byte_cache_warmer.engine import collect_warmup_candidates

    async def _seed_and_load() -> list[dict[str, Any]]:
        from sqlalchemy import select

        async with SessionLocal() as session:
            # A fresh org per run so the scoped collector query sees only this test's seeds, never
            # ByteRequest rows other tests left in the shared org under a single-process suite.
            from uuid import uuid4

            from byte_api.models import Organization
            org = Organization(name=f"warm-org-{uuid4().hex[:8]}")
            session.add(org)
            await session.commit()
            await session.refresh(org)
            for _ in range(4):
                session.add(
                    ByteRequest(
                        org_id=org.id,
                        surface="byte",
                        selected_alias="byte-warm-alias",
                        prefix_hash="deadbeef" * 8,
                        adapter_profile="byte_compatible",
                        message_count=3,
                    )
                )
            await session.commit()
            rows = (
                await session.execute(
                    select(
                        ByteRequest.org_id,
                        ByteRequest.selected_alias,
                        ByteRequest.prefix_hash,
                        ByteRequest.adapter_profile,
                        ByteRequest.message_count,
                    ).where(ByteRequest.org_id == org.id, ByteRequest.prefix_hash != "")
                )
            ).all()
            return [
                {
                    "org_id": int(r.org_id),
                    "alias_name": str(r.selected_alias or ""),
                    "prefix_hash": str(r.prefix_hash or ""),
                    "adapter_profile": str(r.adapter_profile or ""),
                    "created_at_epoch": 1000.0,
                    "message_count": int(r.message_count or 0),
                }
                for r in rows
            ]

    recent = asyncio.run(_seed_and_load())
    # The three populated fields drive the collector: prefix_hash buckets, adapter_profile gates
    # cacheability, message_count rides through as the sample size.
    candidates = collect_warmup_candidates(recent_requests=recent, top_n=8)
    assert len(candidates) == 1
    cand = candidates[0]
    assert cand.prefix_hash == "deadbeef" * 8
    assert cand.alias_name == "byte-warm-alias"
    assert cand.adapter_profile == "byte_compatible"
    assert cand.occurrence_count == 4
    assert cand.sample_message_count == 3


def test_cache_warmer_skips_non_cacheable_profile() -> None:
    from byte_cache_warmer.engine import collect_warmup_candidates

    # Anthropic-family (byte_messages) is filtered out: its short TTL makes off-peak warming pointless.
    recent = [
        {
            "org_id": 1,
            "alias_name": "a",
            "prefix_hash": "h" * 16,
            "adapter_profile": "byte_messages",
            "created_at_epoch": 1.0,
            "message_count": 2,
        }
        for _ in range(5)
    ]
    assert collect_warmup_candidates(recent_requests=recent, top_n=8) == []


# ---------------------------------------------------------------------------
# 4) Embedding cache: warm-start serves without recompute; persist=0 identical
# ---------------------------------------------------------------------------


def test_embedding_warm_start_serves_without_recompute() -> None:
    import byte_embedding_cache.engine as ec

    ec.reset_embedding_cache()
    ec.clear_persistent_store()
    text = "the stable system prefix"
    key = ec._text_key(text)
    vector = [0.1, 0.2, 0.3, 0.4]
    # Simulate a persistent store handing back one hot row at boot.
    loaded = ec.warm_start_from([("local", "bge-small", key, vector)])
    assert loaded == 1
    # The warmed vector is now served from L1 with NO recompute (no store bound, pure L1 hit).
    served = ec.cached_embedding(text, model="bge-small", provider="local")
    assert served == vector
    ec.reset_embedding_cache()


def test_embedding_persist_off_is_pure_l1() -> None:
    import byte_embedding_cache.engine as ec

    ec.reset_embedding_cache()
    ec.clear_persistent_store()  # persist=0 equivalent: no L2 bound
    text = "no-l2 text"
    # Miss on empty cache.
    assert ec.cached_embedding(text, model="m", provider="local") is None
    # Record + read-back is a pure in-process LRU round-trip with no store interaction.
    ec.record_embedding(text, [1.0, 2.0], model="m", provider="local")
    assert ec.cached_embedding(text, model="m", provider="local") == [1.0, 2.0]
    stats = ec.cache_stats()
    assert stats["l2_enabled"] is False
    assert stats["l2_gets"] == 0
    ec.reset_embedding_cache()
