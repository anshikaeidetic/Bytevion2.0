from __future__ import annotations

from uuid import uuid4

from byte_api.app import create_app
from fastapi.testclient import TestClient


def _signup(client: TestClient) -> dict[str, str]:
    suffix = uuid4().hex[:10]
    response = client.post(
        "/api/v1/auth/signup",
        json={"email": f"owner-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"Byte Org {suffix}"},
    )
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def test_new_org_defaults_to_maximum_with_everything_on() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        overview = client.get("/api/v1/optimizations", headers=headers)
        assert overview.status_code == 200, overview.text
        settings = overview.json().get("settings", {})
        assert settings.get("default_mode") == "maximum"
        for layer in ("context_distill", "claim_level_cascade", "reasoning_budget_gate", "prediction_prepared_tokens"):
            assert settings.get(layer) is True, layer


def test_maximum_preset_enables_layers_latency_disables() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        low = client.patch("/api/v1/optimizations", headers=headers, json={"default_mode": "lowest_latency"})
        assert low.status_code == 200, low.text
        low_settings = low.json()["settings"]
        assert low_settings.get("claim_level_cascade") is False
        assert low_settings.get("reasoning_budget_gate") is False

        mx = client.patch("/api/v1/optimizations", headers=headers, json={"default_mode": "maximum"})
        assert mx.status_code == 200, mx.text
        mx_settings = mx.json()["settings"]
        for layer in ("claim_level_cascade", "reasoning_budget_gate", "prediction_prepared_tokens", "context_distill", "output_bound"):
            assert mx_settings.get(layer) is True, layer


def test_default_model_sentinels_route_to_auto() -> None:
    # Any client that sends a generic Byte "use my model" sentinel (or omits the model)
    # must route to the org's enabled model via the auto-router, not 503 with
    # BYTE_ALIAS_NOT_CONFIGURED. Concrete model names pass through untouched.
    from byte_api.services import _normalize_default_model

    for sentinel in ("", "byte", "byte-default", "byte-auto", "byte-router-auto", "default", "BYTE-DEFAULT", "  byte-default  "):
        assert _normalize_default_model(sentinel) == "auto", sentinel
    assert _normalize_default_model("auto") == "auto"
    assert _normalize_default_model("gpt-4o") == "gpt-4o"
    assert _normalize_default_model("byte-3-deepseek-v4-pro") == "byte-3-deepseek-v4-pro"
    assert _normalize_default_model(None) == "auto"


def test_provider_add_with_unreachable_url_does_not_500() -> None:
    # A correct key + auto-fetch that fails must never surface a raw 500: the
    # connection is saved and the model import is reported as a best-effort warning.
    with TestClient(create_app()) as client:
        headers = _signup(client)
        response = client.post(
            "/api/v1/model-connections",
            headers=headers,
            json={
                "label": "unreachable",
                "base_url": "https://byte-unreachable.invalid",
                "api_key": f"sk-{uuid4().hex}",
                "gateway_mode": "byte_compatible",
                "auto_fetch": True,
            },
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body.get("id")
        assert body.get("fetch_result", {}).get("status") == "error"


def test_cache_entry_upsert_guard_resolves_concurrent_write() -> None:
    # Two identical cache writes (same org_id, alias, cache_key) must resolve to a
    # single row with no raised IntegrityError. The savepoint upsert keeps a cache
    # race from turning a finished response into a 500 (C4 zero-error guarantee).
    # Uses a dedicated, disposed engine so the module connection pool (which other
    # tests bind to their own event loops) can't make this single-loop test hang.
    import asyncio

    from byte_api import services
    from byte_api.config import get_settings
    from byte_api.crypto import encrypt_text
    from byte_api.models import Base, ByteCacheEntry, Organization
    from sqlalchemy import func, select
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    async def _run() -> None:
        local_engine = create_async_engine(get_settings().database_url)
        try:
            async with local_engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            session_factory = async_sessionmaker(local_engine, expire_on_commit=False)
            async with session_factory() as session:
                org = Organization(name=f"c4-{uuid4().hex[:8]}", slug=f"c4-{uuid4().hex[:8]}")
                session.add(org)
                await session.commit()
                await session.refresh(org)
                org_id = int(org.id)
                cache_key = uuid4().hex
                first = ByteCacheEntry(org_id=org_id, cache_key=cache_key, alias="byte-x", answer_cipher=encrypt_text("a1"), prompt_hash="h")
                assert await services._add_cache_row(session, first) is True
                # The second identical-key insert is caught (returns False), never raised.
                second = ByteCacheEntry(org_id=org_id, cache_key=cache_key, alias="byte-x", answer_cipher=encrypt_text("a2"), prompt_hash="h")
                assert await services._add_cache_row(session, second) is False
                await session.commit()
                count = (
                    await session.execute(
                        select(func.count())
                        .select_from(ByteCacheEntry)
                        .where(ByteCacheEntry.org_id == org_id)
                        .where(ByteCacheEntry.cache_key == cache_key)
                    )
                ).scalar_one()
                assert count == 1
        finally:
            await local_engine.dispose()

    asyncio.run(_run())


def test_code_fence_engages_code_context_detection() -> None:
    # A coding harness on the plain /v1 gateway (no context_kind metadata) must
    # still engage code-context optimizations when it sends a fenced code block;
    # a conversational prompt must not (C5 surface parity for the coding client).
    from byte_api import services
    from byte_api.schemas import ChatRequest

    code_request = ChatRequest(
        model="byte-x",
        messages=[{"role": "user", "content": "Fix this:\n```python\ndef f():\n    return 1\n```"}],
    )
    plain_request = ChatRequest(
        model="byte-x",
        messages=[{"role": "user", "content": "Explain the incident triage workflow in three bullets."}],
    )
    assert services._request_has_code_block(code_request) is True
    assert services._request_has_code_block(plain_request) is False


def test_inline_vision_openai_and_anthropic_parse_and_preflight() -> None:
    # Inline images on the plain /v1 gateway must parse in BOTH provider formats,
    # flatten cleanly to text, and be preflighted (downscaled) before they reach the
    # provider — the per-API image optimization the founder asked for (C2).
    import asyncio
    import base64
    import io

    from byte_api import services
    from byte_api.schemas import ChatRequest
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (10, 20, 30)).save(buffer, format="PNG")
    png_b64 = base64.b64encode(buffer.getvalue()).decode("ascii")

    # OpenAI vision part format (/v1/chat/completions).
    openai_request = ChatRequest(
        model="gpt-4o",
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": "What is in this image?"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
            ],
        }],
    )
    assert openai_request.messages[0].content == "What is in this image?"
    assert len(openai_request.messages[0]._byte_images) == 1

    # Anthropic image block format (/v1/messages).
    anthropic_request = ChatRequest(
        model="claude-3-5-sonnet",
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe it."},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_b64}},
            ],
        }],
    )
    assert anthropic_request.messages[0].content == "Describe it."
    assert len(anthropic_request.messages[0]._byte_images) == 1

    # Preflight optimizes each image and stages it for the per-provider vision attach.
    optimized = asyncio.run(services._apply_inline_vision(openai_request))
    staged = (optimized.metadata or {}).get("byte_vision_images") or []
    assert len(staged) == 1
    assert staged[0].get("b64")
    assert staged[0].get("media_type") == "image/jpeg"


def test_v1_attachments_via_api_key_upload_list_get_delete_and_isolation() -> None:
    # A Byte API key (coding harness / SDK) must be able to upload a doc and then
    # reference it on a /v1 chat request — with strict per-org isolation (C3).
    with TestClient(create_app()) as client:
        headers = _signup(client)
        key = client.post("/api/v1/keys", headers=headers, json={"name": "attach"}).json()["key"]
        auth = {"Authorization": f"Bearer {key}"}
        body = b"# Byte\n\nRelease checklist: ship V3.3 with every optimization on.\n"
        upload = client.post("/v1/attachments", headers=auth, files={"file": ("notes.md", body, "text/markdown")})
        assert upload.status_code == 200, upload.text
        attachment = upload.json()
        assert attachment["id"]
        assert attachment["status"] == "ready"

        # Cross-org isolation: another org's key cannot read this attachment.
        other_headers = _signup(client)
        other_key = client.post("/api/v1/keys", headers=other_headers, json={"name": "other"}).json()["key"]
        miss = client.get(f"/v1/attachments/{attachment['id']}", headers={"Authorization": f"Bearer {other_key}"})
        assert miss.status_code == 404

        # Owner can list, fetch, and delete it.
        listed = client.get("/v1/attachments", headers=auth)
        assert listed.status_code == 200
        assert any(item["id"] == attachment["id"] for item in listed.json()["attachments"])
        assert client.get(f"/v1/attachments/{attachment['id']}", headers=auth).status_code == 200
        assert client.delete(f"/v1/attachments/{attachment['id']}", headers=auth).status_code == 200
        assert client.get(f"/v1/attachments/{attachment['id']}", headers=auth).status_code == 404


def test_capability_filter_excludes_non_vision_for_image_request() -> None:
    # C6: capability-aware routing must drop known non-vision candidates when the
    # request carries images, keep known vision-capable ones, and never drop an
    # unknown model (unknown == capable by policy so it is always retained).
    import base64
    import io

    from byte_api.provider_capabilities import (
        capabilities_for,
        filter_candidates_by_capability,
        requires_vision,
    )
    from byte_api.schemas import ChatRequest
    from PIL import Image

    # Build a minimal valid PNG image.
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), (0, 0, 0)).save(buf, format="PNG")
    png_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    # A request with an inline image (OpenAI vision part format).
    vision_request = ChatRequest(
        model="byte-x",
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this image."},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
            ],
        }],
    )
    # A plain text-only request.
    text_request = ChatRequest(
        model="byte-x",
        messages=[{"role": "user", "content": "Summarise the report."}],
    )

    # requires_vision must detect the inline image.
    assert requires_vision(vision_request) is True
    assert requires_vision(text_request) is False

    # capabilities_for: known non-vision (o3-mini) returns vision=False;
    # known vision model (gpt-4o) returns vision=True;
    # completely unknown model returns vision=True (permissive default).
    assert capabilities_for(None, "o3-mini").vision is False
    assert capabilities_for(None, "gpt-4o").vision is True
    assert capabilities_for(None, "byte-unknown-model-xyz").vision is True

    # Build three candidates: one non-vision, one vision, one unknown.
    candidates = [
        {"alias": "c-o3mini",   "model_ref": "o3-mini",               "adapter_profile": "byte_compatible"},
        {"alias": "c-gpt4o",    "model_ref": "gpt-4o",                "adapter_profile": "byte_compatible"},
        {"alias": "c-unknown",  "model_ref": "byte-unknown-xyz-1234",  "adapter_profile": "byte_compatible"},
    ]

    # Vision request: o3-mini must be filtered; gpt-4o and unknown must remain.
    vision_filtered = filter_candidates_by_capability(candidates, vision_request)
    aliases_after = [c["alias"] for c in vision_filtered]
    assert "c-o3mini" not in aliases_after, "non-vision model should be excluded for image request"
    assert "c-gpt4o" in aliases_after, "vision model should be retained"
    assert "c-unknown" in aliases_after, "unknown model must not be filtered (permissive default)"

    # Text-only request: all candidates must survive (no filtering needed).
    text_filtered = filter_candidates_by_capability(candidates, text_request)
    assert len(text_filtered) == 3, "text-only request must not remove any candidate"

    # Safety: if filtering would empty the list, fall back to unfiltered.
    only_non_vision = [
        {"alias": "c-o3",    "model_ref": "o3",      "adapter_profile": "byte_compatible"},
        {"alias": "c-o3mini","model_ref": "o3-mini",  "adapter_profile": "byte_compatible"},
    ]
    fallback = filter_candidates_by_capability(only_non_vision, vision_request)
    assert fallback == only_non_vision, "all-filtered set must fall back to unfiltered"
