"""End-to-end coverage for /api/v1/video/* endpoints via direct impl calls + HTTP."""

from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest
from byte_api.app import create_app
from byte_api.crypto import encrypt_text
from byte_api.db import SessionLocal
from byte_api.media_routes import (
    _video_chapters_impl,
    _video_frame_at_impl,
    _video_keyframes_impl,
    _video_route_trace_impl,
    _video_scenes_impl,
    _video_segment_search_impl,
)
from byte_api.models import (
    ByteAttachment,
    ByteUser,
    ByteVideoChapter,
    ByteVideoKeyframe,
    ByteVideoRouteDecision,
    ByteVideoScene,
)
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import select


def _signup(client: TestClient) -> tuple[dict[str, str], int]:
    suffix = uuid4().hex[:10]
    email = f"owner-{suffix}@byte.local"
    response = client.post(
        "/api/v1/auth/signup",
        json={"email": email, "password": "Byte-password-123", "org_name": f"Byte Org {suffix}"},
    )
    assert response.status_code == 200
    body = response.json()

    async def lookup() -> int:
        async with SessionLocal() as session:
            user = (await session.execute(select(ByteUser).where(ByteUser.email == email))).scalar_one()
            return int(user.org_id)

    return {"Authorization": f"Bearer {body['access_token']}"}, asyncio.run(lookup())


def _seed_video(org_id: int) -> str:
    attachment_id = uuid4().hex

    async def go() -> None:
        async with SessionLocal() as session:
            session.add(
                ByteAttachment(
                    id=attachment_id,
                    org_id=org_id,
                    user_id="",
                    filename="byte-test.mp4",
                    mime_type="video/mp4",
                    file_kind="video",
                    size_bytes=4096,
                    content_sha256=uuid4().hex,
                    status="ready",
                )
            )
            scene_a = ByteVideoScene(attachment_id=attachment_id, ordinal=0, start_ms=0, end_ms=10_000, mean_motion=0.1, peak_motion=0.15, keyframe_count=2)
            scene_b = ByteVideoScene(attachment_id=attachment_id, ordinal=1, start_ms=10_000, end_ms=20_000, mean_motion=0.4, peak_motion=0.55, keyframe_count=2)
            session.add_all([scene_a, scene_b])
            await session.flush()
            session.add_all([
                ByteVideoChapter(
                    attachment_id=attachment_id,
                    ordinal=0,
                    start_ms=0,
                    end_ms=10_000,
                    title="intro",
                    summary_cipher=encrypt_text("byte intro chapter"),
                    prefix_hash="",
                ),
                ByteVideoChapter(
                    attachment_id=attachment_id,
                    ordinal=1,
                    start_ms=10_000,
                    end_ms=20_000,
                    title="action",
                    summary_cipher=encrypt_text("fast paced demo"),
                    prefix_hash="",
                ),
            ])
            session.add_all([
                ByteVideoKeyframe(
                    attachment_id=attachment_id,
                    scene_id=scene_a.id,
                    frame_index=0,
                    timestamp_ms=2_500,
                    bytes_uri="data:image/jpeg;base64,xxx",
                    phash_8x8="aa",
                    dhash_8x8="bb",
                    ocr_text_cipher=encrypt_text("slide one title"),
                    width=640,
                    height=360,
                    blur_score=200.0,
                ),
                ByteVideoKeyframe(
                    attachment_id=attachment_id,
                    scene_id=scene_b.id,
                    frame_index=12,
                    timestamp_ms=14_000,
                    bytes_uri="data:image/jpeg;base64,yyy",
                    phash_8x8="cc",
                    dhash_8x8="dd",
                    ocr_text_cipher="",
                    width=640,
                    height=360,
                    blur_score=120.0,
                ),
            ])
            session.add(
                ByteVideoRouteDecision(
                    request_id=None,
                    attachment_id=attachment_id,
                    chosen_tier=2,
                    chosen_provider="byte_generative",
                    question_class="visual",
                    transcript_confidence=0.6,
                    ocr_density=0.2,
                    motion_density=0.3,
                    frames_uploaded=2,
                    tokens_avoided=1_200,
                    decision_reason="small_vlm_window",
                )
            )
            await session.commit()

    asyncio.run(go())
    return attachment_id


def test_video_chapters_endpoint_returns_chapters() -> None:
    with TestClient(create_app()) as client:
        headers, org_id = _signup(client)
        attachment_id = _seed_video(org_id)
        response = client.get(f"/api/v1/video/{attachment_id}/chapters", headers=headers)
        assert response.status_code == 200
        body = response.json()
        assert len(body["chapters"]) == 2
        assert body["chapters"][0]["title"] == "intro"
        assert body["chapters"][0]["summary"] == "byte intro chapter"


def test_video_scenes_endpoint_returns_scenes() -> None:
    with TestClient(create_app()) as client:
        headers, org_id = _signup(client)
        attachment_id = _seed_video(org_id)
        response = client.get(f"/api/v1/video/{attachment_id}/scenes", headers=headers)
        assert response.status_code == 200
        scenes = response.json()["scenes"]
        assert {s["ordinal"] for s in scenes} == {0, 1}


def test_video_keyframes_filter_by_scene_id() -> None:
    with TestClient(create_app()) as client:
        headers, org_id = _signup(client)
        attachment_id = _seed_video(org_id)
        first_scene = client.get(f"/api/v1/video/{attachment_id}/scenes", headers=headers).json()["scenes"][0]
        response = client.get(
            f"/api/v1/video/{attachment_id}/keyframes",
            headers=headers,
            params={"scene_id": first_scene["id"], "limit": 5},
        )
        assert response.status_code == 200
        keyframes = response.json()["keyframes"]
        assert len(keyframes) == 1
        assert keyframes[0]["ocr_text"] == "slide one title"


def test_video_frame_at_returns_nearest() -> None:
    with TestClient(create_app()) as client:
        headers, org_id = _signup(client)
        attachment_id = _seed_video(org_id)
        response = client.get(f"/api/v1/video/{attachment_id}/frame_at?timestamp_ms=13000", headers=headers)
        body = response.json()
        assert response.status_code == 200
        assert body["frame"]["timestamp_ms"] == 14_000


def test_video_segment_search_ranks_chapters_and_keyframes() -> None:
    with TestClient(create_app()) as client:
        headers, org_id = _signup(client)
        attachment_id = _seed_video(org_id)
        response = client.post(
            f"/api/v1/video/{attachment_id}/segment_search",
            headers=headers,
            json={"question": "slide title", "k": 5},
        )
        assert response.status_code == 200
        matches = response.json()["matches"]
        assert any(m["kind"] == "keyframe" for m in matches)


def test_video_route_trace_returns_decisions() -> None:
    with TestClient(create_app()) as client:
        headers, org_id = _signup(client)
        attachment_id = _seed_video(org_id)
        response = client.get(f"/api/v1/video/{attachment_id}/route_trace", headers=headers)
        assert response.status_code == 200
        decisions = response.json()["decisions"]
        assert len(decisions) == 1
        assert decisions[0]["chosen_provider"] == "byte_generative"


def test_video_endpoints_404_for_unknown_attachment() -> None:
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        unknown = uuid4().hex
        for path in (
            f"/api/v1/video/{unknown}/chapters",
            f"/api/v1/video/{unknown}/scenes",
            f"/api/v1/video/{unknown}/keyframes",
            f"/api/v1/video/{unknown}/frame_at?timestamp_ms=0",
            f"/api/v1/video/{unknown}/route_trace",
        ):
            response = client.get(path, headers=headers)
            assert response.status_code == 404, path


def test_video_routes_require_auth() -> None:
    with TestClient(create_app()) as client:
        assert client.get(f"/api/v1/video/{uuid4().hex}/chapters").status_code == 401
        assert client.post(f"/api/v1/video/{uuid4().hex}/segment_search", json={"question": "x"}).status_code == 401


def test_video_impls_404_on_missing_attachment_direct() -> None:
    with TestClient(create_app()) as client:
        _signup(client)

        async def go() -> None:
            async with SessionLocal() as session:
                with pytest.raises(HTTPException) as excinfo:
                    await _video_chapters_impl(session, org_id=999_999, attachment_id="missing")
                assert excinfo.value.status_code == 404
                with pytest.raises(HTTPException):
                    await _video_scenes_impl(session, org_id=999_999, attachment_id="missing")
                with pytest.raises(HTTPException):
                    await _video_keyframes_impl(session, org_id=999_999, attachment_id="missing", scene_id=None, limit=10)
                with pytest.raises(HTTPException):
                    await _video_frame_at_impl(session, org_id=999_999, attachment_id="missing", timestamp_ms=0)
                with pytest.raises(HTTPException):
                    await _video_segment_search_impl(session, org_id=999_999, attachment_id="missing", payload={"question": "x"})
                with pytest.raises(HTTPException):
                    await _video_route_trace_impl(session, org_id=999_999, attachment_id="missing", request_id=None)

        asyncio.run(go())
