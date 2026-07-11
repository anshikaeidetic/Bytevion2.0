"""Contract coverage for the retained video inspection endpoints."""

from __future__ import annotations

from functools import partial
from uuid import uuid4

from byte_api.app import create_app
from byte_api.crypto import encrypt_text
from byte_api.db import SessionLocal
from byte_api.models import (
    ByteAttachment,
    ByteVideoChapter,
    ByteVideoKeyframe,
    ByteVideoScene,
)
from fastapi.testclient import TestClient


def _signup(client: TestClient) -> tuple[dict[str, str], int]:
    suffix = uuid4().hex[:10]
    response = client.post(
        "/api/v1/auth/signup",
        json={
            "email": f"video-{suffix}@byte.test",
            "password": "Byte-password-123",
            "org_name": f"Video routes {suffix}",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    return (
        {"Authorization": f"Bearer {body['access_token']}"},
        int(body["org"]["id"]),
    )


async def _seed_video(org_id: int, *, with_index: bool = True) -> str:
    attachment_id = uuid4().hex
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
        if not with_index:
            await session.commit()
            return attachment_id

        first_scene = ByteVideoScene(
            attachment_id=attachment_id,
            ordinal=0,
            start_ms=0,
            end_ms=10_000,
            mean_motion=0.1,
            peak_motion=0.15,
            keyframe_count=1,
            summary_cipher=encrypt_text("Byte introduction"),
        )
        second_scene = ByteVideoScene(
            attachment_id=attachment_id,
            ordinal=1,
            start_ms=10_000,
            end_ms=20_000,
            mean_motion=0.4,
            peak_motion=0.55,
            keyframe_count=1,
            summary_cipher=encrypt_text("Byte demonstration"),
        )
        session.add_all([first_scene, second_scene])
        await session.flush()
        session.add_all(
            [
                ByteVideoChapter(
                    attachment_id=attachment_id,
                    ordinal=0,
                    start_ms=0,
                    end_ms=10_000,
                    title="Introduction",
                    summary_cipher=encrypt_text("Byte intro chapter"),
                    prefix_hash="intro",
                ),
                ByteVideoChapter(
                    attachment_id=attachment_id,
                    ordinal=1,
                    start_ms=10_000,
                    end_ms=20_000,
                    title="Demonstration",
                    summary_cipher=encrypt_text("Fast paced demo"),
                    prefix_hash="demo",
                ),
                ByteVideoKeyframe(
                    attachment_id=attachment_id,
                    scene_id=first_scene.id,
                    frame_index=0,
                    timestamp_ms=2_500,
                    bytes_uri="data:image/jpeg;base64,first",
                    phash_8x8="aa",
                    dhash_8x8="bb",
                    ocr_text_cipher=encrypt_text("Slide one title"),
                    width=640,
                    height=360,
                    blur_score=200.0,
                ),
                ByteVideoKeyframe(
                    attachment_id=attachment_id,
                    scene_id=second_scene.id,
                    frame_index=12,
                    timestamp_ms=14_000,
                    bytes_uri="data:image/jpeg;base64,second",
                    phash_8x8="cc",
                    dhash_8x8="dd",
                    ocr_text_cipher="",
                    width=640,
                    height=360,
                    blur_score=120.0,
                ),
            ]
        )
        await session.commit()
    return attachment_id


def test_video_inspection_endpoints_return_the_exact_index() -> None:
    with TestClient(create_app()) as client:
        headers, org_id = _signup(client)
        assert client.portal is not None
        attachment_id = client.portal.call(_seed_video, org_id)

        chapters = client.get(
            f"/api/v1/video/{attachment_id}/chapters",
            headers=headers,
        )
        assert chapters.status_code == 200
        assert [item["title"] for item in chapters.json()["chapters"]] == [
            "Introduction",
            "Demonstration",
        ]
        assert chapters.json()["chapters"][0]["summary"] == "Byte intro chapter"

        scenes = client.get(
            f"/api/v1/video/{attachment_id}/scenes",
            headers=headers,
        )
        assert scenes.status_code == 200
        scene_items = scenes.json()["scenes"]
        assert [item["ordinal"] for item in scene_items] == [0, 1]

        keyframes = client.get(
            f"/api/v1/video/{attachment_id}/keyframes",
            headers=headers,
            params={"scene_id": scene_items[0]["id"], "limit": 1},
        )
        assert keyframes.status_code == 200
        assert len(keyframes.json()["keyframes"]) == 1
        assert keyframes.json()["keyframes"][0]["ocr_text"] == "Slide one title"

        nearest = client.get(
            f"/api/v1/video/{attachment_id}/frame_at",
            headers=headers,
            params={"timestamp_ms": 13_000},
        )
        assert nearest.status_code == 200
        assert nearest.json()["frame"]["timestamp_ms"] == 14_000

        matches = client.post(
            f"/api/v1/video/{attachment_id}/segment_search",
            headers=headers,
            json={"question": "slide title", "k": 5},
        )
        assert matches.status_code == 200
        assert matches.json()["matches"][0]["kind"] == "keyframe"

        empty_search = client.post(
            f"/api/v1/video/{attachment_id}/segment_search",
            headers=headers,
            json={"question": "", "k": 500},
        )
        assert empty_search.status_code == 200
        assert empty_search.json()["matches"] == []


def test_video_endpoints_enforce_ownership_auth_and_query_bounds() -> None:
    with TestClient(create_app()) as client:
        owner_headers, owner_org_id = _signup(client)
        other_headers, _ = _signup(client)
        assert client.portal is not None
        attachment_id = client.portal.call(_seed_video, owner_org_id)
        empty_id = client.portal.call(
            partial(_seed_video, owner_org_id, with_index=False)
        )
        unknown_id = uuid4().hex

        empty_frame = client.get(
            f"/api/v1/video/{empty_id}/frame_at",
            headers=owner_headers,
        )
        assert empty_frame.status_code == 200
        assert empty_frame.json()["frame"] is None

        for path in (
            f"/api/v1/video/{unknown_id}/chapters",
            f"/api/v1/video/{unknown_id}/scenes",
            f"/api/v1/video/{unknown_id}/keyframes",
            f"/api/v1/video/{unknown_id}/frame_at",
        ):
            assert client.get(path, headers=owner_headers).status_code == 404

        assert client.post(
            f"/api/v1/video/{unknown_id}/segment_search",
            headers=owner_headers,
            json={"question": "title"},
        ).status_code == 404
        assert client.get(
            f"/api/v1/video/{attachment_id}/chapters",
            headers=other_headers,
        ).status_code == 404
        assert client.get(
            f"/api/v1/video/{attachment_id}/chapters",
        ).status_code == 401
        assert client.post(
            f"/api/v1/video/{attachment_id}/segment_search",
            json={"question": "title"},
        ).status_code == 401
        assert client.get(
            f"/api/v1/video/{attachment_id}/frame_at",
            headers=owner_headers,
            params={"timestamp_ms": -1},
        ).status_code == 422
        assert client.get(
            f"/api/v1/video/{attachment_id}/keyframes",
            headers=owner_headers,
            params={"limit": 201},
        ).status_code == 422
