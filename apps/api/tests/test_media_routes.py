from __future__ import annotations

from typing import Any
from uuid import uuid4

from byte_api.app import create_app
from fastapi.testclient import TestClient


def _signup(client: TestClient) -> dict[str, str]:
    suffix = uuid4().hex[:10]
    response = client.post(
        "/api/v1/auth/signup",
        json={"email": f"owner-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"Byte Org {suffix}"},
    )
    assert response.status_code == 200
    body = response.json()
    return {"Authorization": f"Bearer {body['access_token']}"}


def test_media_optimizations_get_returns_full_flag_set() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        response = client.get("/api/v1/media/optimizations", headers=headers)
        assert response.status_code == 200
        body = response.json()
        for name in (
            "voice_silence_gate_enabled",
            "voice_segment_reuse_enabled",
            "voice_embed_rag_enabled",
            "voice_rescore_enabled",
            "voice_confidence_gate_enabled",
            "video_scene_segmenter_enabled",
            "video_chapter_index_enabled",
            "video_keyframe_gate_enabled",
            "video_transcript_router_enabled",
            "video_token_compactor_enabled",
            "av_provider_arbitrage_enabled",
            "av_dominance_probe_enabled",
        ):
            assert name in body
            assert isinstance(body[name], bool)
        assert body["media_pipeline_override"] == "unset"
        assert isinstance(body["presets"], list)
        assert len(body["presets"]) >= 1


def test_media_optimizations_patch_persists_changes() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        response = client.patch(
            "/api/v1/media/optimizations",
            headers=headers,
            json={
                "voice_silence_gate_enabled": False,
                "av_dominance_probe_enabled": True,
                "media_pipeline_override": "on",
            },
        )
        assert response.status_code == 200
        body = response.json()
        assert body["voice_silence_gate_enabled"] is False
        assert body["av_dominance_probe_enabled"] is True
        assert body["media_pipeline_override"] == "on"

        # Refetch and assert the values survived
        again = client.get("/api/v1/media/optimizations", headers=headers).json()
        assert again["voice_silence_gate_enabled"] is False
        assert again["media_pipeline_override"] == "on"


def test_media_dominance_summary_returns_empty_state_initially() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        response = client.get("/api/v1/media/dominance/summary", headers=headers)
        assert response.status_code == 200
        body: dict[str, Any] = response.json()
        assert body["total_probes"] == 0
        assert body["single_model_win_rate"] is None
        assert body["multi_model_win_rate"] is None
        assert body["both_sides_win_rate"] is None
        assert body["recent"] == []


def test_media_dominance_for_missing_request_is_404() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        response = client.get("/api/v1/media/dominance/99999999", headers=headers)
        assert response.status_code == 404
        assert response.json()["detail"] == "BYTE_MEDIA_PROBE_NOT_FOUND"


def test_media_routes_require_auth() -> None:
    with TestClient(create_app()) as client:
        response = client.get("/api/v1/media/optimizations")
        assert response.status_code == 401


# ---------------------------------------------------------------------------
# Preset catalog (relocated from the deleted AV-spine sweep) — the same
# catalog the settings payload surfaces under "presets".
# ---------------------------------------------------------------------------

def test_preset_catalog_has_all_required_entries() -> None:
    from byte_api import byte_av_preset

    listed = byte_av_preset.list_presets()
    slugs = {entry["slug"] for entry in listed}
    for required in {"byte_fast_transcribe", "byte_long_lecture", "byte_meeting_recap", "byte_visual_search", "byte_full_forensic"}:
        assert required in slugs


def test_preset_lookup_by_slug() -> None:
    from byte_api import byte_av_preset

    preset = byte_av_preset.preset_by_slug("byte_fast_transcribe")
    assert preset is not None
    assert preset.label == "Fast Transcribe"
    assert any(flag for flag, _ in preset.flags if flag == "voice_silence_gate_enabled")
    assert byte_av_preset.preset_by_slug("does_not_exist") is None
