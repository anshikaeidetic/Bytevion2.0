"""C1a: attachment readiness -- loud strict loading, identity stamps, upload hygiene.

Each test encodes a failure of the pre-C1a code:
 * an extracting attachment was silently SKIPPED (the model answered without the
   document) instead of being awaited / failing loudly;
 * a failed attachment produced a normal 200 answer instead of a 409;
 * request metadata carried the document's raw dense text (doc_digest);
 * re-uploading bytes onto a READY async row zeroed its canonical up front, so
   concurrent chats lost the document mid-refresh;
 * a media-pipeline stub canonical parsed into an EMPTY document and was dropped.

Hermetic: every test signs up a fresh org via the public API.
"""

from __future__ import annotations

import asyncio
import json
import time
from uuid import uuid4

import byte_api.attachments as attachments_module
import pytest
from byte_api.app import create_app
from byte_api.attachments import (
    AttachmentNotReady,
    await_attachments_ready,
    expand_request_attachments,
    expand_request_attachments_full,
    resolve_media_canonical,
)
from byte_api.config import get_settings
from byte_api.crypto import encrypt_text
from byte_api.db import SessionLocal
from byte_api.models import ByteAttachment, ByteVoiceTranscript
from byte_api.schemas import ByteMessage, ChatRequest
from byte_attachments.engine import EXTRACTOR_VERSION, set_transcriber
from fastapi.testclient import TestClient


def _signup(client: TestClient) -> tuple[dict[str, str], dict]:
    suffix = uuid4().hex[:10]
    response = client.post(
        "/api/v1/auth/signup",
        json={"email": f"owner-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"Byte Org {suffix}"},
    )
    assert response.status_code == 200
    payload = response.json()
    return {"Authorization": f"Bearer {payload['access_token']}"}, payload


def _chat_request(attachment_ids: list[str], question: str = "Tell me about this in pointers.") -> ChatRequest:
    return ChatRequest(
        model="byte-auto",
        messages=[ByteMessage(role="user", content=question)],
        attachment_ids=attachment_ids,
    )


def _wait_dense(client: TestClient, headers: dict[str, str], attachment_id: str) -> str:
    for _ in range(100):
        status = client.get(f"/api/v1/attachments/{attachment_id}", headers=headers).json()["dense_status"]
        if status in {"ready", "failed"}:
            return status
        time.sleep(0.05)
    return "timeout"


async def _seed_row(org_id: int, **overrides) -> str:
    attachment_id = str(uuid4())
    defaults = dict(
        id=attachment_id,
        org_id=org_id,
        user_id="u-1",
        filename="seed.txt",
        mime_type="text/plain",
        file_kind="text",
        size_bytes=42,
        content_sha256=uuid4().hex,
        status="ready",
        error_code="",
        canonical_cipher="",
        token_estimate=10,
        section_count=1,
        extractor_version=EXTRACTOR_VERSION,
    )
    defaults.update(overrides)
    async with SessionLocal() as session:
        session.add(ByteAttachment(**defaults))
        await session.commit()
    return attachment_id


# --------------------------------------------------------------------------- #
# await_attachments_ready: block-then-succeed, terminal failures, timeout
# --------------------------------------------------------------------------- #
def test_extracting_attachment_blocks_then_succeeds(monkeypatch) -> None:
    """An extracting row is awaited (polled) and the expansion then delivers the
    document. On the old code the row was silently skipped: the request went out
    WITHOUT the document (the incident's wrong-document mechanism)."""
    get_settings.cache_clear()
    monkeypatch.setattr(attachments_module, "_READY_POLL_SECONDS", 0.02)
    try:
        with TestClient(create_app()) as client:
            headers, auth = _signup(client)
            org_id = auth["org"]["id"]

            async def _run() -> ChatRequest:
                attachment_id = await _seed_row(org_id, status="extracting")

                async def _flip_ready() -> None:
                    await asyncio.sleep(0.1)
                    async with SessionLocal() as session:
                        row = await session.get(ByteAttachment, attachment_id)
                        row.status = "ready"
                        row.canonical_cipher = encrypt_text(
                            json.dumps(
                                {
                                    "file_kind": "text",
                                    "filename": "term-sheet.txt",
                                    "status": "ready",
                                    "token_estimate": 12,
                                    "sections": [
                                        {
                                            "section_id": "s0",
                                            "kind": "paragraph",
                                            "title": "Valuation",
                                            "text": "The investment is $2.5M at a pre-money valuation.",
                                            "token_estimate": 12,
                                        }
                                    ],
                                }
                            )
                        )
                        await session.commit()

                flip = asyncio.create_task(_flip_ready())
                try:
                    async with SessionLocal() as session:
                        return await expand_request_attachments(
                            session, _chat_request([attachment_id], "What is the valuation?"), org_id
                        )
                finally:
                    await flip

            expanded = asyncio.run(_run())
            combined = " ".join(message.content for message in expanded.messages)
            assert "$2.5M" in combined
            assert expanded.metadata["byte_attachments_used"][0]["level"] != "none"
    finally:
        get_settings.cache_clear()


def test_extracting_attachment_times_out_loudly(monkeypatch) -> None:
    get_settings.cache_clear()
    monkeypatch.setattr(attachments_module, "_READY_POLL_SECONDS", 0.01)
    try:
        with TestClient(create_app()) as client:
            headers, auth = _signup(client)
            org_id = auth["org"]["id"]

            async def _run() -> None:
                attachment_id = await _seed_row(org_id, status="extracting")
                async with SessionLocal() as session:
                    await await_attachments_ready(session, [attachment_id], org_id, timeout_s=0.05)

            started = time.monotonic()
            with pytest.raises(AttachmentNotReady) as excinfo:
                asyncio.run(_run())
            assert time.monotonic() - started < 5.0
            assert list(excinfo.value.statuses.values()) == ["extracting"]
    finally:
        get_settings.cache_clear()


def test_failed_attachment_raises_immediately_without_waiting() -> None:
    get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            headers, auth = _signup(client)
            org_id = auth["org"]["id"]

            async def _run() -> None:
                attachment_id = await _seed_row(org_id, status="failed", error_code="BYTE_ATTACHMENT_EXTRACT_FAILED")
                async with SessionLocal() as session:
                    # A generous budget must NOT be consumed: failed is terminal.
                    await await_attachments_ready(session, [attachment_id], org_id, timeout_s=30.0)

            started = time.monotonic()
            with pytest.raises(AttachmentNotReady) as excinfo:
                asyncio.run(_run())
            assert time.monotonic() - started < 5.0
            assert list(excinfo.value.statuses.values()) == ["failed"]
    finally:
        get_settings.cache_clear()


def test_ready_timeout_env_override(monkeypatch) -> None:
    monkeypatch.setenv("BYTE_ATTACHMENT_READY_TIMEOUT_SECONDS", "3.5")
    get_settings.cache_clear()
    try:
        assert get_settings().attachment_ready_timeout_seconds == 3.5
    finally:
        monkeypatch.delenv("BYTE_ATTACHMENT_READY_TIMEOUT_SECONDS", raising=False)
        get_settings.cache_clear()


# --------------------------------------------------------------------------- #
# Endpoint mapping: failed attachment -> 409 BYTE_ATTACHMENT_NOT_READY
# --------------------------------------------------------------------------- #
def test_chat_send_with_failed_attachment_returns_409() -> None:
    """The old code answered 200 WITHOUT the document; now the chat send fails
    loudly with the stable machine code."""
    get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            headers, auth = _signup(client)
            org_id = auth["org"]["id"]
            upload = client.post(
                "/api/v1/attachments",
                headers=headers,
                files={"file": ("broken.pdf", b"not a pdf at all", "application/pdf")},
            ).json()
            assert upload["status"] == "failed"
            created = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "t", "mode": "chat"}).json()
            response = client.post(
                f"/api/v1/chat/sessions/{created['id']}/send",
                headers=headers,
                json={"content": "Explain the attached document.", "attachment_ids": [upload["id"]]},
            )
            assert response.status_code == 409
            assert response.json()["detail"] == "BYTE_ATTACHMENT_NOT_READY"
            assert org_id  # fresh org exercised end to end
    finally:
        get_settings.cache_clear()


def test_chat_stream_with_failed_attachment_emits_sse_error() -> None:
    get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            headers, _ = _signup(client)
            upload = client.post(
                "/api/v1/attachments",
                headers=headers,
                files={"file": ("broken.pdf", b"not a pdf at all", "application/pdf")},
            ).json()
            assert upload["status"] == "failed"
            created = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "t", "mode": "chat"}).json()
            response = client.post(
                f"/api/v1/chat/sessions/{created['id']}/stream",
                headers=headers,
                json={"content": "Explain the attached document.", "attachment_ids": [upload["id"]]},
            )
            assert response.status_code == 200
            events = [json.loads(line[len("data: "):]) for line in response.text.splitlines() if line.startswith("data: ")]
            error_events = [event for event in events if event.get("error")]
            assert error_events
            assert error_events[0]["error"] == "BYTE_ATTACHMENT_NOT_READY"
    finally:
        get_settings.cache_clear()


# --------------------------------------------------------------------------- #
# Metadata hygiene: digest-only bundle + identity/used stamps
# --------------------------------------------------------------------------- #
def test_expanded_metadata_carries_stamps_and_no_raw_text() -> None:
    get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            headers, auth = _signup(client)
            org_id = auth["org"]["id"]
            body = ("## Valuation\n\n" + "The investment is $2.5M at a fixed pre-money valuation. " * 20).encode()
            created = client.post(
                "/api/v1/attachments",
                headers=headers,
                files={"file": ("term-sheet.md", body, "text/markdown")},
            ).json()
            assert created["status"] == "ready"
            assert _wait_dense(client, headers, created["id"]) == "ready"

            async def _run() -> tuple[ChatRequest, ChatRequest]:
                async with SessionLocal() as session:
                    byte_side = await expand_request_attachments(
                        session, _chat_request([created["id"]], "What is the valuation?"), org_id
                    )
                async with SessionLocal() as session:
                    full_side = await expand_request_attachments_full(
                        session, _chat_request([created["id"]], "What is the valuation?"), org_id
                    )
                return byte_side, full_side

            byte_side, full_side = asyncio.run(_run())
            for expanded, level in ((byte_side, None), (full_side, "full")):
                used = expanded.metadata["byte_attachments_used"]
                assert len(used) == 1
                assert used[0]["id"] == created["id"]
                assert len(used[0]["sha256"]) == 64
                assert used[0]["filename"] == "term-sheet.md"
                assert used[0]["full_tokens"] > 0
                assert used[0]["delivered_tokens"] > 0
                if level:
                    assert used[0]["level"] == level
                assert len(expanded.metadata["byte_attachment_identity"]) == 64
            # Same document set -> same identity on BOTH lanes.
            assert byte_side.metadata["byte_attachment_identity"] == full_side.metadata["byte_attachment_identity"]
            # The metadata bundle is digest-only: never the raw document text.
            bundle = byte_side.metadata["byte_attachment_bundle"]
            assert "doc_digest" not in bundle
            assert len(bundle["doc_sha256"]) == 64
            metadata_json = json.dumps(byte_side.metadata, default=str)
            assert "The investment is $2.5M" not in metadata_json
    finally:
        get_settings.cache_clear()


# --------------------------------------------------------------------------- #
# Copy-on-write dedupe refresh: ready rows keep serving the OLD canonical
# --------------------------------------------------------------------------- #
def test_ready_async_row_keeps_serving_old_content_mid_refresh() -> None:
    """Re-uploading the same audio bytes onto a READY (stale-version) row must NOT
    zero its status/canonical up front: chats keep getting the old transcript until
    the background refresh lands. The old code flipped the shared row to
    'extracting' + empty canonical immediately."""
    get_settings.cache_clear()
    import threading

    gate = threading.Event()
    set_transcriber(lambda filename, data: [(0.0, 2.0, "Fresh transcript after refresh.")] if gate.wait(timeout=10) else [])
    try:
        with TestClient(create_app()) as client:
            headers, auth = _signup(client)
            org_id = auth["org"]["id"]
            audio_bytes = b"byte attachment async refresh audio payload"

            # First, install a READY row with the OLD canonical at a stale extractor version.
            gate.set()
            first = client.post(
                "/api/v1/attachments",
                headers=headers,
                files={"file": ("memo.wav", audio_bytes, "audio/wav")},
            ).json()
            attachment_id = first["id"]
            final = first
            for _ in range(100):
                if final["status"] != "extracting":
                    break
                time.sleep(0.05)
                final = client.get(f"/api/v1/attachments/{attachment_id}", headers=headers).json()
            assert final["status"] == "ready"

            async def _prepare_stale() -> None:
                async with SessionLocal() as session:
                    row = await session.get(ByteAttachment, attachment_id)
                    row.extractor_version = "0"
                    row.canonical_cipher = encrypt_text(
                        json.dumps(
                            {
                                "file_kind": "audio",
                                "filename": "memo.wav",
                                "status": "ready",
                                "token_estimate": 8,
                                "sections": [
                                    {
                                        "section_id": "s0",
                                        "kind": "transcript",
                                        "title": "Transcript",
                                        "text": "Old transcript still serving.",
                                        "token_estimate": 8,
                                    }
                                ],
                            }
                        )
                    )
                    await session.commit()

            asyncio.run(_prepare_stale())

            # Re-upload the same bytes with the transcriber BLOCKED: the refresh hangs in flight.
            gate.clear()
            second = client.post(
                "/api/v1/attachments",
                headers=headers,
                files={"file": ("memo.wav", audio_bytes, "audio/wav")},
            ).json()
            assert second["id"] == attachment_id
            # Mid-refresh: the row still serves the OLD canonical (no up-front zeroing).
            assert second["status"] == "ready"

            async def _expand_now() -> ChatRequest:
                async with SessionLocal() as session:
                    return await expand_request_attachments(
                        session, _chat_request([attachment_id], "What does the memo say?"), org_id
                    )

            expanded = asyncio.run(_expand_now())
            combined = " ".join(message.content for message in expanded.messages)
            assert "Old transcript still serving." in combined

            # Release the refresh; the fresh canonical lands on completion.
            gate.set()
            final = second
            for _ in range(100):
                final = client.get(f"/api/v1/attachments/{attachment_id}", headers=headers).json()
                if final["status"] == "ready":
                    refreshed = asyncio.run(_expand_now())
                    if "Fresh transcript after refresh." in " ".join(m.content for m in refreshed.messages):
                        break
                time.sleep(0.05)
            refreshed = asyncio.run(_expand_now())
            assert "Fresh transcript after refresh." in " ".join(m.content for m in refreshed.messages)
    finally:
        set_transcriber(None)
        get_settings.cache_clear()


# --------------------------------------------------------------------------- #
# Media-pipeline stub canonicals resolve to transcripts (or fail loudly)
# --------------------------------------------------------------------------- #
def test_voice_stub_canonical_resolves_to_transcript() -> None:
    get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            headers, auth = _signup(client)
            org_id = auth["org"]["id"]

            async def _run() -> ChatRequest:
                attachment_id = await _seed_row(
                    org_id,
                    filename="standup.wav",
                    file_kind="audio",
                    canonical_cipher=encrypt_text(json.dumps({"source": "byte_voice_pipeline", "attachment_id": "x"})),
                )
                async with SessionLocal() as session:
                    session.add(
                        ByteVoiceTranscript(
                            id=str(uuid4()),
                            attachment_id=attachment_id,
                            org_id=org_id,
                            transcript_version=1,
                            transcript_text_cipher=encrypt_text("The rollout ships in 1.5 weeks per the standup."),
                            token_estimate=12,
                        )
                    )
                    await session.commit()
                async with SessionLocal() as session:
                    return await expand_request_attachments(
                        session, _chat_request([attachment_id], "When does the rollout ship?"), org_id
                    )

            expanded = asyncio.run(_run())
            combined = " ".join(message.content for message in expanded.messages)
            assert "1.5 weeks" in combined
    finally:
        get_settings.cache_clear()


def test_voice_stub_without_transcript_raises_loudly() -> None:
    get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            headers, auth = _signup(client)
            org_id = auth["org"]["id"]

            async def _run() -> ChatRequest:
                attachment_id = await _seed_row(
                    org_id,
                    filename="standup.wav",
                    file_kind="audio",
                    canonical_cipher=encrypt_text(json.dumps({"source": "byte_voice_pipeline", "attachment_id": "x"})),
                )
                async with SessionLocal() as session:
                    return await expand_request_attachments(session, _chat_request([attachment_id]), org_id)

            with pytest.raises(AttachmentNotReady) as excinfo:
                asyncio.run(_run())
            assert list(excinfo.value.statuses.values()) == ["transcript_missing"]
    finally:
        get_settings.cache_clear()


def test_resolve_media_canonical_returns_none_without_rows() -> None:
    get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            _, auth = _signup(client)
            org_id = auth["org"]["id"]

            async def _run():
                attachment_id = await _seed_row(org_id, file_kind="audio")
                async with SessionLocal() as session:
                    record = await session.get(ByteAttachment, attachment_id)
                    return await resolve_media_canonical(session, record)

            assert asyncio.run(_run()) is None
    finally:
        get_settings.cache_clear()
