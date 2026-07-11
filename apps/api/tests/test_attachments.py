from __future__ import annotations

import asyncio
import io
import time
import zipfile
from uuid import uuid4

from byte_api.app import create_app
from byte_api.attachments import expand_request_attachments_full
from byte_api.config import get_settings
from byte_api.db import SessionLocal
from byte_api.schemas import ByteMessage, ChatRequest
from byte_attachments.engine import (
    canonical_to_prompt,
    detect_file_kind,
    extract,
    set_transcriber,
    transcribe_media,
)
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


def test_detect_file_kind_covers_categories() -> None:
    assert detect_file_kind("notes.txt") == "text"
    assert detect_file_kind("README.md") == "markdown"
    assert detect_file_kind("main.py") == "code"
    assert detect_file_kind("data.csv") == "table"
    assert detect_file_kind("config.json") == "data"
    assert detect_file_kind("analysis.ipynb") == "notebook"
    assert detect_file_kind("report.pdf") == "document"
    assert detect_file_kind("photo.png") == "image"
    assert detect_file_kind("clip.mp4") == "video"
    assert detect_file_kind("mystery.unknownext") == "binary"


def test_extract_text_produces_ready_canonical_model() -> None:
    body = ("First paragraph about the project.\n\n" * 3 + "Final paragraph here.").encode("utf-8")
    doc = extract("notes.txt", body)
    assert doc.status == "ready"
    assert doc.file_kind == "text"
    assert doc.sections
    assert doc.token_estimate > 0
    assert canonical_to_prompt(doc).startswith("[Attached file: notes.txt")


def test_extract_markdown_splits_on_headings() -> None:
    body = b"# Title\n\nIntro line.\n\n## Section A\n\nContent A.\n\n## Section B\n\nContent B."
    doc = extract("guide.md", body)
    assert doc.status == "ready"
    titles = [section.title for section in doc.sections]
    assert "Section A" in titles
    assert "Section B" in titles


def test_extract_csv_records_columns_and_rows() -> None:
    doc = extract("scores.csv", b"name,score\nAda,9\nGrace,8\nLin,7")
    assert doc.status == "ready"
    assert doc.file_kind == "table"
    section = doc.sections[0]
    assert section.meta["columns"] == ["name", "score"]
    assert section.meta["row_count"] == 3


def test_extract_sync_path_defers_media() -> None:
    # extract() is the synchronous path; audio and video go through async transcription.
    doc = extract("clip.mp4", b"\x00\x00\x00\x18ftypmp42 placeholder")
    assert doc.status == "unsupported"
    assert doc.error_code == "BYTE_ATTACHMENT_KIND_PENDING"


def test_upload_extracts_and_dedups_by_content() -> None:
    get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            headers, _ = _signup(client)
            body = b"# Spec\n\nThe widget must support every file type.\n"
            first = client.post(
                "/api/v1/attachments",
                headers=headers,
                files={"file": ("spec.md", body, "text/markdown")},
            )
            assert first.status_code == 200
            created = first.json()
            assert created["status"] == "ready"
            assert created["file_kind"] == "markdown"
            assert created["token_estimate"] > 0

            again = client.post(
                "/api/v1/attachments",
                headers=headers,
                files={"file": ("spec-copy.md", body, "text/markdown")},
            )
            assert again.status_code == 200
            assert again.json()["id"] == created["id"]

            listed = client.get("/api/v1/attachments", headers=headers)
            assert listed.status_code == 200
            assert any(item["id"] == created["id"] for item in listed.json()["attachments"])

            assert client.get(f"/api/v1/attachments/{created['id']}", headers=headers).status_code == 200
            assert client.delete(f"/api/v1/attachments/{created['id']}", headers=headers).status_code == 200
            assert client.get(f"/api/v1/attachments/{created['id']}", headers=headers).status_code == 404
    finally:
        get_settings.cache_clear()


def test_empty_upload_is_rejected() -> None:
    get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            headers, _ = _signup(client)
            response = client.post(
                "/api/v1/attachments",
                headers=headers,
                files={"file": ("empty.txt", b"", "text/plain")},
            )
            assert response.status_code == 400
    finally:
        get_settings.cache_clear()


def test_expand_request_injects_attachment_content() -> None:
    get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            headers, auth = _signup(client)
            body = b"The launch date is 2026-09-01 and the budget is fixed for the whole quarter."
            created = client.post(
                "/api/v1/attachments",
                headers=headers,
                files={"file": ("brief.txt", body, "text/plain")},
            ).json()
            org_id = auth["org"]["id"]
            async def _expand() -> ChatRequest:
                request = ChatRequest(
                    model="byte-auto",
                    messages=[ByteMessage(role="user", content="When is the launch?")],
                    attachment_ids=[created["id"]],
                )
                async with SessionLocal() as session:
                    return await expand_request_attachments_full(session, request, org_id)

            expanded = asyncio.run(_expand())
            combined = " ".join(m.content for m in expanded.messages)
            assert "2026-09-01" in combined
            assert "When is the launch?" in expanded.messages[-1].content
    finally:
        get_settings.cache_clear()


def test_extract_docx_reads_headings_and_tables() -> None:
    import docx

    document = docx.Document()
    document.add_heading("Project Scope", level=1)
    document.add_paragraph("The deliverable must support every file kind.")
    document.add_heading("Budget", level=1)
    document.add_paragraph("The budget is fixed for the quarter.")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Item"
    table.cell(0, 1).text = "Cost"
    table.cell(1, 0).text = "Licenses"
    table.cell(1, 1).text = "1200"
    buffer = io.BytesIO()
    document.save(buffer)

    doc = extract("scope.docx", buffer.getvalue())
    assert doc.status == "ready"
    assert doc.file_kind == "document"
    titles = [section.title for section in doc.sections]
    assert "Project Scope" in titles
    assert "Budget" in titles
    assert any(section.kind == "table" for section in doc.sections)


def test_extract_pptx_reads_slides() -> None:
    from pptx import Presentation

    presentation = Presentation()
    layout = presentation.slide_layouts[5]
    for caption in ("Roadmap overview", "Launch milestones"):
        slide = presentation.slides.add_slide(layout)
        slide.shapes.title.text = caption
    buffer = io.BytesIO()
    presentation.save(buffer)

    doc = extract("deck.pptx", buffer.getvalue())
    assert doc.status == "ready"
    assert len(doc.sections) == 2
    assert "Roadmap overview" in doc.sections[0].text


def test_extract_xlsx_reads_sheets_with_meta() -> None:
    from openpyxl import Workbook

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Scores"
    sheet.append(["name", "score"])
    sheet.append(["Ada", 9])
    sheet.append(["Grace", 8])
    buffer = io.BytesIO()
    workbook.save(buffer)

    doc = extract("scores.xlsx", buffer.getvalue())
    assert doc.status == "ready"
    assert doc.file_kind == "spreadsheet"
    section = doc.sections[0]
    assert section.title == "Scores"
    assert section.meta["columns"] == ["name", "score"]
    assert section.meta["row_count"] == 2


def test_extract_zip_recurses_into_members() -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("notes.txt", "Release notes for the widget.")
        archive.writestr("guide.md", "# Guide\n\nInstall steps here.")
    doc = extract("bundle.zip", buffer.getvalue())
    assert doc.status == "ready"
    assert doc.file_kind == "archive"
    joined = " ".join(section.title for section in doc.sections)
    assert "notes.txt" in joined
    assert "guide.md" in joined


def test_extract_bad_pdf_fails_gracefully() -> None:
    doc = extract("broken.pdf", b"not a pdf at all")
    assert doc.status == "failed"
    assert doc.error_code == "BYTE_ATTACHMENT_EXTRACT_FAILED"


def test_extract_legacy_office_format_is_unsupported() -> None:
    doc = extract("legacy.doc", b"old binary word document bytes")
    assert doc.status == "unsupported"
    assert doc.error_code == "BYTE_ATTACHMENT_FORMAT_UNSUPPORTED"


def test_compare_request_carries_attachment_ids() -> None:
    from byte_api.product import CompareRequest, _chat_request_for_compare

    payload = CompareRequest(
        messages=[{"role": "user", "content": "hello"}],
        attachment_ids=["att-1", "att-2"],
    )
    chat = _chat_request_for_compare(payload)
    assert chat.attachment_ids == ["att-1", "att-2"]




def test_extract_image_metadata() -> None:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (320, 240), "white").save(buffer, format="PNG")
    doc = extract("blank.png", buffer.getvalue())
    assert doc.status == "ready"
    assert doc.file_kind == "image"
    assert doc.sections[0].meta["width"] == 320
    assert doc.sections[0].meta["height"] == 240


def test_extract_image_reads_text_with_ocr() -> None:
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (680, 200), "white")
    ImageDraw.Draw(image).text((24, 56), "BYTE", fill="black", font=ImageFont.load_default(size=88))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    doc = extract("sign.png", buffer.getvalue())
    assert doc.status == "ready"
    assert doc.file_kind == "image"
    text = " ".join(section.text for section in doc.sections).lower()
    assert "byte" in text


def test_image_classified_as_visual() -> None:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (240, 240), "steelblue").save(buffer, format="PNG")
    doc = extract("plain.png", buffer.getvalue())
    assert doc.status == "ready"
    assert doc.sections[0].meta["image_class"] == "visual"


def test_image_classified_as_text() -> None:
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (900, 520), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=40)
    for index in range(9):
        draw.text((24, 24 + index * 52), f"Line {index} byte attachment report data", fill="black", font=font)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    doc = extract("report.png", buffer.getvalue())
    assert doc.status == "ready"
    assert doc.sections[0].meta["image_class"] in {"text", "mixed"}
    assert doc.sections[0].meta["text_coverage"] > 0


def test_downscale_image_caps_dimensions() -> None:
    from byte_attachments.engine import downscale_image
    from PIL import Image

    source = io.BytesIO()
    Image.new("RGB", (2000, 1500), "white").save(source, format="PNG")
    out, media_type = downscale_image(source.getvalue(), 768)
    assert media_type == "image/jpeg"
    with Image.open(io.BytesIO(out)) as result:
        assert max(result.size) == 768


def test_model_supports_vision() -> None:
    from byte_api.native_adapters import (
        BYTE_COMPATIBLE,
        BYTE_GENERATIVE,
        BYTE_MESSAGES,
        model_supports_vision,
    )

    assert model_supports_vision(BYTE_MESSAGES, "claude-sonnet") is True
    assert model_supports_vision(BYTE_GENERATIVE, "gemini-flash") is True
    assert model_supports_vision(BYTE_COMPATIBLE, "gpt-4o-mini") is True
    assert model_supports_vision(BYTE_COMPATIBLE, "tiny-text-only-7b") is False


def test_request_body_attaches_vision_image() -> None:
    from byte_api.native_adapters import BYTE_COMPATIBLE, _request_body

    payload = {
        "adapter_profile": BYTE_COMPATIBLE,
        "model_ref": "gpt-4o",
        "messages": [{"role": "user", "content": "What is in this image?"}],
        "byte_vision_images": [{"b64": "QUJD", "media_type": "image/jpeg"}],
    }
    body = _request_body(payload)
    content = body["messages"][-1]["content"]
    assert isinstance(content, list)
    assert any(part.get("type") == "image_url" for part in content)
    assert any(part.get("type") == "text" for part in content)


def test_request_body_skips_image_for_text_only_model() -> None:
    from byte_api.native_adapters import BYTE_COMPATIBLE, _request_body

    payload = {
        "adapter_profile": BYTE_COMPATIBLE,
        "model_ref": "tiny-text-only-7b",
        "messages": [{"role": "user", "content": "Question."}],
        "byte_vision_images": [{"b64": "QUJD", "media_type": "image/jpeg"}],
    }
    body = _request_body(payload)
    assert isinstance(body["messages"][-1]["content"], str)


def test_expand_request_carries_vision_image() -> None:
    get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            from PIL import Image

            headers, auth = _signup(client)
            buffer = io.BytesIO()
            Image.new("RGB", (300, 300), "darkgreen").save(buffer, format="PNG")
            created = client.post(
                "/api/v1/attachments",
                headers=headers,
                files={"file": ("photo.png", buffer.getvalue(), "image/png")},
            ).json()
            assert created["status"] == "ready"
            org_id = auth["org"]["id"]

            async def _expand() -> ChatRequest:
                request = ChatRequest(
                    model="byte-auto",
                    messages=[ByteMessage(role="user", content="Describe this image.")],
                    attachment_ids=[created["id"]],
                )
                async with SessionLocal() as session:
                    return await expand_request_attachments_full(session, request, org_id)

            expanded = asyncio.run(_expand())
            images = expanded.metadata.get("byte_vision_images") or []
            assert len(images) == 1
            assert images[0]["b64"]
            assert images[0]["media_type"]
    finally:
        get_settings.cache_clear()


def test_compare_direct_lane_carries_full_vision_image() -> None:
    get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            from PIL import Image

            headers, auth = _signup(client)
            buffer = io.BytesIO()
            Image.new("RGB", (300, 300), "indigo").save(buffer, format="PNG")
            created = client.post(
                "/api/v1/attachments",
                headers=headers,
                files={"file": ("art.png", buffer.getvalue(), "image/png")},
            ).json()
            org_id = auth["org"]["id"]

            async def _expand() -> ChatRequest:
                request = ChatRequest(
                    model="byte-auto",
                    messages=[ByteMessage(role="user", content="What is this?")],
                    attachment_ids=[created["id"]],
                )
                async with SessionLocal() as session:
                    return await expand_request_attachments_full(session, request, org_id)

            expanded = asyncio.run(_expand())
            images = expanded.metadata.get("byte_vision_images") or []
            assert len(images) == 1
            assert images[0]["b64"]
    finally:
        get_settings.cache_clear()


def test_transcribe_media_builds_transcript() -> None:
    set_transcriber(
        lambda filename, data: [(0.0, 3.0, "First transcript line."), (3.0, 6.0, "Second transcript line.")]
    )
    try:
        doc = transcribe_media("recording.mp3", b"audio-bytes")
        assert doc.status == "ready"
        assert doc.file_kind == "audio"
        assert len(doc.sections) == 3
        joined = " ".join(section.text for section in doc.sections)
        assert "First transcript line." in joined
        assert "Second transcript line." in joined
    finally:
        set_transcriber(None)


def test_audio_attachment_transcribes_async() -> None:
    get_settings.cache_clear()
    set_transcriber(
        lambda filename, data: [
            (0.0, 2.5, "Byte attachment async transcript test."),
            (2.5, 5.0, "The second spoken segment covers the rollout plan."),
        ]
    )
    try:
        with TestClient(create_app()) as client:
            headers, _ = _signup(client)
            response = client.post(
                "/api/v1/attachments",
                headers=headers,
                files={"file": ("memo.wav", b"byte attachment async pipeline audio payload", "audio/wav")},
            )
            assert response.status_code == 200
            created = response.json()
            assert created["file_kind"] == "audio"
            assert created["status"] == "extracting"
            attachment_id = created["id"]

            final = created
            for _ in range(60):
                if final["status"] != "extracting":
                    break
                time.sleep(0.1)
                final = client.get(f"/api/v1/attachments/{attachment_id}", headers=headers).json()
            assert final["status"] == "ready"
            assert final["section_count"] >= 2
            assert final["token_estimate"] > 0
            transcript = client.get(
                f"/api/v1/voice/{attachment_id}/transcript",
                headers=headers,
            )
            assert transcript.status_code == 200, transcript.text
            assert "async transcript test" in transcript.json()["text"]
            segments = client.get(
                f"/api/v1/voice/{attachment_id}/segments",
                headers=headers,
            )
            assert segments.status_code == 200, segments.text
            assert len(segments.json()["segments"]) == 2
    finally:
        set_transcriber(None)
        get_settings.cache_clear()


def _make_test_video(text: str) -> bytes:
    import av
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (640, 360), "white")
    ImageDraw.Draw(image).text((40, 150), text, fill="black", font=ImageFont.load_default(size=64))
    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format="mp4") as container:
        stream = container.add_stream("mpeg4", rate=5)
        stream.width = 640
        stream.height = 360
        stream.pix_fmt = "yuv420p"
        stream.bit_rate = 3_000_000
        for index in range(15):
            frame = av.VideoFrame.from_image(image)
            frame.pts = index
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return buffer.getvalue()


def test_video_keyframes_extracted() -> None:
    from byte_attachments.engine import _video_keyframes
    from PIL import Image

    frames = _video_keyframes(_make_test_video("BYTE FRAME"), 4)
    assert len(frames) >= 1
    with Image.open(io.BytesIO(frames[0])) as result:
        assert result.size == (640, 360)


def test_transcribe_media_handles_video() -> None:
    set_transcriber(lambda filename, data: [(0.0, 4.0, "Narration of the screen recording.")])
    try:
        doc = transcribe_media("screencast.mp4", _make_test_video("BYTE"))
        assert doc.status == "ready"
        assert doc.file_kind == "video"
        joined = " ".join(section.text for section in doc.sections).lower()
        assert "narration of the screen recording" in joined
        assert any(section.kind == "keyframe" for section in doc.sections)
        assert "byte" in joined
    finally:
        set_transcriber(None)


def test_keyframe_dedup_collapses_identical_frames() -> None:
    from byte_attachments.engine import _dedupe_keyframes
    from PIL import Image

    def _png(color: str) -> bytes:
        buffer = io.BytesIO()
        Image.new("RGB", (80, 80), color).save(buffer, format="PNG")
        return buffer.getvalue()

    assert len(_dedupe_keyframes([_png("white")] * 6)) == 1
    distinct = [_png("white"), _png("black"), _png("red"), _png("blue")]
    assert len(_dedupe_keyframes(distinct)) == 4
