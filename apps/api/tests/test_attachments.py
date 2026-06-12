from __future__ import annotations

import asyncio
import io
import time
import zipfile
from uuid import uuid4

from byte_api.app import create_app
from byte_api.attachments import (
    expand_request_attachments,
    expand_request_attachments_full,
)
from byte_api.config import get_settings
from byte_api.db import SessionLocal
from byte_api.schemas import ByteMessage, ChatRequest
from byte_attachments.engine import (
    CanonicalDocument,
    DocumentSection,
    approx_tokens,
    canonical_to_prompt,
    detect_file_kind,
    extract,
    set_transcriber,
    transcribe_media,
)
from byte_attachments.optimizer import distill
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


def _wait_dense(client: TestClient, headers: dict[str, str], attachment_id: str) -> str:
    for _ in range(60):
        status = client.get(f"/api/v1/attachments/{attachment_id}", headers=headers).json()["dense_status"]
        if status in {"ready", "failed"}:
            return status
        time.sleep(0.1)
    return "timeout"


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
            assert _wait_dense(client, headers, created["id"]) == "ready"

            async def _expand() -> ChatRequest:
                request = ChatRequest(
                    model="byte-auto",
                    messages=[ByteMessage(role="user", content="When is the launch?")],
                    attachment_ids=[created["id"]],
                )
                async with SessionLocal() as session:
                    return await expand_request_attachments(session, request, org_id)

            expanded = asyncio.run(_expand())
            system_text = " ".join(m.content for m in expanded.messages if m.role == "system")
            assert "2026-09-01" in system_text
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


def _section(section_id: str, title: str, text: str, kind: str = "section", meta: dict | None = None) -> DocumentSection:
    return DocumentSection(section_id, kind, title, text, approx_tokens(text), meta or {})


def _canonical(filename: str, file_kind: str, sections: list[DocumentSection]) -> CanonicalDocument:
    return CanonicalDocument(
        file_kind=file_kind,
        filename=filename,
        status="ready",
        sections=sections,
        token_estimate=sum(section.token_estimate for section in sections),
        extractor="test",
    )


def test_distill_small_doc_returns_full() -> None:
    doc = _canonical("note.txt", "text", [_section("s0", "Note", "A short note about the plan.", "paragraph")])
    result = distill(doc, "what is the plan?")
    assert result.mode == "full"
    assert result.distilled_tokens >= result.full_tokens - 4


def test_distill_selects_relevant_sections() -> None:
    filler = "This section covers unrelated background narrative material. " * 40
    target = "The deployment rollback procedure requires draining connections first. " * 40
    sections = [
        _section(f"s{i}", "Rollback procedure" if i == 5 else f"Background {i}", target if i == 5 else filler)
        for i in range(8)
    ]
    doc = _canonical("ops.pdf", "document", sections)
    result = distill(doc, "How does the deployment rollback procedure drain connections?")
    assert result.mode == "selected"
    assert result.distilled_tokens < result.full_tokens
    assert result.sections_selected < result.sections_total
    assert "rollback procedure requires draining" in result.prompt_text


def test_distill_holistic_question_uses_broad_mode() -> None:
    filler = "This section covers unrelated background narrative material. " * 40
    doc = _canonical("ops.pdf", "document", [_section(f"s{i}", f"Part {i}", filler) for i in range(8)])
    result = distill(doc, "Summarize everything across the document.")
    assert result.mode == "broad"


def test_distill_table_compresses_large_table() -> None:
    rows = ["name,score"] + [f"user{i},{i}" for i in range(500)]
    table = _section("s0", "Scores", "\n".join(rows), "table", {"columns": ["name", "score"], "row_count": 500})
    doc = _canonical("scores.xlsx", "spreadsheet", [table])
    result = distill(doc, "What does the scores table contain and what is the score range?")
    assert result.distilled_tokens < result.full_tokens
    assert "more rows" in result.prompt_text
    assert "Column summary" in result.prompt_text


def test_expand_request_distills_large_attachment() -> None:
    get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            headers, auth = _signup(client)
            parts = []
            for index in range(8):
                if index == 5:
                    parts.append("## Rollback procedure\n\n" + "Draining connections before rollback is mandatory. " * 30)
                else:
                    parts.append(f"## Background {index}\n\n" + "Unrelated narrative filler content here. " * 30)
            body = "\n\n".join(parts).encode("utf-8")
            created = client.post(
                "/api/v1/attachments",
                headers=headers,
                files={"file": ("ops.md", body, "text/markdown")},
            ).json()
            assert created["status"] == "ready"
            org_id = auth["org"]["id"]
            assert _wait_dense(client, headers, created["id"]) == "ready"

            async def _expand() -> ChatRequest:
                request = ChatRequest(
                    model="byte-auto",
                    messages=[ByteMessage(role="user", content="How does the rollback procedure handle connections?")],
                    attachment_ids=[created["id"]],
                )
                async with SessionLocal() as session:
                    return await expand_request_attachments(session, request, org_id)

            expanded = asyncio.run(_expand())
            stats = expanded.metadata["byte_attachments"]
            assert stats["distilled_tokens"] < stats["full_tokens"]
            combined = " ".join(message.content for message in expanded.messages)
            assert "Draining connections before rollback" in combined
    finally:
        get_settings.cache_clear()


def test_compare_request_carries_attachment_ids() -> None:
    from byte_api.product import CompareRequest, _chat_request_for_compare

    payload = CompareRequest(
        messages=[{"role": "user", "content": "hello"}],
        attachment_ids=["att-1", "att-2"],
    )
    chat = _chat_request_for_compare(payload)
    assert chat.attachment_ids == ["att-1", "att-2"]


def _incident_term_sheet() -> bytes:
    """A doc engineered so the answer-bearing sentence lives ONLY in the raw section
    text -- never in the dense digest. Every word of the target sentence appears in
    every section (low IDF -> low salience), while three per-section decoy sentences
    carry section-unique tokens + figures (high IDF + number boost) and claim the
    gist and all three key-claim slots. The target has no digits, no capitalized
    entities, and never forms the asserted phrase anywhere else -- so a dense-prefix-
    only payload provably CANNOT contain the phrase."""
    target = (
        "the agreement quietly grants holders a participating preference share on exit outcomes "
        "alongside ordinary distribution mechanics."
    )
    common = (
        "ordinary holders review participating economics and agreement mechanics. "
        "distribution outcomes quietly track share preference levels near exit. "
        "grants of preference move alongside ordinary distribution mechanics. "
    )
    parts = []
    for index in range(8):
        decoys = (
            f"Decoyalpha{index} ledger anchors tranche {index} at {2_000_000 + index} dollars priority. "
            f"Decoybeta{index} conversion applies a {1 + index}x multiple under clause {index * 7 + 3}. "
            f"Decoygamma{index} redemption window spans {30 + index} days from notice issuance. "
        )
        filler = common * 10
        if index == 1:
            parts.append(f"## Economics {index}\n\n{decoys}{target} {filler}")
        else:
            parts.append(f"## Economics {index}\n\n{decoys}{filler}")
    return "\n\n".join(parts).encode("utf-8")


_INCIDENT_PHRASE = "participating preference share on exit outcomes"
_INCIDENT_QUESTION = "Tell me about this in pointers."


def test_compare_direct_gets_full_byte_gets_document_text_for_anaphoric_question() -> None:
    """The incident's lane asymmetry, replayed with its ANAPHORIC question.

    Old code: plan_dense found no anchor ("Tell me about this in pointers." is all
    stopwords + one term absent from the doc), escalated NOTHING, and the byte lane
    got only the detached dense prefix -- the answer-bearing section text never
    entered its payload (the wrong-document mechanism). New code: the unanchored
    plan falls through to distill(), which widens to the broad tier and rides
    ADJACENT to the question."""
    get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            headers, auth = _signup(client)
            created = client.post(
                "/api/v1/attachments",
                headers=headers,
                files={"file": ("term-sheet.md", _incident_term_sheet(), "text/markdown")},
            ).json()
            org_id = auth["org"]["id"]
            # Dense MUST be ready so the old code would have taken the dense-prefix path.
            assert _wait_dense(client, headers, created["id"]) == "ready"

            async def _both() -> tuple[ChatRequest, ChatRequest]:
                question = ByteMessage(role="user", content=_INCIDENT_QUESTION)
                async with SessionLocal() as session:
                    distilled = await expand_request_attachments(
                        session,
                        ChatRequest(model="byte-auto", messages=[question], attachment_ids=[created["id"]]),
                        org_id,
                    )
                async with SessionLocal() as session:
                    full = await expand_request_attachments_full(
                        session,
                        ChatRequest(model="byte-auto", messages=[question], attachment_ids=[created["id"]]),
                        org_id,
                    )
                return distilled, full

            distilled, full = asyncio.run(_both())
            distilled_text = " ".join(message.content for message in distilled.messages)
            full_text = " ".join(message.content for message in full.messages)
            # The byte lane's expanded payload MUST contain the document's section text.
            assert _INCIDENT_PHRASE in distilled_text
            assert _INCIDENT_PHRASE in full_text
            # Still the optimized lane: smaller than the direct lane's full injection.
            assert len(full_text) > len(distilled_text)
    finally:
        get_settings.cache_clear()


def test_pronoun_only_question_gets_distilled_content_adjacent_to_question() -> None:
    """A2: for an unanchored question the document text rides IN the same user message
    as the question (the suffix path), not as a detached prefix the model can treat as
    unrelated background."""
    get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            headers, auth = _signup(client)
            created = client.post(
                "/api/v1/attachments",
                headers=headers,
                files={"file": ("term-sheet.md", _incident_term_sheet(), "text/markdown")},
            ).json()
            org_id = auth["org"]["id"]
            assert _wait_dense(client, headers, created["id"]) == "ready"

            async def _expand() -> ChatRequest:
                async with SessionLocal() as session:
                    return await expand_request_attachments(
                        session,
                        ChatRequest(
                            model="byte-auto",
                            messages=[ByteMessage(role="user", content=_INCIDENT_QUESTION)],
                            attachment_ids=[created["id"]],
                        ),
                        org_id,
                    )

            expanded = asyncio.run(_expand())
            last_user = expanded.messages[-1]
            assert last_user.role == "user"
            assert _INCIDENT_PHRASE in last_user.content
            assert _INCIDENT_QUESTION in last_user.content
            stats = expanded.metadata["byte_attachments"]
            assert stats["levels"] == ["distill"]
    finally:
        get_settings.cache_clear()


def test_plan_dense_unanchored_returns_empty_plan() -> None:
    from byte_attachments.densify import densify
    from byte_attachments.optimizer import plan_dense

    sections = [
        _section(f"s{i}", f"Topic {i}", f"rollout metric {i} measured in detail across the platform trace. " * 20)
        for i in range(6)
    ]
    doc = _canonical("notes.txt", "text", sections)
    doc.dense = densify(doc)
    unanchored = plan_dense(doc, "Tell me about this in pointers.")
    assert unanchored.dense_prefix == ""
    assert unanchored.level_used == "unanchored"
    anchored = plan_dense(doc, "What is rollout metric 3?")
    assert anchored.dense_prefix
    assert anchored.level_used in {"dense", "dense+escalated"}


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
    ImageDraw.Draw(image).text((24, 56), "BYTEVION", fill="black", font=ImageFont.load_default(size=88))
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
                    return await expand_request_attachments(session, request, org_id)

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
        doc = transcribe_media("screencast.mp4", _make_test_video("BYTEVION"))
        assert doc.status == "ready"
        assert doc.file_kind == "video"
        joined = " ".join(section.text for section in doc.sections).lower()
        assert "narration of the screen recording" in joined
        assert any(section.kind == "keyframe" for section in doc.sections)
        assert "byte" in joined
    finally:
        set_transcriber(None)


def test_dense_representation_built_in_background() -> None:
    get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            headers, _ = _signup(client)
            body = "\n\n".join(
                f"Section {index}: this paragraph records rollout metric {index} in measured detail."
                for index in range(40)
            ).encode("utf-8")
            created = client.post(
                "/api/v1/attachments",
                headers=headers,
                files={"file": ("notes.txt", body, "text/plain")},
            ).json()
            assert created["status"] == "ready"
            assert created["dense_status"] in {"pending", "ready"}
            attachment_id = created["id"]
            final = created
            for _ in range(60):
                final = client.get(f"/api/v1/attachments/{attachment_id}", headers=headers).json()
                if final["dense_status"] in {"ready", "failed"}:
                    break
                time.sleep(0.1)
            assert final["dense_status"] == "ready"
            assert final["dense_token_estimate"] > 0
    finally:
        get_settings.cache_clear()


def test_dense_prefix_yields_a_stable_provider_cache_key() -> None:
    get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            from byte_api.native_adapters import BYTE_MESSAGES
            from byte_api.single_model_governor import compile_prompt_module

            headers, auth = _signup(client)
            body = "\n\n".join(
                f"## Topic {i}\n\n"
                + " ".join(
                    f"Topic {i} record {n} captures rollout signal {i}{n} from the measured platform trace."
                    for n in range(14)
                )
                for i in range(16)
            ).encode("utf-8")
            created = client.post(
                "/api/v1/attachments",
                headers=headers,
                files={"file": ("ops.md", body, "text/markdown")},
            ).json()
            org_id = auth["org"]["id"]
            assert _wait_dense(client, headers, created["id"]) == "ready"

            async def _expand(question: str) -> ChatRequest:
                async with SessionLocal() as session:
                    return await expand_request_attachments(
                        session,
                        ChatRequest(
                            model="byte-auto",
                            messages=[ByteMessage(role="user", content=question)],
                            attachment_ids=[created["id"]],
                        ),
                        org_id,
                    )

            first = asyncio.run(_expand("What is topic 2 about?"))
            second = asyncio.run(_expand("Describe topic 9 in full."))
            module_first = compile_prompt_module(
                [{"role": message.role, "content": message.content} for message in first.messages],
                adapter_profile=BYTE_MESSAGES,
                model_ref="claude-sonnet",
                metadata=dict(first.metadata or {}),
            )
            module_second = compile_prompt_module(
                [{"role": message.role, "content": message.content} for message in second.messages],
                adapter_profile=BYTE_MESSAGES,
                model_ref="claude-sonnet",
                metadata=dict(second.metadata or {}),
            )
            assert module_first.hints["cache_key"] == module_second.hints["cache_key"]
            assert module_first.metrics["stable_prefix_tokens"] == module_second.metrics["stable_prefix_tokens"] > 0
            assert module_first.metrics["cacheable_prefix_tokens"] > 0
    finally:
        get_settings.cache_clear()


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


def test_next_tier_walks_the_ladder() -> None:
    from byte_attachments.optimizer import next_tier

    assert next_tier("T0_minimal") == "T1_selected"
    assert next_tier("T1_selected") == "T2_broad"
    assert next_tier("T2_broad") == "T3_full"
    assert next_tier("T3_full") is None


def test_distill_tiers_get_progressively_larger() -> None:
    from byte_attachments.optimizer import distill_tier

    sections = []
    for index in range(10):
        text = ("rollback drains connections cleanly " if index == 4 else f"background filler topic {index} ") * 80
        sections.append(
            DocumentSection(
                section_id=f"s{index}",
                kind="section",
                title=f"Section {index}",
                text=text,
                token_estimate=approx_tokens(text),
            )
        )
    doc = CanonicalDocument(
        file_kind="text",
        filename="ops.txt",
        status="ready",
        sections=sections,
        token_estimate=sum(section.token_estimate for section in sections),
        extractor="text@1",
    )
    question = "How does rollback drain connections?"
    sizes = {
        tier: distill_tier(doc, question, tier).distilled_tokens
        for tier in ("T0_minimal", "T1_selected", "T2_broad", "T3_full")
    }
    assert sizes["T0_minimal"] <= sizes["T1_selected"] <= sizes["T2_broad"] <= sizes["T3_full"]
    assert sizes["T0_minimal"] < sizes["T3_full"]


def test_classify_interaction_labels_extraction() -> None:
    from byte_attachments.interaction import classify_interaction

    table = DocumentSection(
        section_id="s0",
        kind="table",
        title="Sales",
        text="region,units\nnorth,10\nsouth,20",
        token_estimate=20,
        meta={"columns": ["region", "units"], "row_count": 2},
    )
    doc = CanonicalDocument(
        file_kind="table", filename="sales.csv", status="ready", sections=[table], token_estimate=20, extractor="table@1"
    )
    assert classify_interaction("What is the units value for north?", [doc]).kind == "extraction"


def test_classify_interaction_labels_synthesis() -> None:
    from byte_attachments.interaction import classify_interaction

    sections = [
        DocumentSection(section_id=f"s{i}", kind="section", title=f"Topic {i}", text=f"content about topic {i} here", token_estimate=10)
        for i in range(8)
    ]
    doc = CanonicalDocument(
        file_kind="text", filename="notes.txt", status="ready", sections=sections, token_estimate=80, extractor="text@1"
    )
    assert classify_interaction("Summarize the overall implications across all topics.", [doc]).kind == "synthesis"


def test_classify_interaction_labels_transformation() -> None:
    from byte_attachments.interaction import classify_interaction

    table = DocumentSection(section_id="s0", kind="table", title="Data", text="a,b\n1,2", token_estimate=10)
    doc = CanonicalDocument(
        file_kind="table", filename="data.csv", status="ready", sections=[table], token_estimate=10, extractor="table@1"
    )
    assert classify_interaction("Convert this table to JSON.", [doc]).kind == "transformation"
