from __future__ import annotations

import asyncio
import io
import zipfile
from uuid import uuid4

from fastapi.testclient import TestClient

from byte_api.app import create_app
from byte_api.attachments import expand_request_attachments
from byte_api.config import get_settings
from byte_api.db import SessionLocal
from byte_api.schemas import ByteMessage, ChatRequest
from byte_attachments.engine import canonical_to_prompt, detect_file_kind, extract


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


def test_extract_pending_kind_is_unsupported() -> None:
    doc = extract("photo.png", b"\x89PNG placeholder bytes")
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
            body = b"The launch date is 2026-09-01 and the budget is fixed."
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
                    return await expand_request_attachments(session, request, org_id)

            expanded = asyncio.run(_expand())
            user_text = expanded.messages[-1].content
            assert "launch date is 2026-09-01" in user_text
            assert "When is the launch?" in user_text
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
