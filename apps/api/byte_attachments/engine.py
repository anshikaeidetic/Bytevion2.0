"""Universal file ingestion: turn any uploaded file into a canonical,
optimizable document model.

The canonical model is faithful and complete -- it never drops content.
The Direct lane serializes it in full; the Byte lane distills it. The
saving lives in the distillation step, not here.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any

EXTRACTOR_VERSION = "1"
DENSE_VERSION = "1"
MAX_SECTION_TOKENS = 600
IMAGE_CANONICAL_DIM = 1024
MAX_KEYFRAMES = 8
KEYFRAME_DEDUP_THRESHOLD = 8.0
MAX_ARCHIVE_FILES = 50
MAX_ARCHIVE_BYTES = 8 * 1024 * 1024

# Kinds a later phase will extract -- recognized now, readable soon.
PENDING_KINDS: frozenset[str] = frozenset({"audio", "video"})

_MARKDOWN_EXT = {"md", "markdown", "mdx"}
_NOTEBOOK_EXT = {"ipynb"}
_TABLE_EXT = {"csv", "tsv"}
_MARKUP_EXT = {"html", "htm", "xhtml"}
_TEXT_EXT = {"txt", "text", "log", "rst", "tex", "org", "adoc"}
_CODE_EXT = {
    "py", "js", "ts", "tsx", "jsx", "go", "rs", "java", "kt", "kts", "c", "h", "cpp", "cc",
    "hpp", "cs", "rb", "php", "swift", "scala", "sh", "bash", "zsh", "sql", "r", "lua", "pl",
    "dart", "ex", "exs", "clj", "hs", "ml", "vue", "svelte", "gradle", "groovy", "tf",
}
_DATA_EXT = {"json", "yaml", "yml", "xml", "toml", "ini", "cfg", "conf", "env", "properties"}
_DOCUMENT_EXT = {"pdf", "docx", "doc", "pptx", "ppt", "rtf", "odt", "odp", "pages", "key", "epub"}
_SPREADSHEET_EXT = {"xlsx", "xls", "ods", "numbers"}
_IMAGE_EXT = {"png", "jpg", "jpeg", "gif", "webp", "bmp", "tiff", "tif", "svg", "heic", "heif", "ico", "avif"}
_AUDIO_EXT = {"mp3", "wav", "m4a", "flac", "ogg", "oga", "aac", "opus", "wma", "aiff"}
_VIDEO_EXT = {"mp4", "mov", "webm", "mkv", "avi", "m4v", "flv", "wmv", "mpeg", "mpg"}
_ARCHIVE_EXT = {"zip", "tar", "gz", "tgz", "bz2", "tbz2", "xz", "7z", "rar"}

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"[ \t]+")


def approx_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def content_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_extension(filename: str) -> str:
    name = (filename or "").strip().lower()
    if "." not in name or name.endswith("."):
        return ""
    return name.rsplit(".", 1)[1]


def detect_file_kind(filename: str, mime_type: str = "") -> str:
    ext = file_extension(filename)
    by_ext = {
        **{e: "markdown" for e in _MARKDOWN_EXT},
        **{e: "notebook" for e in _NOTEBOOK_EXT},
        **{e: "code" for e in _CODE_EXT},
        **{e: "table" for e in _TABLE_EXT},
        **{e: "data" for e in _DATA_EXT},
        **{e: "markup" for e in _MARKUP_EXT},
        **{e: "text" for e in _TEXT_EXT},
        **{e: "document" for e in _DOCUMENT_EXT},
        **{e: "spreadsheet" for e in _SPREADSHEET_EXT},
        **{e: "image" for e in _IMAGE_EXT},
        **{e: "audio" for e in _AUDIO_EXT},
        **{e: "video" for e in _VIDEO_EXT},
        **{e: "archive" for e in _ARCHIVE_EXT},
    }
    if ext in by_ext:
        return by_ext[ext]
    mime = (mime_type or "").split(";", 1)[0].strip().lower()
    if mime.startswith("text/"):
        return "text"
    if mime.startswith("image/"):
        return "image"
    if mime.startswith("audio/"):
        return "audio"
    if mime.startswith("video/"):
        return "video"
    if mime in {"application/json", "application/xml"}:
        return "data"
    if mime in {"application/zip", "application/x-tar", "application/gzip"}:
        return "archive"
    if mime == "application/pdf":
        return "document"
    return "binary"


@dataclass
class DocumentSection:
    section_id: str
    kind: str
    title: str
    text: str
    token_estimate: int = 0
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class SectionDigest:
    """L1: a compact, question-independent digest of one section."""

    section_id: str
    title: str
    gist: str
    entities: list[str] = field(default_factory=list)
    numbers: list[str] = field(default_factory=list)
    key_claims: list[str] = field(default_factory=list)
    token_estimate: int = 0


@dataclass
class SectionFacts:
    """L2: structured facts for a table or record-set section."""

    section_id: str
    kind: str
    columns: list[str] = field(default_factory=list)
    row_count: int = 0
    aggregates: list[str] = field(default_factory=list)
    sample_rows: list[str] = field(default_factory=list)
    token_estimate: int = 0


@dataclass
class DenseRepresentation:
    """The dense, multi-resolution view of a document: a whole-document gist
    (L0), per-section digests (L1), and table facts (L2). The raw sections
    (L3) stay on CanonicalDocument -- the dense levels are purely additive."""

    version: str
    doc_gist: str = ""
    section_digests: list[SectionDigest] = field(default_factory=list)
    section_facts: list[SectionFacts] = field(default_factory=list)
    dense_token_estimate: int = 0
    method: str = "extractive"


@dataclass
class CanonicalDocument:
    file_kind: str
    filename: str
    status: str
    sections: list[DocumentSection] = field(default_factory=list)
    token_estimate: int = 0
    error_code: str = ""
    extractor: str = ""
    image_b64: str = ""
    image_media_type: str = ""
    dense: DenseRepresentation | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "file_kind": self.file_kind,
            "filename": self.filename,
            "status": self.status,
            "token_estimate": self.token_estimate,
            "error_code": self.error_code,
            "extractor": self.extractor,
            "image_b64": self.image_b64,
            "image_media_type": self.image_media_type,
            "dense": asdict(self.dense) if self.dense is not None else None,
            "sections": [
                {
                    "section_id": s.section_id,
                    "kind": s.kind,
                    "title": s.title,
                    "text": s.text,
                    "token_estimate": s.token_estimate,
                    "meta": s.meta,
                }
                for s in self.sections
            ],
        }


def _dense_from_dict(data: Any) -> DenseRepresentation | None:
    if not isinstance(data, dict):
        return None
    digests = [
        SectionDigest(
            section_id=str(d.get("section_id") or ""),
            title=str(d.get("title") or ""),
            gist=str(d.get("gist") or ""),
            entities=[str(x) for x in (d.get("entities") or [])],
            numbers=[str(x) for x in (d.get("numbers") or [])],
            key_claims=[str(x) for x in (d.get("key_claims") or [])],
            token_estimate=int(d.get("token_estimate") or 0),
        )
        for d in (data.get("section_digests") or [])
        if isinstance(d, dict)
    ]
    facts = [
        SectionFacts(
            section_id=str(f.get("section_id") or ""),
            kind=str(f.get("kind") or ""),
            columns=[str(x) for x in (f.get("columns") or [])],
            row_count=int(f.get("row_count") or 0),
            aggregates=[str(x) for x in (f.get("aggregates") or [])],
            sample_rows=[str(x) for x in (f.get("sample_rows") or [])],
            token_estimate=int(f.get("token_estimate") or 0),
        )
        for f in (data.get("section_facts") or [])
        if isinstance(f, dict)
    ]
    return DenseRepresentation(
        version=str(data.get("version") or ""),
        doc_gist=str(data.get("doc_gist") or ""),
        section_digests=digests,
        section_facts=facts,
        dense_token_estimate=int(data.get("dense_token_estimate") or 0),
        method=str(data.get("method") or "extractive"),
    )


def canonical_from_dict(data: dict[str, Any]) -> CanonicalDocument:
    sections = [
        DocumentSection(
            section_id=str(s.get("section_id") or ""),
            kind=str(s.get("kind") or "paragraph"),
            title=str(s.get("title") or ""),
            text=str(s.get("text") or ""),
            token_estimate=int(s.get("token_estimate") or 0),
            meta=dict(s.get("meta") or {}),
        )
        for s in (data.get("sections") or [])
        if isinstance(s, dict)
    ]
    return CanonicalDocument(
        file_kind=str(data.get("file_kind") or "binary"),
        filename=str(data.get("filename") or ""),
        status=str(data.get("status") or "ready"),
        sections=sections,
        token_estimate=int(data.get("token_estimate") or 0),
        error_code=str(data.get("error_code") or ""),
        extractor=str(data.get("extractor") or ""),
        image_b64=str(data.get("image_b64") or ""),
        image_media_type=str(data.get("image_media_type") or ""),
        dense=_dense_from_dict(data.get("dense")),
    )


def _decode(data: bytes) -> str:
    for encoding in ("utf-8", "utf-16", "latin-1"):
        try:
            return data.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            continue
    return data.decode("utf-8", errors="replace")


def _section(index: int, kind: str, title: str, text: str, meta: dict[str, Any] | None = None) -> DocumentSection:
    return DocumentSection(
        section_id=f"s{index}",
        kind=kind,
        title=title,
        text=text,
        token_estimate=approx_tokens(text),
        meta=meta or {},
    )


def _group_blocks(text: str) -> list[str]:
    """Split text on blank lines, then group blocks so each section stays
    under the token cap while keeping related lines together."""
    blocks = [b.strip("\n") for b in text.replace("\r\n", "\n").split("\n\n")]
    blocks = [b for b in blocks if b.strip()]
    grouped: list[str] = []
    current: list[str] = []
    current_tokens = 0
    for block in blocks:
        block_tokens = approx_tokens(block)
        if current and current_tokens + block_tokens > MAX_SECTION_TOKENS:
            grouped.append("\n\n".join(current))
            current = []
            current_tokens = 0
        current.append(block)
        current_tokens += block_tokens
    if current:
        grouped.append("\n\n".join(current))
    return grouped


def _extract_blocks(data: bytes, kind: str, title_word: str) -> list[DocumentSection]:
    groups = _group_blocks(_decode(data))
    return [
        _section(index, kind, f"{title_word} {index + 1}", group)
        for index, group in enumerate(groups)
    ]


def _extract_markdown(data: bytes) -> list[DocumentSection]:
    lines = _decode(data).replace("\r\n", "\n").split("\n")
    sections: list[DocumentSection] = []
    title = "Overview"
    body: list[str] = []

    def flush() -> None:
        text = "\n".join(body).strip()
        if text:
            sections.append(_section(len(sections), "section", title, text))

    for line in lines:
        heading = _HEADING_RE.match(line)
        if heading:
            flush()
            title = heading.group(2).strip() or "Section"
            body = []
        else:
            body.append(line)
    flush()
    return sections


def _extract_markup(data: bytes) -> list[DocumentSection]:
    raw = _decode(data)
    raw = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.IGNORECASE | re.DOTALL)
    text = _WS_RE.sub(" ", _TAG_RE.sub("\n", raw))
    return _extract_blocks(text.encode("utf-8"), "section", "Part")


def _extract_data(data: bytes) -> list[DocumentSection]:
    raw = _decode(data)
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return _extract_blocks(data, "data", "Block")
    if isinstance(parsed, dict) and parsed:
        return [
            _section(index, "data", str(key), json.dumps(value, indent=2, ensure_ascii=False, default=str))
            for index, (key, value) in enumerate(parsed.items())
        ]
    return [_section(0, "data", "Document", json.dumps(parsed, indent=2, ensure_ascii=False, default=str))]


def _extract_table(data: bytes, *, tab: bool) -> list[DocumentSection]:
    raw = _decode(data)
    delimiter = "\t" if tab else ","
    rows = list(csv.reader(io.StringIO(raw), delimiter=delimiter))
    rows = [r for r in rows if any(cell.strip() for cell in r)]
    if not rows:
        return []
    header = rows[0]
    body = rows[1:]
    lines = [delimiter.join(header)] + [delimiter.join(r) for r in body]
    return [
        _section(
            0,
            "table",
            "Table",
            "\n".join(lines),
            {"columns": [c.strip() for c in header], "row_count": len(body)},
        )
    ]


def _extract_notebook(data: bytes) -> list[DocumentSection]:
    raw = _decode(data)
    parsed = json.loads(raw)
    cells = parsed.get("cells") if isinstance(parsed, dict) else None
    if not isinstance(cells, list):
        return _extract_blocks(data, "data", "Block")
    sections: list[DocumentSection] = []
    for cell in cells:
        if not isinstance(cell, dict):
            continue
        source = cell.get("source")
        text = "".join(source) if isinstance(source, list) else str(source or "")
        if not text.strip():
            continue
        cell_type = str(cell.get("cell_type") or "code")
        kind = "code" if cell_type == "code" else "section"
        sections.append(_section(len(sections), kind, f"{cell_type.title()} cell {len(sections) + 1}", text))
    return sections


def _unsupported(file_kind: str, filename: str, error_code: str) -> CanonicalDocument:
    return CanonicalDocument(
        file_kind=file_kind,
        filename=filename,
        status="unsupported",
        error_code=error_code,
        extractor=f"none@{EXTRACTOR_VERSION}",
    )


def _extract_pdf(data: bytes) -> list[DocumentSection]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    sections: list[DocumentSection] = []
    for index, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if text:
            sections.append(_section(len(sections), "page", f"Page {index + 1}", text))
    return sections


def _extract_docx(data: bytes) -> list[DocumentSection]:
    import docx

    document = docx.Document(io.BytesIO(data))
    sections: list[DocumentSection] = []
    title = "Overview"
    body: list[str] = []

    def flush() -> None:
        text = "\n".join(body).strip()
        if text:
            sections.append(_section(len(sections), "section", title, text))

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if not text:
            continue
        style = (paragraph.style.name or "").lower() if paragraph.style is not None else ""
        if style.startswith("heading") or style == "title":
            flush()
            title = text
            body = []
        else:
            body.append(text)
    flush()
    for index, table in enumerate(document.tables):
        rows = [" | ".join(cell.text.strip() for cell in row.cells) for row in table.rows]
        text = "\n".join(line for line in rows if line.strip())
        if text:
            sections.append(_section(len(sections), "table", f"Table {index + 1}", text))
    return sections


def _extract_pptx(data: bytes) -> list[DocumentSection]:
    from pptx import Presentation

    presentation = Presentation(io.BytesIO(data))
    sections: list[DocumentSection] = []
    for index, slide in enumerate(presentation.slides):
        parts: list[str] = []
        for shape in slide.shapes:
            if getattr(shape, "has_text_frame", False):
                text = shape.text_frame.text.strip()
                if text:
                    parts.append(text)
        body = "\n".join(parts).strip()
        if body:
            sections.append(_section(len(sections), "slide", f"Slide {index + 1}", body))
    return sections


def _extract_xlsx(data: bytes) -> list[DocumentSection]:
    from openpyxl import load_workbook

    workbook = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    sections: list[DocumentSection] = []
    try:
        for sheet in workbook.worksheets:
            rows: list[str] = []
            for row in sheet.iter_rows(values_only=True):
                cells = ["" if value is None else str(value) for value in row]
                if any(cell.strip() for cell in cells):
                    rows.append(",".join(cells))
            if not rows:
                continue
            header = [cell.strip() for cell in rows[0].split(",")]
            sections.append(
                _section(
                    len(sections),
                    "table",
                    sheet.title or f"Sheet {len(sections) + 1}",
                    "\n".join(rows),
                    {"columns": header, "row_count": max(0, len(rows) - 1)},
                )
            )
    finally:
        workbook.close()
    return sections


def _extract_archive(filename: str, data: bytes) -> list[DocumentSection]:
    import zipfile

    buffer = io.BytesIO(data)
    if not zipfile.is_zipfile(buffer):
        return []
    sections: list[DocumentSection] = []
    consumed = 0
    omitted = 0
    with zipfile.ZipFile(buffer) as archive:
        members = [info for info in archive.infolist() if not info.filename.endswith("/")]
        readable = [info for info in members if detect_file_kind(info.filename) not in {"archive", "image", "audio", "video", "binary"}]
        omitted += max(0, len(readable) - MAX_ARCHIVE_FILES)
        for info in readable[:MAX_ARCHIVE_FILES]:
            remaining = MAX_ARCHIVE_BYTES - consumed
            # Bomb guard: the DECLARED inflated size is checked before any read so
            # one member can never expand past the byte budget in memory.
            if remaining <= 0 or info.file_size > remaining:
                omitted += 1
                continue
            try:
                with archive.open(info) as handle:
                    # +1 catches a lying header: anything past the budget is dropped.
                    inner = handle.read(remaining + 1)
            except Exception:
                continue
            consumed += len(inner)
            if consumed > MAX_ARCHIVE_BYTES:
                omitted += 1
                continue
            for section in extract(info.filename, inner).sections:
                sections.append(
                    _section(len(sections), section.kind, f"{info.filename} - {section.title}", section.text, section.meta)
                )
    if omitted > 0 and sections:
        sections.append(
            _section(len(sections), "note", "Archive truncated", f"({omitted} files omitted)", {"omitted_files": omitted})
        )
    return sections


_OCR_ENGINE: Any = None


def _ocr_engine() -> Any:
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR

        _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


def _ocr_regions(data: bytes) -> list[dict[str, Any]]:
    """OCR with geometry: each region carries its text and bounding box."""
    result, _ = _ocr_engine()(data)
    regions: list[dict[str, Any]] = []
    for row in result or []:
        try:
            text = str(row[1]).strip()
            if not text:
                continue
            xs = [float(point[0]) for point in row[0]]
            ys = [float(point[1]) for point in row[0]]
        except (TypeError, ValueError, IndexError, KeyError):
            continue
        try:
            confidence = min(1.0, max(0.0, float(row[2]))) if len(row) > 2 else 1.0
        except (TypeError, ValueError, IndexError):
            confidence = 1.0
        regions.append({"text": text, "confidence": confidence, "left": min(xs), "right": max(xs), "top": min(ys), "bottom": max(ys)})
    return regions


def _reading_order(regions: list[dict[str, Any]]) -> list[str]:
    """Reconstruct reading order: group regions into lines, top-down then left-right."""
    if not regions:
        return []
    heights = [region["bottom"] - region["top"] for region in regions if region["bottom"] > region["top"]]
    band = max(1.0, (sum(heights) / len(heights) * 0.6) if heights else 12.0)
    ordered = sorted(regions, key=lambda region: (round(region["top"] / band), region["left"]))
    lines: list[str] = []
    current_band: int | None = None
    current: list[str] = []
    for region in ordered:
        region_band = round(region["top"] / band)
        if current_band is not None and region_band != current_band:
            lines.append(" ".join(current))
            current = []
        current.append(region["text"])
        current_band = region_band
    if current:
        lines.append(" ".join(current))
    return lines


def _classify_image(regions: list[dict[str, Any]], width: int, height: int) -> tuple[str, float]:
    """Decide whether OCR text faithfully represents the image, or pixels are needed."""
    area = max(1.0, float(width * height))
    text_area = sum(max(0.0, (r["right"] - r["left"]) * (r["bottom"] - r["top"])) for r in regions)
    coverage = min(1.0, text_area / area)
    total_chars = sum(len(region["text"]) for region in regions)
    if total_chars >= 40 and coverage >= 0.02:
        return "text", coverage
    if total_chars < 12:
        return "visual", coverage
    return "mixed", coverage


def downscale_image(data: bytes, max_dim: int) -> tuple[bytes, str]:
    """Resize an image so its longest side is at most max_dim; returns JPEG bytes."""
    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(data)) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")
    image.thumbnail((max_dim, max_dim))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=82)
    return buffer.getvalue(), "image/jpeg"


def _extract_image(data: bytes) -> tuple[list[DocumentSection], str, str]:
    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(data)) as raw:
        image_format = (raw.format or "image").upper()
        image = ImageOps.exif_transpose(raw).convert("RGB")
    width, height = image.size
    try:
        regions = _ocr_regions(data)
    except Exception:
        regions = []
    lines = _reading_order(regions)
    palette = image.getcolors(maxcolors=4096)
    color_note = f"{len(palette)} distinct colors" if palette else "a rich color range"
    image_class, coverage = _classify_image(regions, width, height)
    summary = (
        f"{image_format} image, {width}x{height} pixels, {color_note}. "
        f"Layout reads as {image_class} (recognized text covers {coverage * 100:.0f}% of the frame)."
    )
    sections = [
        _section(
            0,
            "image",
            "Image",
            summary,
            {
                "width": width,
                "height": height,
                "format": image_format,
                "image_class": image_class,
                "text_coverage": round(coverage, 4),
            },
        )
    ]
    for index, group in enumerate(_group_blocks("\n".join(lines))):
        sections.append(_section(len(sections), "ocr_text", f"Text region {index + 1}", group))
    image_b64 = ""
    image_media_type = ""
    if image_class in ("visual", "mixed"):
        try:
            downscaled, image_media_type = downscale_image(data, IMAGE_CANONICAL_DIM)
            image_b64 = base64.b64encode(downscaled).decode("ascii")
        except Exception:
            image_b64, image_media_type = "", ""
    return sections, image_b64, image_media_type


def extract(filename: str, data: bytes, mime_type: str = "") -> CanonicalDocument:
    """Detect the file type and produce a faithful canonical document model."""
    file_kind = detect_file_kind(filename, mime_type)
    if file_kind in PENDING_KINDS:
        return _unsupported(file_kind, filename, "BYTE_ATTACHMENT_KIND_PENDING")
    extension = file_extension(filename)
    image_b64 = ""
    image_media_type = ""
    try:
        if file_kind == "markdown":
            sections = _extract_markdown(data)
        elif file_kind == "markup":
            sections = _extract_markup(data)
        elif file_kind == "code":
            sections = _extract_blocks(data, "code", "Block")
        elif file_kind == "data":
            sections = _extract_data(data)
        elif file_kind == "table":
            sections = _extract_table(data, tab=extension == "tsv")
        elif file_kind == "notebook":
            sections = _extract_notebook(data)
        elif file_kind == "text":
            sections = _extract_blocks(data, "paragraph", "Part")
        elif file_kind == "document" and extension == "pdf":
            sections = _extract_pdf(data)
        elif file_kind == "document" and extension == "docx":
            sections = _extract_docx(data)
        elif file_kind == "document" and extension == "pptx":
            sections = _extract_pptx(data)
        elif file_kind == "spreadsheet" and extension == "xlsx":
            sections = _extract_xlsx(data)
        elif file_kind == "archive":
            sections = _extract_archive(filename, data)
            if not sections:
                # Nothing readable inside: saying "ready" with zero sections would
                # let chat answer as if the archive had been ingested.
                return _unsupported(file_kind, filename, "BYTE_ATTACHMENT_ARCHIVE_EMPTY")
        elif file_kind == "image":
            sections, image_b64, image_media_type = _extract_image(data)
        else:
            return _unsupported(file_kind, filename, "BYTE_ATTACHMENT_FORMAT_UNSUPPORTED")
    except Exception:
        return CanonicalDocument(
            file_kind=file_kind,
            filename=filename,
            status="failed",
            error_code="BYTE_ATTACHMENT_EXTRACT_FAILED",
            extractor=f"{file_kind}@{EXTRACTOR_VERSION}",
        )
    token_estimate = sum(section.token_estimate for section in sections)
    return CanonicalDocument(
        file_kind=file_kind,
        filename=filename,
        status="ready",
        sections=sections,
        token_estimate=token_estimate,
        extractor=f"{file_kind}@{EXTRACTOR_VERSION}",
        image_b64=image_b64,
        image_media_type=image_media_type,
    )


def canonical_to_prompt(doc: CanonicalDocument) -> str:
    """Serialize the full canonical model into prompt text. This is the
    faithful Direct-lane representation; the Byte lane distills instead."""
    if doc.status != "ready" or not doc.sections:
        return ""
    parts = [f"[Attached file: {doc.filename} ({doc.file_kind})]"]
    for section in doc.sections:
        heading = section.title.strip() or section.kind
        parts.append(f"\n### {heading}\n{section.text.strip()}")
    return "\n".join(parts).strip()


def dense_to_prompt(doc: CanonicalDocument) -> str:
    """Serialize the dense representation -- a stable, question-independent,
    provider-cacheable summary of the document. Empty when not yet built."""
    dense = doc.dense
    if dense is None or dense.version != DENSE_VERSION:
        return ""
    facts_by_id = {facts.section_id: facts for facts in dense.section_facts}
    parts = [f"[Attached file: {doc.filename} ({doc.file_kind}) - summary]"]
    if dense.doc_gist:
        parts.append(dense.doc_gist)
    for digest in dense.section_digests:
        block = [f"\n### {digest.title.strip() or 'Section'} [ref: {digest.section_id}]"]
        if digest.gist:
            block.append(digest.gist)
        block.extend(f"- {claim}" for claim in digest.key_claims)
        if digest.entities:
            block.append(f"Entities: {', '.join(digest.entities)}")
        if digest.numbers:
            block.append(f"Figures: {', '.join(digest.numbers)}")
        facts = facts_by_id.get(digest.section_id)
        if facts is not None:
            if facts.columns:
                block.append(f"Columns ({facts.row_count} rows): {', '.join(facts.columns)}")
            block.extend(facts.aggregates)
            if facts.sample_rows:
                block.append("Sample rows:")
                block.extend(facts.sample_rows)
        parts.append("\n".join(block))
    return "\n".join(parts).strip()


def section_text_to_prompt(doc: CanonicalDocument, section_ids: list[str]) -> str:
    """Render specific raw sections verbatim -- the L3 escalation text."""
    wanted = set(section_ids)
    parts: list[str] = []
    for section in doc.sections:
        if section.section_id in wanted:
            heading = section.title.strip() or section.kind
            parts.append(f"\n### {heading}\n{section.text.strip()}")
    return "\n".join(parts).strip()


_WHISPER_MODEL: Any = None
_transcriber: Any = None
WHISPER_MODEL_SIZE = "base"


def set_transcriber(transcriber: Any) -> None:
    """Override the transcription backend -- used by tests to avoid a model load."""
    global _transcriber
    _transcriber = transcriber


def _whisper_model() -> Any:
    global _WHISPER_MODEL
    if _WHISPER_MODEL is None:
        import os

        from faster_whisper import WhisperModel

        _WHISPER_MODEL = WhisperModel(
            WHISPER_MODEL_SIZE,
            device="cpu",
            compute_type="int8",
            download_root=os.environ.get("BYTE_WHISPER_DIR") or None,
        )
    return _WHISPER_MODEL


def _format_timestamp(seconds: float) -> str:
    total = int(max(0.0, seconds))
    return f"{total // 60:02d}:{total % 60:02d}"


def _run_transcription(filename: str, data: bytes) -> tuple[list[tuple[float, float, str]], float, str]:
    """Return (segments, duration_seconds, language); each segment is (start, end, text)."""
    if _transcriber is not None:
        segments = [(float(start), float(end), str(text)) for start, end, text in _transcriber(filename, data)]
        return segments, max((end for _, end, _ in segments), default=0.0), ""
    raw_segments, info = _whisper_model().transcribe(io.BytesIO(data), beam_size=1)
    segments = [
        (
            float(getattr(item, "start", 0.0) or 0.0),
            float(getattr(item, "end", 0.0) or 0.0),
            str(getattr(item, "text", "") or "").strip(),
        )
        for item in raw_segments
    ]
    return segments, float(getattr(info, "duration", 0.0) or 0.0), str(getattr(info, "language", "") or "")


def _video_keyframes(data: bytes, count: int) -> list[bytes]:
    """Sample evenly spaced frames from a video; returns PNG bytes. Best-effort."""
    import av

    images: list[bytes] = []
    try:
        with av.open(io.BytesIO(data)) as container:
            video_streams = container.streams.video
            if not video_streams:
                return []
            stream = video_streams[0]
            duration = float(container.duration) / 1_000_000.0 if container.duration else 0.0
            for index in range(count):
                try:
                    if duration > 0:
                        container.seek(int(duration * (index + 0.5) / count * 1_000_000))
                    for frame in container.decode(stream):
                        buffer = io.BytesIO()
                        frame.to_image().save(buffer, format="PNG")
                        images.append(buffer.getvalue())
                        break
                except Exception:
                    continue
                if duration <= 0:
                    break
    except Exception:
        return []
    return images


def _frame_fingerprint(data: bytes) -> list[int]:
    """A tiny grayscale thumbnail -- a cheap perceptual fingerprint of a frame."""
    from PIL import Image

    with Image.open(io.BytesIO(data)) as raw:
        thumb = raw.convert("L").resize((16, 16))
    return list(thumb.tobytes())


def _fingerprint_distance(left: list[int], right: list[int]) -> float:
    if not left or len(left) != len(right):
        return 255.0
    return sum(abs(a - b) for a, b in zip(left, right, strict=False)) / len(left)


def _dedupe_keyframes(frames: list[bytes]) -> list[bytes]:
    """Drop near-duplicate frames -- adjacent video frames are highly similar,
    so only novelty-bearing frames (a new slide, a scene change) are kept."""
    kept: list[bytes] = []
    fingerprints: list[list[int]] = []
    for frame in frames:
        try:
            fingerprint = _frame_fingerprint(frame)
        except Exception:
            kept.append(frame)
            continue
        if any(_fingerprint_distance(fingerprint, prior) < KEYFRAME_DEDUP_THRESHOLD for prior in fingerprints):
            continue
        kept.append(frame)
        fingerprints.append(fingerprint)
    return kept


def transcribe_media(filename: str, data: bytes) -> CanonicalDocument:
    """Transcribe audio (or a video's audio track) into a canonical transcript.

    Slow work -- callers run it off the request path.
    """
    file_kind = detect_file_kind(filename)
    try:
        segments, duration, language = _run_transcription(filename, data)
    except Exception:
        return CanonicalDocument(
            file_kind=file_kind,
            filename=filename,
            status="failed",
            error_code="BYTE_ATTACHMENT_EXTRACT_FAILED",
            extractor=f"{file_kind}@{EXTRACTOR_VERSION}",
        )
    summary = (
        f"{file_kind.title()} transcript, {_format_timestamp(duration)} long, "
        f"language {language or 'unknown'}."
    )
    sections = [_section(0, "media", "Transcript", summary, {"duration": duration, "language": language})]
    for start, end, text in segments:
        clean = text.strip()
        if clean:
            sections.append(
                _section(len(sections), "transcript", _format_timestamp(start), clean, {"start": start, "end": end})
            )
    if file_kind == "video":
        for index, frame in enumerate(_dedupe_keyframes(_video_keyframes(data, MAX_KEYFRAMES))):
            try:
                lines = _reading_order(_ocr_regions(frame))
            except Exception:
                lines = []
            joined = "\n".join(lines).strip()
            if joined:
                sections.append(_section(len(sections), "keyframe", f"On-screen text {index + 1}", joined))
    return CanonicalDocument(
        file_kind=file_kind,
        filename=filename,
        status="ready",
        sections=sections,
        token_estimate=sum(section.token_estimate for section in sections),
        extractor=f"{file_kind}@{EXTRACTOR_VERSION}",
    )
