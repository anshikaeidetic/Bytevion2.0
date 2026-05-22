"""Universal file ingestion: turn any uploaded file into a canonical,
optimizable document model.

The canonical model is faithful and complete -- it never drops content.
The Direct lane serializes it in full; the Byte lane distills it. The
saving lives in the distillation step, not here.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from dataclasses import dataclass, field
from typing import Any

EXTRACTOR_VERSION = "1"
MAX_SECTION_TOKENS = 600

# Kinds Phase 1a extracts without third-party dependencies.
TEXT_KINDS: frozenset[str] = frozenset({"text", "markdown", "code", "markup", "data", "table", "notebook"})
# Kinds a later phase will extract -- recognized now, readable soon.
PENDING_KINDS: frozenset[str] = frozenset({"document", "spreadsheet", "image", "audio", "video", "archive"})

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
class CanonicalDocument:
    file_kind: str
    filename: str
    status: str
    sections: list[DocumentSection] = field(default_factory=list)
    token_estimate: int = 0
    error_code: str = ""
    extractor: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "file_kind": self.file_kind,
            "filename": self.filename,
            "status": self.status,
            "token_estimate": self.token_estimate,
            "error_code": self.error_code,
            "extractor": self.extractor,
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


def extract(filename: str, data: bytes, mime_type: str = "") -> CanonicalDocument:
    """Detect the file type and produce a faithful canonical document model."""
    file_kind = detect_file_kind(filename, mime_type)
    if file_kind in PENDING_KINDS:
        return CanonicalDocument(
            file_kind=file_kind,
            filename=filename,
            status="unsupported",
            error_code="BYTE_ATTACHMENT_KIND_PENDING",
            extractor=f"none@{EXTRACTOR_VERSION}",
        )
    if file_kind not in TEXT_KINDS:
        return CanonicalDocument(
            file_kind=file_kind,
            filename=filename,
            status="unsupported",
            error_code="BYTE_ATTACHMENT_KIND_UNSUPPORTED",
            extractor=f"none@{EXTRACTOR_VERSION}",
        )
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
            sections = _extract_table(data, tab=file_extension(filename) == "tsv")
        elif file_kind == "notebook":
            sections = _extract_notebook(data)
        else:
            sections = _extract_blocks(data, "paragraph", "Part")
    except Exception:
        return CanonicalDocument(
            file_kind=file_kind,
            filename=filename,
            status="failed",
            error_code="BYTE_ATTACHMENT_EXTRACT_FAILED",
            extractor=f"{file_kind}@{EXTRACTOR_VERSION}",
        )
    token_estimate = sum(s.token_estimate for s in sections)
    return CanonicalDocument(
        file_kind=file_kind,
        filename=filename,
        status="ready",
        sections=sections,
        token_estimate=token_estimate,
        extractor=f"{file_kind}@{EXTRACTOR_VERSION}",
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
