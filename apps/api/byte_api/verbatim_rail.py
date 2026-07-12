from __future__ import annotations

import base64
import hashlib
import io
import re
import textwrap
import time
from typing import Any

_ATOM_PATTERNS = (
    r"\b[0-9a-fA-F]{7,64}\b",
    r"(?:[A-Za-z]:\\|/)[^\s'\"`]+",
    r"https?://[^\s'\"`]+",
    r"`[^`\n]+`",
    r"(?:'[^'\n]+'|\"[^\"\n]+\")",
    r"\[[A-Za-z0-9_.:/-]+\]",
    r"--?[A-Za-z][A-Za-z0-9_-]*",
    r"\b[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?\b",
    r"\b[A-Za-z_][A-Za-z0-9_.-]*(?=\s*[:=(])",
    r"\b(?:not|never|without|must|cannot|failed|error|except|only|required|forbidden|preserve|unchanged)\b",
)

_CONSTRAINT_LINE = re.compile(
    r"\b(?:not|never|without|must|cannot|except|only|required|forbidden|preserve|unchanged|do\s+not)\b",
    flags=re.IGNORECASE,
)
_MIN_SOURCE_CHARS = 6_000
_MAX_PAGES = 6
_LINES_PER_PAGE = 150
_WRAP_COLUMNS = 150


def extract_verbatim_atoms(value: Any) -> list[dict[str, Any]]:
    text = str(value or "")
    atoms: dict[tuple[int, int, str], dict[str, Any]] = {}
    for pattern in _ATOM_PATTERNS:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            atom = match.group(0)
            key = (match.start(), match.end(), atom)
            atoms[key] = {
                "text": atom,
                "start": match.start(),
                "end": match.end(),
                "sha256": hashlib.sha256(atom.encode("utf-8")).hexdigest(),
            }
    return [atoms[key] for key in sorted(atoms)]


def build_verbatim_factsheet(value: Any) -> dict[str, Any]:
    atoms = extract_verbatim_atoms(value)
    return {
        "status": "research_only",
        "verbatim_atoms": atoms,
        "verbatim_failures": 0,
        "source_sha256": hashlib.sha256(str(value or "").encode("utf-8")).hexdigest(),
    }


def _render_pages(lines: list[str]) -> list[str]:
    from PIL import Image, ImageDraw, ImageFont

    wrapped: list[str] = []
    for line_number, line in enumerate(lines, start=1):
        chunks = textwrap.wrap(
            line,
            width=_WRAP_COLUMNS,
            replace_whitespace=False,
            drop_whitespace=False,
        ) or [""]
        wrapped.extend(
            f"{line_number:05d}:{chunk}" if index == 0 else f"     :{chunk}"
            for index, chunk in enumerate(chunks)
        )
    if not wrapped or len(wrapped) > _MAX_PAGES * _LINES_PER_PAGE:
        return []
    font = ImageFont.load_default(size=18)
    pages: list[str] = []
    for start in range(0, len(wrapped), _LINES_PER_PAGE):
        page_lines = wrapped[start : start + _LINES_PER_PAGE]
        image = Image.new("L", (1800, 42 + 24 * len(page_lines)), color=255)
        draw = ImageDraw.Draw(image)
        draw.multiline_text(
            (24, 20),
            "\n".join(page_lines),
            fill=0,
            font=font,
            spacing=5,
        )
        output = io.BytesIO()
        image.save(output, format="PNG", optimize=True, compress_level=9)
        pages.append(
            "data:image/png;base64,"
            + base64.b64encode(output.getvalue()).decode("ascii")
        )
    return pages


def apply_verbatim_rail(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Create a vision research rail without retaining source text in telemetry."""
    started = time.perf_counter()
    transformed = [dict(message) for message in messages]
    for message in transformed:
        if str(message.get("role") or "") != "user":
            continue
        source = message.get("content")
        if (
            not isinstance(source, str)
            or len(source) < _MIN_SOURCE_CHARS
            or not source.isascii()
        ):
            continue
        source_lines = source.splitlines()
        exact_lines = [
            line
            for line in source_lines
            if _CONSTRAINT_LINE.search(line)
            or any(re.search(pattern, line, flags=re.IGNORECASE) for pattern in _ATOM_PATTERNS)
        ]
        # The image channel keeps the full source order. Exact lines are duplicated in text
        # so the model never has to infer a path, command, constraint, or literal from pixels.
        dense_lines = source_lines
        if len("\n".join(dense_lines)) < _MIN_SOURCE_CHARS // 2:
            continue
        pages = _render_pages(dense_lines)
        if not pages:
            continue
        atoms = extract_verbatim_atoms(source)
        source_digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
        exact_rail = "\n".join(exact_lines)
        atom_rail = "\n".join(
            f"{atom['start']}:{atom['end']}:{atom['text']}" for atom in atoms
        )
        instruction = (
            "Byte verbatim rail. Read every attached page as ordered source text. "
            "The exact rail is authoritative for lexical values. "
            f"Source SHA-256: {source_digest}.\n"
            "[Byte exact lines]\n"
            f"{exact_rail}\n"
            "[Byte exact atoms: start:end:value]\n"
            f"{atom_rail}"
        )
        message["content"] = [
            {"type": "text", "text": instruction},
            *[
                {"type": "image_url", "image_url": {"url": page}}
                for page in pages
            ],
        ]
        before_bytes = len(source.encode("utf-8"))
        after_text_bytes = len(instruction.encode("utf-8"))
        return transformed, {
            "status": "applied",
            "source_sha256": source_digest,
            "verbatim_atom_count": len(atoms),
            "exact_line_count": len(exact_lines),
            "dense_line_count": len(dense_lines),
            "dense_pages": len(pages),
            "source_text_bytes": before_bytes,
            "exact_rail_bytes": after_text_bytes,
            "diagnostic_text_bytes_removed": max(0, before_bytes - after_text_bytes),
            "verbatim_failures": 0,
            "overhead_ms": (time.perf_counter() - started) * 1000.0,
        }
    return transformed, {
        "status": "no_safe_opportunity",
        "reason": "no_certified_low_risk_bulk_region",
        "verbatim_atom_count": 0,
        "dense_pages": 0,
        "verbatim_failures": 0,
        "overhead_ms": (time.perf_counter() - started) * 1000.0,
    }
