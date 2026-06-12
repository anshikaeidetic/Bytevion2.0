"""Byte structure-aware segmenter — partition text into typed spans so compression only ever
touches natural-language prose. Code fences, inline code, JSON/array blocks, markdown tables,
URLs and gateway-injected attachment blocks ("[Attached file: ...]") are marked protected and
re-emitted byte-for-byte at their original position; only the prose gaps between them are
compressible.

The partition is exact: ``"".join(span.text for span in segment(t)) == t`` for any input, so
recomposing after compressing the prose spans can never reorder or corrupt structured content
(the old single-line ``" ".join`` collapse is gone). Pure-Python, no dependencies.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

# Protected inline patterns, matched greedily-but-minimally and never compressed. Fenced code is
# matched first (it may legally contain backticks/URLs). Order here is the merge priority.
_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_URL_RE = re.compile(r"https?://\S+")

# Gateway-injected document blocks (A7). The attachment expander splices distilled or full
# document text into the last user message under a "[Attached file: ...]" header, with an
# optional "[Other sections in ... not shown: ...]" trailer listing what was omitted. That
# text already went through Byte's question-conditioned distillation -- pruning inside it
# silently deletes answer-bearing content the verifier can never recover ("1.5 weeks" ->
# "in 1.5"). The whole block is re-emitted VERBATIM.
_ATTACHMENT_HEADER_RE = re.compile(r"^\[Attached file: [^\n]*\][ \t]*$", re.MULTILINE)
_ATTACHMENT_TRAILER_RE = re.compile(r"^\[Other sections in [^\n]*\][ \t]*$", re.MULTILINE)

# A line is "structured" (protect it) when it looks like JSON, a markdown table row, an indented
# code line, or a bare key:value — i.e. content where dropping or reflowing a line changes meaning.
# P2-3 (D11) widened: numbered-list steps (dropping one breaks the sequence) and pipe-less
# column-aligned table rows (two+ multi-space column gaps) are structure too.
_STRUCTURED_LINE_RE = re.compile(
    r"""^\s*(
        [{}\[\]]                       # JSON / array braces
        | \|.*\|                       # markdown table row
        | [-*+]\s+\S.*[:{\[]\s*$       # list item introducing a structure
        | "?[\w.\-]+"?\s*[:=]\s*\S     # key: value  /  key = value
        | (\#{1,6})\s                  # markdown heading
        | \d+[.)]\s+\S                 # numbered list step
        | \S.*\S[ ]{2,}\S.*\S[ ]{2,}\S # pipe-less column-aligned table row
    )""",
    re.VERBOSE,
)
# P2-3 (D11): 2-3 space indents are code/structure in the wild too (YAML nesting,
# 2-space-indented snippets); the old 4-space floor reflowed them as prose.
_INDENT_CODE_RE = re.compile(r"^(\t| {2,})\S")


@dataclass(slots=True)
class Span:
    kind: str        # "nl" (prose, compressible) | "code" | "json" | "url" | "structured" | "attachment"
    text: str
    protected: bool  # True => re-emit verbatim, never compress


def _attachment_ranges(text: str) -> list[tuple[int, int, str]]:
    """One protected range per injected document block: from its "[Attached file:" header
    through its "[Other sections in ...]" trailer when present, else to the next injected
    header, else to the end of the text (the block is the message's tail in that case --
    conservative: the user's question, spliced after the block, stays verbatim too)."""
    headers = list(_ATTACHMENT_HEADER_RE.finditer(text))
    ranges: list[tuple[int, int, str]] = []
    for index, header in enumerate(headers):
        boundary = headers[index + 1].start() if index + 1 < len(headers) else len(text)
        trailer = _ATTACHMENT_TRAILER_RE.search(text, header.end(), boundary)
        ranges.append((header.start(), trailer.end() if trailer else boundary, "attachment"))
    return ranges


def _protected_ranges(text: str) -> list[tuple[int, int, str]]:
    # Attachment blocks first: they may legally CONTAIN fences/URLs/tables, and the
    # overlap merge below keeps the earliest/outermost range.
    ranges: list[tuple[int, int, str]] = _attachment_ranges(text)
    for rx, kind in ((_FENCE_RE, "code"), (_INLINE_CODE_RE, "code"), (_URL_RE, "url")):
        for m in rx.finditer(text):
            ranges.append((m.start(), m.end(), kind))
    ranges.sort()
    # Merge overlaps (e.g. a URL inside a fenced block) keeping the earliest/outermost.
    merged: list[tuple[int, int, str]] = []
    for start, end, kind in ranges:
        if merged and start < merged[-1][1]:
            if end > merged[-1][1]:
                merged[-1] = (merged[-1][0], end, merged[-1][2])
            continue
        merged.append((start, end, kind))
    return merged


def _split_prose(text: str) -> list[Span]:
    """Split a non-fenced/non-code stretch into prose spans and protected structured spans,
    preserving every character (blank lines and newlines included)."""
    if not text:
        return []
    spans: list[Span] = []
    # Keep newlines so concatenation is exact: tokens alternate line, separator, line, ...
    parts = re.split(r"(\n)", text)
    buf: list[str] = []
    buf_structured: bool | None = None

    def flush() -> None:
        nonlocal buf, buf_structured
        if not buf:
            return
        chunk = "".join(buf)
        if buf_structured:
            spans.append(Span(kind="structured", text=chunk, protected=True))
        else:
            spans.append(Span(kind="nl", text=chunk, protected=False))
        buf = []
        buf_structured = None

    for part in parts:
        if part == "\n" or part == "":
            buf.append(part)
            continue
        structured = bool(_STRUCTURED_LINE_RE.match(part) or _INDENT_CODE_RE.match(part))
        if buf_structured is not None and structured != buf_structured:
            flush()
        buf_structured = structured
        buf.append(part)
    flush()
    return spans


def segment(text: str) -> list[Span]:
    """Partition ``text`` into ordered spans. Concatenating ``span.text`` reproduces ``text``
    exactly. Only ``kind == "nl"`` spans are compressible; everything else is protected."""
    if not text:
        return []
    spans: list[Span] = []
    cursor = 0
    for start, end, kind in _protected_ranges(text):
        if start > cursor:
            spans.extend(_split_prose(text[cursor:start]))
        spans.append(Span(kind=kind, text=text[start:end], protected=True))
        cursor = end
    if cursor < len(text):
        spans.extend(_split_prose(text[cursor:]))
    return spans


def recompose(spans: list[Span], compress_fn: Callable[[str], str]) -> str:
    """Re-emit the spans in order, applying ``compress_fn`` to prose spans only. Protected spans
    pass through verbatim, so structured content and document layout are preserved."""
    out: list[str] = []
    for span in spans:
        out.append(compress_fn(span.text) if (span.kind == "nl" and not span.protected) else span.text)
    return "".join(out)


def compressible_text(spans: list[Span]) -> str:
    """The prose subset, for budgeting/estimation (how much of the prompt is even compressible)."""
    return "".join(span.text for span in spans if span.kind == "nl" and not span.protected)


__all__ = ["Span", "compressible_text", "recompose", "segment"]
