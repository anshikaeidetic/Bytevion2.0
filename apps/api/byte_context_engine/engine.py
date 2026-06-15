"""Byte Context Engine: deterministic tool-result crushing, transcript trim planning, turn deltas, and crush economics."""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

# One marker shape for crush stubs AND the byte_recall tool description; toolspace imports these so
# the format can never drift (a drift makes a crushed body unrecallable).
HANDLE_MARKER_PREFIX = "[byte-archived:"
HANDLE_MARKER = "[byte-archived:{handle}]"
HANDLE_LINE = HANDLE_MARKER + " full content via byte_recall"

# Hard floor below which crushing a body can never net out; the working floor is adaptive off the
# per-turn budget (small realistic tool results must still qualify).
_MIN_CRUSH_TOKENS = 120
_MIN_CRUSH_TOKENS_FLOOR = 80
_DEFAULT_BUDGET_TOKENS = 600
_TIGHTEN_STEPS = (5, 3, 1)
_SINK_KEEP = 2
_RECENT_KEEP = 6
_SCHEMA_KEY_CAP = 12
_NUMERIC_FIELD_CAP = 8
_MAX_JSON_DEPTH = 3
_NEAR_IDENTICAL_PREFIX = 24
_RUN_COLLAPSE_THRESHOLD = 3
_CODE_LINE_SHARE = 0.4
_LOG_LINE_SHARE = 0.3

_SALIENT_RE = re.compile(r'(?i)(?:error|fail|exception|denied|timeout|status"?\s*[:=]\s*"?+(?!ok|200|pass))')
_LOG_KEEP_RE = re.compile(r"(?i)(?:error|warn|fail|exception|traceback|fatal|panic|exit code [1-9])")
_LOG_LINE_RE = re.compile(
    r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}"
    r"|\b\d{2}:\d{2}:\d{2}\b"
    r"|\[(?:DEBUG|INFO|WARN|WARNING|ERROR|TRACE|FATAL|CRITICAL)\]"
    r"|\b(?:DEBUG|INFO|WARNING|ERROR|TRACE|FATAL|CRITICAL|PANIC)\b"
    r"|\b(?:PASSED|FAILED|SKIPPED|XFAIL|XPASS)\b"
)
_CODE_DECL_RE = re.compile(r"(?:async\s+def|def|class|function|import|from\s+\S+\s+import|@\w+)\b")
# Body lines (assignments, calls, control flow) so real code -- mostly bodies, not declarations --
# clears the code-share threshold instead of misclassifying as prose and skipping compression.
_CODE_BODY_RE = re.compile(
    r"^(?:return|if|elif|else|for|while|try|except|finally|with|raise|yield|await|switch|case|break|continue|throw|const|let|var|public|private)\b"
    r"|[;{}]\s*$"
    r"|^[\w.\[\]\"']+\s*[-+*/|&^]?=[^=]"
    r"|\b\w+\s*\([^)]*\)\s*[:;{]?\s*$"
)
_NONPY_DECL_RE = re.compile(
    r"(?:(?:export|public|private|protected|static|abstract|default|async|pub|unsafe)\s+)*"
    r"(?:function|class|struct|impl|interface|enum|trait|type|fn|func|def|const|let|var|module|namespace|package|import|from|use|#include)\b"
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class CrushResult:
    status: str
    kind: str
    text: str
    original_tokens: int
    crushed_tokens: int
    handle_line: str


@dataclass(frozen=True)
class TrimResult:
    status: str
    keep_indexes: tuple[int, ...]
    dropped_indexes: tuple[int, ...]
    sink_count: int
    recent_count: int
    salient_indexes: tuple[int, ...]


@dataclass(frozen=True)
class DeltaResult:
    status: str
    shared_prefix_len: int
    delta: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class CrushDecision:
    worth_it: bool
    saved_residual_tokens: float
    cache_break_penalty_tokens: float


def _approx_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4) if text else 0


def _resolve_counter(count_tokens: Callable[[str], int] | None) -> Callable[[str], int]:
    if not callable(count_tokens):
        return _approx_tokens

    def _counter(text: str) -> int:
        try:
            value = int(count_tokens(text))
        except Exception:
            return _approx_tokens(text)
        return value if value >= 0 else _approx_tokens(text)

    return _counter


def _safe_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _message_text(message: Any) -> str:
    if not isinstance(message, dict):
        return str(message or "")
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(item.get("text") or "") for item in content if isinstance(item, dict))
    return str(content or "")


def _dumps(value: Any) -> str:
    try:
        return json.dumps(value, separators=(",", ":"), ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(value)


def _parse_json_payload(text: str) -> Any:
    stripped = text.strip()
    if stripped[:1] in "{[":
        try:
            value = json.loads(stripped)
        except (TypeError, ValueError):
            value = None
        if isinstance(value, dict | list):
            return value
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) < 2:
        return None
    rows: list[Any] = []
    for line in lines:
        if line.strip()[:1] not in "{[":
            return None
        try:
            parsed = json.loads(line)
        except (TypeError, ValueError):
            return None
        if not isinstance(parsed, dict | list):
            return None
        rows.append(parsed)
    return rows


def _is_code_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if stripped[0] in "}{" or stripped.endswith(("{", "}", "};")):
        return True
    return bool(_CODE_DECL_RE.match(stripped)) or bool(_CODE_BODY_RE.search(stripped))


def _detect_kind(text: str) -> tuple[str, Any]:
    parsed = _parse_json_payload(text)
    if parsed is not None:
        return "json", parsed
    lines = [line for line in text.splitlines() if line.strip()]
    if lines:
        code_hits = sum(1 for line in lines if _is_code_line(line))
        if code_hits / len(lines) > _CODE_LINE_SHARE:
            return "code", None
        log_hits = sum(1 for line in lines if _LOG_LINE_RE.search(line))
        if log_hits / len(lines) > _LOG_LINE_SHARE:
            return "log", None
    return "text", None


def _type_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, list):
        return "list"
    if isinstance(value, dict):
        return "dict"
    return type(value).__name__


def _schema_of(rows: list[Any]) -> dict[str, str]:
    schema: dict[str, str] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        for key, value in row.items():
            name = str(key)
            if schema.get(name, "null") == "null":
                schema[name] = _type_name(value)
    return schema


def _numeric_stats(rows: list[Any], schema: dict[str, str]) -> list[str]:
    stats: list[str] = []
    for key in schema:
        if len(stats) >= _NUMERIC_FIELD_CAP:
            break
        numbers = [
            row.get(key)
            for row in rows
            if isinstance(row, dict) and isinstance(row.get(key), int | float) and not isinstance(row.get(key), bool)
        ]
        if numbers:
            stats.append(f"{key}={min(numbers)}..{max(numbers)}")
    return stats


def _elide_value(value: Any, depth: int, keep: int) -> Any:
    if isinstance(value, dict):
        if depth >= _MAX_JSON_DEPTH:
            return f"{{...{len(value)} keys}}"
        return {str(key): _elide_value(item, depth + 1, keep) for key, item in value.items()}
    if isinstance(value, list):
        if depth >= _MAX_JSON_DEPTH:
            return f"[...{len(value)} items]"
        if len(value) > keep + 1:
            head = [_elide_value(item, depth + 1, keep) for item in value[:keep]]
            return [*head, f"...{len(value) - keep} more"]
        return [_elide_value(item, depth + 1, keep) for item in value]
    return value


def _crush_rows(rows: list[Any], keep: int) -> str:
    total = len(rows)
    serialized = [_dumps(row) for row in rows]
    lines: list[str] = []
    if all(isinstance(row, dict) for row in rows):
        schema = _schema_of(rows)
        shown = list(schema.items())[:_SCHEMA_KEY_CAP]
        body = ",".join(f"{key}:{kind}" for key, kind in shown)
        if len(schema) > _SCHEMA_KEY_CAP:
            body += ",..."
        lines.append(f"json rows={total} schema={{{body}}}")
        stats = _numeric_stats(rows, schema)
        if stats:
            lines.append("stats " + " ".join(stats))
    else:
        lines.append(f"json rows={total}")
    chosen = set(range(min(keep, total))) | {total - 1}
    chosen.update(index for index, row_text in enumerate(serialized) if _SALIENT_RE.search(row_text))
    previous = -1
    for index in sorted(chosen):
        if index > previous + 1:
            lines.append(f"... ({index - previous - 1} rows elided)")
        lines.append(_dumps(_elide_value(rows[index], 0, keep)))
        previous = index
    return "\n".join(lines)


def _crush_json(parsed: Any, keep: int) -> str:
    if isinstance(parsed, list) and parsed:
        return _crush_rows(parsed, keep)
    if isinstance(parsed, dict):
        return f"json object keys={len(parsed)}\n" + _dumps(_elide_value(parsed, 0, keep))
    return ""


def _collapse_runs(lines: list[str]) -> list[str]:
    collapsed: list[str] = []
    index = 0
    total = len(lines)
    while index < total:
        prefix = lines[index][:_NEAR_IDENTICAL_PREFIX]
        end = index
        while end < total and lines[end][:_NEAR_IDENTICAL_PREFIX] == prefix:
            end += 1
        run = end - index
        if run > _RUN_COLLAPSE_THRESHOLD:
            collapsed.append(f"{lines[index]} (x{run})")
        else:
            collapsed.extend(lines[index:end])
        index = end
    return collapsed


def _crush_log(text: str, keep: int) -> str:
    lines = _collapse_runs(text.splitlines())
    total = len(lines)
    window = keep * 2
    context = max(0, (keep - 1) // 2)
    chosen = set(range(min(window, total))) | set(range(max(0, total - window), total))
    for index, line in enumerate(lines):
        if _LOG_KEEP_RE.search(line):
            chosen.update(range(max(0, index - context), min(total, index + context + 1)))
    out: list[str] = []
    previous = -1
    for index in sorted(chosen):
        if index > previous + 1:
            out.append(f"... ({index - previous - 1} lines elided)")
        out.append(lines[index])
        previous = index
    return "\n".join(out)


def _first_doc_line(node: Any) -> str:
    try:
        doc = ast.get_docstring(node)
    except (TypeError, ValueError):
        doc = None
    return doc.splitlines()[0].strip() if doc else ""


def _def_skeleton(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef, indent: int, keep: int) -> list[str]:
    pad = "    " * indent
    out: list[str] = []
    if keep >= 3:
        out.extend(f"{pad}@{ast.unparse(item)}" for item in node.decorator_list)
    if isinstance(node, ast.ClassDef):
        bases = ", ".join(ast.unparse(base) for base in node.bases)
        out.append(f"{pad}class {node.name}({bases}):" if bases else f"{pad}class {node.name}:")
        doc = _first_doc_line(node) if keep >= 5 else ""
        if doc:
            out.append(f'{pad}    """{doc}"""')
        children = [child for child in node.body if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)]
        if children:
            for child in children:
                out.extend(_def_skeleton(child, indent + 1, keep))
        else:
            out.append(f"{pad}    ...")
        return out
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    signature = f"{pad}{prefix} {node.name}({ast.unparse(node.args)})"
    if node.returns is not None:
        signature += f" -> {ast.unparse(node.returns)}"
    out.append(signature + ":")
    doc = _first_doc_line(node) if keep >= 5 else ""
    if doc:
        out.append(f'{pad}    """{doc}"""')
    out.append(f"{pad}    ...")
    return out


def _python_skeleton(text: str, keep: int) -> str:
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return ""
    lines: list[str] = []
    doc = _first_doc_line(tree)
    if doc:
        lines.append(f'"""{doc}"""')
    for node in tree.body:
        if isinstance(node, ast.Import | ast.ImportFrom):
            lines.append(ast.unparse(node))
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            lines.extend(_def_skeleton(node, 0, keep))
    return "\n".join(lines)


def _brace_skeleton(text: str, keep: int) -> str:
    max_width = 4 if keep >= 3 else 0
    out: list[str] = []
    elided = False
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        leading = line[: len(line) - len(line.lstrip())]
        width = len(leading.expandtabs(4))
        declares = bool(_NONPY_DECL_RE.match(stripped))
        braces = stripped[0] in "}{" or stripped.endswith("{")
        if width <= max_width and (declares or braces):
            out.append(line)
            elided = False
        elif not elided:
            out.append("  ...")
            elided = True
    return "\n".join(out)


def _crush_code(text: str, keep: int) -> str:
    skeleton = _python_skeleton(text, keep)
    return skeleton if skeleton.strip() else _brace_skeleton(text, keep)


def _crush_text_kind(text: str, keep: int) -> str:
    # Line-based head/tail/salient digest. Operates on LINES, not sentences, so it compresses
    # any large body -- source files, config, freeform tool output -- not just prose with
    # sentence delimiters (code has almost none, which made the old sentence split keep the whole
    # body and pass through). The elided middle is recall-backed via byte_recall.
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    head_n = max(keep, 3)
    if len(lines) > head_n * 2 + 1:
        head = lines[:head_n]
        tail = lines[-head_n:]
        seen = set(head) | set(tail)
        salient = [line.strip() for line in lines[head_n : len(lines) - head_n] if line.strip() not in seen and _SALIENT_RE.search(line)]
        elided = len(lines) - len(head) - len(tail) - len(salient)
        parts = list(head)
        if salient:
            parts.append("...")
            parts.extend(salient)
        parts.append(f"... ({elided} lines elided)")
        parts.extend(tail)
        return "\n".join(parts)
    # Few lines: fall back to the sentence-level head/tail (short prose blocks).
    sentences = [chunk.strip() for chunk in _SENTENCE_SPLIT_RE.split(text) if chunk.strip()]
    head = sentences[:keep]
    tail = sentences[-keep:] if len(sentences) > keep * 2 else []
    seen = set(head) | set(tail)
    salient = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped and stripped not in seen and _SALIENT_RE.search(stripped):
            salient.append(stripped)
            seen.add(stripped)
    parts = list(head)
    if salient:
        parts.append("...")
        parts.extend(salient)
    if tail:
        parts.append("...")
        parts.extend(tail)
    return "\n".join(parts)


def _crush_by_kind(text: str, kind: str, parsed: Any, keep: int) -> str:
    if kind == "json":
        return _crush_json(parsed, keep)
    if kind == "code":
        return _crush_code(text, keep)
    if kind == "log":
        return _crush_log(text, keep)
    return _crush_text_kind(text, keep)


def _passthrough(text: Any, kind: str, tokens: int) -> CrushResult:
    return CrushResult(status="passthrough", kind=kind, text=text, original_tokens=tokens, crushed_tokens=tokens, handle_line="")


def _adaptive_min_crush(budget_tokens: int, min_tokens: int | None) -> int:
    if min_tokens is not None:
        try:
            return max(_MIN_CRUSH_TOKENS_FLOOR, int(min_tokens))
        except (TypeError, ValueError):
            return _MIN_CRUSH_TOKENS
    try:
        budget = int(budget_tokens)
    except (TypeError, ValueError):
        budget = _DEFAULT_BUDGET_TOKENS
    # Floor scales with the per-turn budget; a body only needs to clear the budget to be worth crushing.
    return max(_MIN_CRUSH_TOKENS_FLOOR, min(_MIN_CRUSH_TOKENS, budget // 4))


def _crush_payload(
    text: str, budget_tokens: int, count_tokens: Callable[[str], int] | None, min_tokens: int | None = None
) -> CrushResult:
    if not isinstance(text, str) or not text.strip():
        return _passthrough(text, "text", _approx_tokens(text if isinstance(text, str) else ""))
    counter = _resolve_counter(count_tokens)
    original_tokens = counter(text)
    kind, parsed = _detect_kind(text)
    if original_tokens < _adaptive_min_crush(budget_tokens, min_tokens):
        return _passthrough(text, kind, original_tokens)
    try:
        budget = int(budget_tokens)
    except (TypeError, ValueError):
        budget = _DEFAULT_BUDGET_TOKENS
    if budget <= 0:
        budget = _DEFAULT_BUDGET_TOKENS
    crushed = ""
    for keep in _TIGHTEN_STEPS:
        candidate = _crush_by_kind(text, kind, parsed, keep)
        if not candidate.strip():
            break
        crushed = candidate
        if counter(candidate) <= budget:
            break
    if not crushed:
        return _passthrough(text, kind, original_tokens)
    crushed_tokens = counter(crushed)
    if crushed_tokens >= original_tokens:
        return _passthrough(text, kind, original_tokens)
    return CrushResult(status="crushed", kind=kind, text=crushed, original_tokens=original_tokens, crushed_tokens=crushed_tokens, handle_line=HANDLE_LINE)


def crush_payload(
    text: str,
    *,
    budget_tokens: int = 600,
    count_tokens: Callable[[str], int] | None = None,
    min_tokens: int | None = None,
) -> CrushResult:
    try:
        return _crush_payload(text, budget_tokens, count_tokens, min_tokens)
    except Exception:
        tokens = _approx_tokens(text) if isinstance(text, str) else 0
        return _passthrough(text, "text", tokens)


def crush_messages(
    messages: list[dict[str, Any]],
    *,
    budget_tokens: int = 600,
    count_tokens: Callable[[str], int] | None = None,
    min_tokens: int | None = None,
) -> list[CrushResult]:
    """Crush each tool-result body with one consistent provider counter; non-tool messages pass through."""
    out: list[CrushResult] = []
    for message in messages if isinstance(messages, list) else []:
        text = _message_text(message)
        if isinstance(message, dict) and str(message.get("role") or "") == "tool" and text.strip():
            out.append(crush_payload(text, budget_tokens=budget_tokens, count_tokens=count_tokens, min_tokens=min_tokens))
        else:
            out.append(_passthrough(text, "text", _resolve_counter(count_tokens)(text)))
    return out


def _tool_units(items: list[Any]) -> list[tuple[int, ...]]:
    units: list[tuple[int, ...]] = []
    index = 0
    total = len(items)
    while index < total:
        item = items[index]
        if isinstance(item, dict) and str(item.get("role") or "") == "assistant" and item.get("tool_calls"):
            end = index + 1
            while end < total and isinstance(items[end], dict) and str(items[end].get("role") or "") == "tool":
                end += 1
            units.append(tuple(range(index, end)))
            index = end
        else:
            units.append((index,))
            index += 1
    return units


def trim_history(messages: list[dict[str, Any]], *, window_tokens: int, count_tokens: Callable[[str], int] | None = None) -> TrimResult:
    items = messages if isinstance(messages, list) else []
    total_messages = len(items)
    counter = _resolve_counter(count_tokens)
    sink_count = min(_SINK_KEEP, total_messages)
    recent_count = min(_RECENT_KEEP, total_messages - sink_count)
    recent_start = total_messages - recent_count
    salient = tuple(index for index in range(sink_count, recent_start) if _SALIENT_RE.search(_message_text(items[index])))
    try:
        window = int(window_tokens)
    except (TypeError, ValueError):
        window = 0
    total_tokens = 0
    for item in items:
        try:
            total_tokens += counter(_message_text(item))
        except Exception:
            total_tokens += 0
    if total_messages == 0 or total_tokens <= window:
        return TrimResult(
            status="passthrough",
            keep_indexes=tuple(range(total_messages)),
            dropped_indexes=(),
            sink_count=sink_count,
            recent_count=recent_count,
            salient_indexes=salient,
        )
    kept = set(range(sink_count)) | set(salient) | set(range(recent_start, total_messages))
    # Keep whole tool-call units together: an assistant that declares tool_calls and its
    # contiguous tool results are indivisible, so a salient/recent member protects the unit and
    # a dropped unit takes all its members — neither side is ever left orphaned for the provider.
    for unit in _tool_units(items):
        if kept.intersection(unit):
            kept.update(unit)
    keep_indexes = tuple(sorted(kept))
    dropped_indexes = tuple(index for index in range(total_messages) if index not in kept)
    return TrimResult(
        status="planned",
        keep_indexes=keep_indexes,
        dropped_indexes=dropped_indexes,
        sink_count=sink_count,
        recent_count=recent_count,
        salient_indexes=salient,
    )


def _same_message(old: Any, new: Any) -> bool:
    if isinstance(old, dict) and isinstance(new, dict):
        return str(old.get("role") or "") == str(new.get("role") or "") and old.get("content") == new.get("content")
    return bool(old == new)


def delta_turns(previous: list[dict[str, Any]], current: list[dict[str, Any]]) -> DeltaResult:
    prior = previous if isinstance(previous, list) else []
    latest = current if isinstance(current, list) else []
    if not prior:
        return DeltaResult(status="fresh", shared_prefix_len=0, delta=())
    limit = min(len(prior), len(latest))
    shared = 0
    while shared < limit and _same_message(prior[shared], latest[shared]):
        shared += 1
    if shared == len(prior) and len(latest) >= len(prior):
        return DeltaResult(status="extends", shared_prefix_len=shared, delta=tuple(latest[shared:]))
    return DeltaResult(status="diverges", shared_prefix_len=shared, delta=())


def crush_decision(original_tokens: int, crushed_tokens: int, *, cached_ratio: float, prefix_cached_tokens: int) -> CrushDecision:
    original = _safe_float(original_tokens)
    crushed = _safe_float(crushed_tokens)
    prefix = max(0.0, _safe_float(prefix_cached_tokens))
    ratio = min(1.0, max(0.0, _safe_float(cached_ratio)))
    saved_per_token = 1.0 if prefix <= 0.0 else ratio
    saved = max(0.0, original - crushed) * saved_per_token
    penalty = prefix * (1.0 - ratio)
    return CrushDecision(worth_it=saved > penalty, saved_residual_tokens=saved, cache_break_penalty_tokens=penalty)
