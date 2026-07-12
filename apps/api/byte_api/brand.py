from __future__ import annotations

import os
from pathlib import Path
from typing import Any

_SKIP_DIRS = {
    ".git",
    ".next",
    ".pytest-tmp",
    ".pytest_cache",
    ".ruff_cache",
    ".runtime",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "node_modules",
    "out",
    "temp",
    "tmp",
}
_SKIP_SUFFIXES = {
    ".db",
    ".dll",
    ".exe",
    ".gif",
    ".gz",
    ".ico",
    ".jpeg",
    ".jpg",
    ".log",
    ".pack",
    ".png",
    ".pyc",
    ".sqlite",
    ".sqlite3",
    ".webp",
}
_SKIP_FILES = {
    ".byte-brand-denylist",
    "coverage.json",
    "coverage_baseline.json",
    "package-lock.json",
    "quality_baseline.json",
    "tsconfig.tsbuildinfo",
}
_CODE_SUFFIXES = {".go", ".js", ".jsx", ".py", ".ts", ".tsx"}
_DEFAULT_TERM_CODES = (
    (99, 111, 100, 101, 120),
    (99, 108, 97, 117, 100, 101),
    (99, 104, 97, 116, 103, 112, 116),
    (111, 112, 101, 110, 97, 105),
    (97, 110, 116, 104, 114, 111, 112, 105, 99),
    (103, 111, 111, 103, 108, 101, 32, 100, 101, 101, 112, 109, 105, 110, 100),
    (109, 101, 116, 97, 32, 97, 105),
    (120, 97, 105),
)


def _default_terms() -> set[str]:
    return {"".join(chr(code) for code in codes) for codes in _DEFAULT_TERM_CODES}


def _configured_terms(root: Path) -> set[str]:
    raw = os.getenv("BYTE_BRAND_DENYLIST", "")
    local = root / ".byte-brand-denylist"
    if local.exists():
        raw = f"{raw},{local.read_text(encoding='utf-8')}"
    return {term.strip().lower() for term in raw.replace("\n", ",").split(",") if term.strip()}


def _should_scan(path: Path, root: Path) -> bool:
    relative = path.relative_to(root)
    if not path.is_file() or any(part in _SKIP_DIRS for part in relative.parts):
        return False
    if path.name in _SKIP_FILES or path.suffix.lower() in _SKIP_SUFFIXES:
        return False
    if relative.parts[:2] == ("apps", "api") and path.suffix.lower() in _CODE_SUFFIXES:
        return False
    return not (relative.parts[:1] == ("engines",) and path.suffix.lower() in _CODE_SUFFIXES)


def scan_brand(root: str | Path) -> dict[str, Any]:
    root_path = Path(root).resolve()
    terms = sorted(_default_terms() | _configured_terms(root_path))
    findings: list[dict[str, Any]] = []
    for path in root_path.rglob("*"):
        if not _should_scan(path, root_path):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        lowered = text.lower()
        for term in terms:
            position = lowered.find(term)
            if position < 0:
                continue
            findings.append(
                {
                    "path": path.relative_to(root_path).as_posix(),
                    "line": lowered[:position].count("\n") + 1,
                    "term": term,
                }
            )
    return {"ok": not findings, "findings": findings, "checked_terms": len(terms)}
