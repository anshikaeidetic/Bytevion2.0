from __future__ import annotations

import os
from pathlib import Path
from typing import Any

# .claude = agent working dir (plans/notes); both it and *.log are git-ignored local scratch, never shipped.
_SKIP_DIRS = {"node_modules", ".next", "__pycache__", ".pytest_cache", ".git", ".claude", ".runtime", ".tools", ".venv", "build", "dist", "out", "temp", "tmp", "worktrees"}
_SKIP_SUFFIXES = {".pyc", ".db", ".sqlite", ".png", ".jpg", ".jpeg", ".gif", ".ico", ".exe", ".exe~", ".dll", ".pack", ".gz", ".log", ".mod", ".sum"}
# Generated CI metric artifacts list internal function identifiers (protocol-adapter ingress names) by necessity; not shipped surface.
_SKIP_FILENAMES = {"coverage.json", "package-lock.json", "tsconfig.tsbuildinfo", "oclif.manifest.json", ".gitignore", "quality_baseline.json", "coverage_baseline.json"}
_LEGAL_ALLOWLIST = {
    "legal/THIRD_PARTY_NOTICES.md",
    "legal/ENGINE_SOURCE_MANIFEST.md",
    "legal/byte_compressor.requirements.txt",
    "docs/legal/THIRD_PARTY_NOTICES.md",
}
# Interop/security docs and the backend dependency manifest, which must name provider
# and identity SDK packages by necessity (the same rationale that keeps packages/cli/src
# on the code allowlist; the manifest pins the SDKs the advanced-provider adapters import).
_DOC_ALLOWLIST = {
    "SECURITY.md",
    "packages/cli/README.md",
    "engines/byte-gateway/README.md",
    "apps/api/requirements.txt",
}
_CODE_ALLOWLIST = {
    "apps/api",
    "apps/web/lib",
    "apps/web/app",
    "apps/web/src",
    "engines",
    "packages/cli/src",
}
_ISOLATED_PREFIXES = {
    "apps/api/alembic",
    "engines/byte-gateway/internal/private_runtime",
}
_DEFAULT_TERM_CODES = [
    [103, 112, 117],
    [99, 117, 100, 97],
    [104, 97, 114, 100, 119, 97, 114, 101],
    [108, 111, 99, 97, 108, 32, 108, 108, 109],
    [107, 101, 114, 110, 101, 108, 32, 98, 101, 110, 99, 104],
    [108, 109, 99, 97, 99, 104, 101],
    [102, 108, 97, 115, 104, 105, 110, 102, 101, 114],
    [99, 108, 97, 117, 100, 101],
    [99, 104, 97, 116, 103, 112, 116],
    [103, 112, 116],
    [103, 111, 111, 103, 108, 101],
    [103, 101, 109, 105, 110, 105],
    [108, 108, 97, 109, 97],
    [109, 105, 115, 116, 114, 97, 108],
    [103, 114, 111, 107],
    [97, 110, 116, 104, 114, 111, 112, 105, 99],
    [111, 112, 101, 110, 97, 105],
    [103, 111, 111, 103, 108, 101, 32, 100, 101, 101, 112, 109, 105, 110, 100],
    [109, 101, 116, 97, 32, 97, 105],
    [120, 97, 105],
    [100, 101, 101, 112, 115, 101, 101, 107],
    [99, 111, 104, 101, 114, 101],
    [97, 108, 105, 98, 97, 98, 97],
    [113, 119, 101, 110],
    [109, 105, 99, 114, 111, 115, 111, 102, 116],
    [108, 108, 109, 108, 105, 110, 103, 117, 97],
    [115, 103, 108, 97, 110, 103],
    [115, 103, 108, 45, 112, 114, 111, 106, 101, 99, 116],
    [118, 108, 108, 109],
    [118, 108, 108, 109, 45, 112, 114, 111, 106, 101, 99, 116],
    [112, 105, 115, 116, 111, 110],
    [101, 110, 103, 105, 110, 101, 101, 114, 45, 109, 97, 110],
    [101, 109, 107, 99],
]


def _default_terms() -> list[str]:
    return ["".join(chr(code) for code in codes) for codes in _DEFAULT_TERM_CODES]


def _terms(root: Path) -> list[str]:
    raw = os.getenv("BYTE_BRAND_DENYLIST", "")
    local_file = root / ".byte-brand-denylist"
    if local_file.exists():
        raw = raw + "," + local_file.read_text(encoding="utf-8")
    configured = {item.strip() for item in raw.replace("\n", ",").split(",") if item.strip()}
    return sorted(set(_default_terms()) | configured)


def _is_allowed(path: Path, root: Path, legal_allowlist: set[str]) -> bool:
    rel = path.relative_to(root).as_posix()
    if rel in legal_allowlist or rel in _DOC_ALLOWLIST or any(rel == prefix or rel.startswith(f"{prefix}/") for prefix in _ISOLATED_PREFIXES):
        return True
    for prefix in _CODE_ALLOWLIST:
        if rel.startswith(prefix):
            ext = path.suffix.lower()
            if ext in {".py", ".tsx", ".ts", ".js", ".jsx", ".go"}:
                return True
    return False


def _should_scan(path: Path, root: Path) -> bool:
    relative_parts = path.relative_to(root).parts
    if any(part in _SKIP_DIRS or part == ".pytest-tmp" for part in relative_parts):
        return False
    if path.name in _SKIP_FILENAMES:
        return False
    if path.suffix.lower() in _SKIP_SUFFIXES:
        return False
    return path.is_file()


def scan_brand(root: str | Path, legal_allowlist: set[str] | None = None) -> dict[str, Any]:
    root_path = Path(root).resolve()
    allowed = legal_allowlist or _LEGAL_ALLOWLIST
    findings: list[dict[str, Any]] = []
    terms = _terms(root_path)
    for path in root_path.rglob("*"):
        if not _should_scan(path, root_path) or _is_allowed(path, root_path, allowed):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        lowered = text.lower()
        for term in terms:
            needle = term.lower()
            if needle not in lowered:
                continue
            line_number = lowered[: lowered.index(needle)].count("\n") + 1
            findings.append({"path": path.relative_to(root_path).as_posix(), "line": line_number, "term": term})
    return {"ok": not findings, "findings": findings, "checked_terms": len(terms)}
