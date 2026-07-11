from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps" / "api"))

from byte_api.brand import scan_brand

SKIP_DIRS = {
    ".git",
    ".next",
    ".pytest_cache",
    ".mypy_cache",
    ".runtime",
    ".tools",
    ".venv",
    "build",
    "dist",
    "legal",
    "node_modules",
    "out",
    "temp",
    "tmp",
    "worktrees",
}
SKIP_SUFFIXES = {
    ".db",
    ".exe",
    ".exe~",
    ".ico",
    ".jpg",
    ".jpeg",
    ".log",
    ".mod",
    ".png",
    ".pyc",
    ".sqlite",
    ".sqlite3",
    ".sum",
    ".webp",
}
SKIP_FILENAMES = {
    "coverage.json",
    "package-lock.json",
    "tsconfig.tsbuildinfo",
    "oclif.manifest.json",
    # Generated CI metric artifacts: they list internal function identifiers (protocol-adapter
    # ingress names) by necessity and are not shipped product surface.
    "quality_baseline.json",
    "coverage_baseline.json",
}
SKIP_PREFIXES = {
    "apps/api/alembic",
    "engines/byte-gateway/internal/private_runtime",
}
PRODUCT_SURFACE_PREFIXES = {
    ".env.example",
    "package.json",
    "README.md",
    "apps/api/byte_api",
    "apps/api/byte_sandbox",
    "apps/api/tests",
    "apps/web",
    "scripts",
    "engines/byte-gateway",
}


def _term(*parts: str) -> str:
    return "".join(parts)


NATIVE_PROVIDER_BLOCKED_TERMS = {
    _term("a", "w", "q"),
    _term("byte ", "engine ", "loading"),
    _term("ea", "gle"),
    _term("engine ", "artifact"),
    _term("g", "p", "u"),
    _term("hard", "ware"),
    _term("local ", "runtime"),
    _term("local ", "fallback"),
    _term("local ", "code ", "runtime"),
    _term("byte", "-", "local"),
    _term("byte", "_", "paged"),
    _term("byte ", "paged"),
    _term("byte", "-", "paged"),
    _term("memory", "_", "utilization"),
    _term("cpu", "_", "offload"),
    _term("swap", "_", "space"),
    _term("model ", "path"),
    _term("model", "-path"),
    _term("offline ", "byte ", "engine"),
    _term("sg", "lang"),
    _term("source ", "dir"),
    _term("source", "-dir"),
    _term("v", "l", "l", "m"),
    _term("p", "i", "s", "t", "o", "n"),
    _term("r", "t", "k"),
    _term("byte", "_", "attention"),
    _term("byte", "_", "quantizer"),
    _term("byte", "_", "speculator"),
    _term("byte ", "attention"),
    _term("byte ", "quantizer"),
    _term("byte ", "speculator"),
    _term("byte ", "re", "search"),
    _term("re", "search ", "artifact"),
    _term("re", "search", "-", "to", "-", "code"),
    _term("/api/v1/", "attention"),
    _term("/api/v1/", "quantizer"),
    _term("/api/v1/", "speculator"),
    _term("w4", "a16"),
}


def configured_terms() -> list[str]:
    raw = os.getenv("BYTE_BRAND_DENYLIST", "")
    local_file = ROOT / ".byte-brand-denylist"
    if local_file.exists():
        raw = raw + "," + local_file.read_text(encoding="utf-8")
    return sorted({term.strip().lower() for term in raw.replace("\n", ",").split(",") if term.strip()})


def should_skip(path: Path) -> bool:
    relative = path.relative_to(ROOT)
    rel = relative.as_posix()
    if any(rel == prefix or rel.startswith(f"{prefix}/") for prefix in SKIP_PREFIXES):
        return True
    if any(part in SKIP_DIRS for part in relative.parts):
        return True
    if path.name in SKIP_FILENAMES:
        return True
    return path.suffix.lower() in SKIP_SUFFIXES


def is_product_surface(path: Path) -> bool:
    rel = path.relative_to(ROOT).as_posix()
    return any(rel == prefix or rel.startswith(f"{prefix}/") for prefix in PRODUCT_SURFACE_PREFIXES)


def native_provider_failures() -> list[str]:
    failures: list[str] = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or should_skip(path) or not is_product_surface(path):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        lowered = text.lower()
        hits = [term for term in sorted(NATIVE_PROVIDER_BLOCKED_TERMS) if term in lowered]
        if hits:
            failures.append(f"{path.relative_to(ROOT)}: {', '.join(hits)}")
    return failures


def main() -> int:
    default_result = scan_brand(ROOT)
    if not default_result["ok"]:
        print("BYTE_BRAND_SCAN_FAILED")
        for finding in default_result["findings"]:
            print(f"{finding['path']}:{finding['line']}")
        return 1

    native_failures = native_provider_failures()
    if native_failures:
        print("BYTE_NATIVE_PROVIDER_SCAN_FAILED")
        for failure in native_failures:
            print(failure)
        return 1

    terms = configured_terms()
    if not terms:
        print("BYTE_BRAND_SCAN_PASSED")
        return 0

    failures: list[str] = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or should_skip(path):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        lowered = text.lower()
        hits = [term for term in terms if term in lowered]
        if hits:
            failures.append(f"{path.relative_to(ROOT)}: {', '.join(hits)}")

    if failures:
        print("BYTE_BRAND_SCAN_FAILED")
        for failure in failures:
            print(failure)
        return 1

    print("BYTE_BRAND_SCAN_PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
