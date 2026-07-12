from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRACKED_DIRS = (
    Path("apps/api/byte_api"),
    Path("apps/web/src"),
    Path("engines/byte-gateway"),
    Path("scripts"),
)
EXCLUDED_PARTS = {
    ".git",
    ".next",
    ".pytest_cache",
    ".runtime",
    ".tools",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "node_modules",
    "out",
}
CODE_EXTENSIONS = {".go", ".js", ".mjs", ".py", ".ts", ".tsx"}
TRACKED_EXTENSIONS = CODE_EXTENSIONS | {".json", ".md"}
DEFAULT_THRESHOLDS: dict[str, Any] = {
    "python_complexity": 20,
    "duplicate_block_lines": 10,
    "file_lines": {
        ".go": 500,
        ".js": 700,
        ".json": 1200,
        ".md": 1200,
        ".mjs": 700,
        ".py": 800,
        ".ts": 700,
        ".tsx": 700,
    },
}
REQUIRED_DOCS = ("README.md",)
SUPPRESSION_PATTERNS = (
    "eslint-" + "disable",
    "ts-" + "ignore",
    "type: " + "ignore",
    "no" + "qa",
    "pragma: no " + "cover",
)
MAINTENANCE_MARKERS = ("TO" + "DO", "FIX" + "ME", "HA" + "CK", "XX" + "X")
VISIBLE_TEXT_DENYLIST = (
    "proof " + "stream",
    "proof " + "modes",
    "model " + "alias",
    "demo " + "provider",
)


class ComplexityVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.score = 1

    def visit_If(self, node: ast.If) -> Any:
        self.score += 1
        self.generic_visit(node)

    def visit_For(self, node: ast.For) -> Any:
        self.score += 1
        self.generic_visit(node)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> Any:
        self.score += 1
        self.generic_visit(node)

    def visit_While(self, node: ast.While) -> Any:
        self.score += 1
        self.generic_visit(node)

    def visit_Try(self, node: ast.Try) -> Any:
        self.score += max(1, len(node.handlers))
        self.generic_visit(node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> Any:
        self.score += 1
        self.generic_visit(node)

    def visit_BoolOp(self, node: ast.BoolOp) -> Any:
        self.score += max(0, len(node.values) - 1)
        self.generic_visit(node)

    def visit_IfExp(self, node: ast.IfExp) -> Any:
        self.score += 1
        self.generic_visit(node)

    def visit_Match(self, node: ast.Match) -> Any:
        self.score += max(1, len(node.cases))
        self.generic_visit(node)

    def visit_comprehension(self, node: ast.comprehension) -> Any:
        self.score += len(node.ifs)
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        _ = node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        _ = node


def _relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _is_excluded(path: Path, root: Path) -> bool:
    rel = _relative(path, root)
    parts = set(rel.split("/"))
    if parts & EXCLUDED_PARTS:
        return True
    return any(rel == item or rel.startswith(f"{item}/") for item in EXCLUDED_PARTS if "/" in item)


def iter_tracked_files(root: Path, tracked_dirs: Iterable[Path] = DEFAULT_TRACKED_DIRS) -> list[Path]:
    files: list[Path] = []
    for directory in tracked_dirs:
        base = root / directory
        if not base.exists():
            continue
        for path in base.rglob("*"):
            if path.is_file() and path.suffix.lower() in TRACKED_EXTENSIONS and not _is_excluded(path, root):
                files.append(path)
    for extra in (root / "README.md",):
        if extra.exists():
            files.append(extra)
    return sorted(set(files))


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="utf-8", errors="ignore")


def _line_count(text: str) -> int:
    if not text:
        return 0
    return text.count("\n") + (0 if text.endswith("\n") else 1)


def _complexity_for_function(node: ast.AST) -> int:
    visitor = ComplexityVisitor()
    for child in getattr(node, "body", ()):
        visitor.visit(child)
    return visitor.score


def python_complexity(path: Path, root: Path, threshold: int) -> dict[str, int]:
    try:
        tree = ast.parse(_read_text(path), filename=str(path))
    except SyntaxError:
        return {}
    result: dict[str, int] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            score = _complexity_for_function(node)
            if score > threshold:
                key = f"{_relative(path, root)}:{node.name}:{node.lineno}"
                result[key] = score
    return result


def _significant_lines(text: str) -> list[str]:
    lines: list[str] = []
    for raw in text.splitlines():
        line = re.sub(r"\s+", " ", raw.strip())
        if not line:
            continue
        if line.startswith(("#", "//", "/*", "*", "*/")):
            continue
        if re.match(r"^(?:from\s+\S+\s+import\s+|import\s+)", line):
            continue
        lines.append(line)
    return lines


def duplicate_blocks(files: list[Path], root: Path, block_lines: int) -> dict[str, Any]:
    blocks: dict[str, set[str]] = defaultdict(set)
    for path in files:
        if path.suffix.lower() not in CODE_EXTENSIONS:
            continue
        lines = _significant_lines(_read_text(path))
        if len(lines) < block_lines:
            continue
        rel = _relative(path, root)
        for index in range(0, len(lines) - block_lines + 1):
            block = "\n".join(lines[index : index + block_lines])
            if len(block) < 120:
                continue
            digest = hashlib.sha256(block.encode("utf-8")).hexdigest()[:16]
            blocks[digest].add(rel)
    duplicates = {key: sorted(paths) for key, paths in blocks.items() if len(paths) > 1}
    return {
        "count": len(duplicates),
        "examples": [
            {"hash": key, "files": paths}
            for key, paths in sorted(duplicates.items(), key=lambda item: (-len(item[1]), item[0]))[:20]
        ],
    }


def count_lines_matching(files: list[Path], root: Path, patterns: Iterable[str], code_only: bool = True, case_sensitive: bool = False) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    examples: list[dict[str, Any]] = []
    prepared = tuple(pattern if case_sensitive else pattern.lower() for pattern in patterns)
    for path in files:
        if code_only and path.suffix.lower() not in CODE_EXTENSIONS:
            continue
        rel = _relative(path, root)
        for number, line in enumerate(_read_text(path).splitlines(), start=1):
            searchable = line if case_sensitive else line.lower()
            matched = next((pattern for pattern in prepared if pattern in searchable), "")
            if not matched:
                continue
            counts[matched] += 1
            if len(examples) < 40:
                examples.append({"path": rel, "line": number, "pattern": matched})
    return {"count": sum(counts.values()), "by_pattern": dict(sorted(counts.items())), "examples": examples}


def docs_gaps(root: Path, required_docs: Iterable[str] = REQUIRED_DOCS) -> list[str]:
    return [path for path in required_docs if not (root / path).exists()]


def run_audit(
    root: Path = ROOT,
    *,
    tracked_dirs: Iterable[Path] = DEFAULT_TRACKED_DIRS,
    required_docs: Iterable[str] = REQUIRED_DOCS,
    thresholds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    root = root.resolve()
    thresholds = thresholds or DEFAULT_THRESHOLDS
    files = iter_tracked_files(root, tracked_dirs)
    file_lines: dict[str, int] = {}
    oversized: dict[str, int] = {}
    for path in files:
        rel = _relative(path, root)
        lines = _line_count(_read_text(path))
        file_lines[rel] = lines
        limit = int(thresholds["file_lines"].get(path.suffix.lower(), 1200))
        if lines > limit:
            oversized[rel] = lines
    complexity: dict[str, int] = {}
    for path in files:
        if path.suffix.lower() == ".py":
            complexity.update(python_complexity(path, root, int(thresholds["python_complexity"])))
    suppressions = count_lines_matching(files, root, SUPPRESSION_PATTERNS)
    maintenance = count_lines_matching(files, root, MAINTENANCE_MARKERS, case_sensitive=True)
    brand = count_lines_matching(files, root, VISIBLE_TEXT_DENYLIST, code_only=False)
    duplicates = duplicate_blocks(files, root, int(thresholds["duplicate_block_lines"]))
    gaps = docs_gaps(root, required_docs)
    metrics = {
        "file_count": len(files),
        "total_lines": sum(file_lines.values()),
        "oversized_files": dict(sorted(oversized.items(), key=lambda item: (-item[1], item[0]))),
        "python_complexity": dict(sorted(complexity.items(), key=lambda item: (-item[1], item[0]))),
        "broad_suppression_count": suppressions["count"],
        "maintenance_marker_count": maintenance["count"],
        "duplicate_block_count": duplicates["count"],
        "brand_regression_count": brand["count"],
        "docs_gap_count": len(gaps),
    }
    findings = {
        "broad_suppressions": suppressions,
        "maintenance_markers": maintenance,
        "visible_text_regressions": brand,
        "duplicate_blocks": duplicates,
        "docs_gaps": gaps,
        "largest_files": [
            {"path": path, "lines": lines}
            for path, lines in sorted(file_lines.items(), key=lambda item: (-item[1], item[0]))[:20]
        ],
        "complex_functions": [
            {"key": key, "score": score}
            for key, score in sorted(complexity.items(), key=lambda item: (-item[1], item[0]))[:40]
        ],
    }
    return {
        "version": 1,
        "thresholds": thresholds,
        "metrics": metrics,
        "findings": findings,
    }


def build_baseline(audit: dict[str, Any]) -> dict[str, Any]:
    metrics = audit["metrics"]
    return {
        "version": 1,
        "generated_by": "scripts/code_quality_audit.py",
        "thresholds": audit["thresholds"],
        "oversized_files": metrics["oversized_files"],
        "python_complexity": metrics["python_complexity"],
        "max_counts": {
            "broad_suppression_count": metrics["broad_suppression_count"],
            "maintenance_marker_count": metrics["maintenance_marker_count"],
            "duplicate_block_count": metrics["duplicate_block_count"],
            "brand_regression_count": metrics["brand_regression_count"],
            "docs_gap_count": metrics["docs_gap_count"],
        },
        "required_docs": list(REQUIRED_DOCS),
    }


def _complexity_identity(key: str) -> str:
    prefix, sep, suffix = key.rpartition(":")
    return prefix if sep and suffix.isdigit() else key


def check_gate(audit: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    failures: list[str] = []
    metrics = audit["metrics"]
    old_files = baseline.get("oversized_files", {})
    for path, lines in metrics["oversized_files"].items():
        old_lines = int(old_files.get(path, 0) or 0)
        if old_lines == 0:
            failures.append(f"new oversized file: {path} has {lines} lines")
        elif int(lines) > old_lines:
            failures.append(f"oversized file grew: {path} {old_lines} -> {lines}")
    old_complexity = baseline.get("python_complexity", {})
    old_complexity_by_identity: dict[str, int] = {}
    for key, value in old_complexity.items():
        identity = _complexity_identity(str(key))
        old_complexity_by_identity[identity] = max(
            old_complexity_by_identity.get(identity, 0),
            int(value or 0),
        )
    for key, score in metrics["python_complexity"].items():
        old_score = int(old_complexity_by_identity.get(_complexity_identity(key), 0) or 0)
        if old_score == 0:
            failures.append(f"new high-complexity function: {key} score {score}")
        elif int(score) > old_score:
            failures.append(f"complexity increased: {key} {old_score} -> {score}")
    max_counts = baseline.get("max_counts", {})
    for key in (
        "broad_suppression_count",
        "maintenance_marker_count",
        "duplicate_block_count",
        "brand_regression_count",
        "docs_gap_count",
    ):
        current = int(metrics.get(key, 0) or 0)
        allowed = int(max_counts.get(key, 0) or 0)
        if current > allowed:
            failures.append(f"{key} increased: {allowed} -> {current}")
    return {
        "ok": not failures,
        "failures": failures,
        "current": metrics,
        "baseline": {
            "oversized_files": len(old_files),
            "python_complexity": len(old_complexity),
            "max_counts": max_counts,
        },
    }


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Byte deterministic code quality audit.")
    parser.add_argument("--baseline", default="scripts/quality_baseline.json")
    parser.add_argument("--gate", action="store_true")
    parser.add_argument("--write-baseline", action="store_true")
    args = parser.parse_args(argv)
    audit = run_audit(ROOT)
    baseline_path = ROOT / args.baseline
    gate: dict[str, Any] | None = None
    if args.write_baseline:
        write_json(baseline_path, build_baseline(audit))
    if args.gate:
        if not baseline_path.exists():
            print(f"Missing quality baseline: {baseline_path}", file=sys.stderr)
            return 2
        gate = check_gate(audit, load_json(baseline_path))
    if args.gate:
        if gate and not gate["ok"]:
            print(json.dumps(gate, indent=2, sort_keys=True))
            return 1
        print(json.dumps({"ok": True, "metrics": audit["metrics"]}, indent=2, sort_keys=True))
        return 0
    print(json.dumps(audit, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
