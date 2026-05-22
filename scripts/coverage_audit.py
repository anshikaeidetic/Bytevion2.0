"""Bytevion deterministic Python coverage regression gate.

Reads coverage.json produced by pytest-cov / coverage.py and gates the build:
  - overall coverage may drop at most overall_tolerance_pp;
  - each tracked file may drop at most per_file_tolerance_pp;
  - any new tracked file must hit new_file_floor_pct;
  - a tracked file present in the baseline must still be measured.

Mirrors scripts/code_quality_audit.py -- same CLI surface, same JSON shape
conventions, same exit codes (0 pass, 1 gate failure, 2 missing input).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COVERAGE_PATH = Path("coverage.json")
DEFAULT_BASELINE_PATH = Path("scripts/coverage_baseline.json")
DEFAULT_TRACKED_ROOTS: tuple[Path, ...] = (Path("apps/api"),)

DEFAULT_THRESHOLDS: dict[str, Any] = {
    "overall_tolerance_pp": 0.5,
    "per_file_tolerance_pp": 1.0,
    "new_file_floor_pct": 70.0,
}


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _posix(path: str) -> str:
    return path.replace("\\", "/")


def _is_tracked(rel_path: str, tracked_roots: Iterable[Path]) -> bool:
    target = _posix(rel_path)
    for root in tracked_roots:
        prefix = _posix(str(root))
        if target == prefix or target.startswith(prefix + "/"):
            return True
    return False


def run_audit(
    coverage_data: dict[str, Any],
    *,
    tracked_roots: Iterable[Path] = DEFAULT_TRACKED_ROOTS,
    thresholds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Reshape coverage.json into the audit consumed by build_baseline/check_gate."""
    merged_thresholds = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    files_raw = coverage_data.get("files") or {}
    totals = coverage_data.get("totals") or {}
    files: dict[str, dict[str, Any]] = {}
    untracked: list[str] = []
    roots_list = list(tracked_roots)
    for raw_path, info in files_raw.items():
        if not isinstance(info, dict):
            continue
        rel = _posix(str(raw_path))
        if not _is_tracked(rel, roots_list):
            untracked.append(rel)
            continue
        summary = info.get("summary") or {}
        files[rel] = {
            "pct": round(float(summary.get("percent_covered") or 0.0), 2),
            "missing": int(summary.get("missing_lines") or 0),
            "statements": int(summary.get("num_statements") or 0),
            "branches": int(summary.get("num_branches") or 0),
        }
    lowest = sorted(
        ({"path": path, "pct": entry["pct"]} for path, entry in files.items()),
        key=lambda item: (item["pct"], item["path"]),
    )[:20]
    return {
        "version": 1,
        "thresholds": merged_thresholds,
        "metrics": {
            "overall_pct": round(float(totals.get("percent_covered") or 0.0), 2),
            "covered_lines": int(totals.get("covered_lines") or 0),
            "num_statements": int(totals.get("num_statements") or 0),
            "tracked_file_count": len(files),
            "files": files,
        },
        "findings": {
            "lowest_files": lowest,
            "untracked_files": sorted(untracked),
        },
    }


def build_baseline(audit: dict[str, Any]) -> dict[str, Any]:
    metrics = audit["metrics"]
    return {
        "version": 1,
        "generated_by": "scripts/coverage_audit.py",
        "thresholds": audit["thresholds"],
        "overall_pct": metrics["overall_pct"],
        "files": {path: info["pct"] for path, info in metrics["files"].items()},
    }


def check_gate(audit: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    failures: list[str] = []
    metrics = audit["metrics"]
    thresholds = audit["thresholds"]
    overall_tol = float(thresholds.get("overall_tolerance_pp") or 0.0)
    per_file_tol = float(thresholds.get("per_file_tolerance_pp") or 0.0)
    floor = float(thresholds.get("new_file_floor_pct") or 0.0)
    overall_now = float(metrics["overall_pct"])
    overall_was = float(baseline.get("overall_pct") or 0.0)
    if overall_now < overall_was - overall_tol:
        failures.append(
            f"overall coverage dropped: {overall_was:.2f}% -> {overall_now:.2f}% (tolerance {overall_tol}pp)"
        )
    baseline_files = baseline.get("files") or {}
    audit_files = metrics["files"]
    for path in sorted(baseline_files):
        was = float(baseline_files[path])
        if path not in audit_files:
            failures.append(f"tracked file missing from coverage.json: {path}")
            continue
        now = float(audit_files[path]["pct"])
        if now < was - per_file_tol:
            failures.append(
                f"coverage dropped: {path} {was:.2f}% -> {now:.2f}% (tolerance {per_file_tol}pp)"
            )
    for path in sorted(audit_files):
        if path in baseline_files:
            continue
        now = float(audit_files[path]["pct"])
        if now < floor:
            failures.append(f"new tracked file below floor: {path} {now:.2f}% < {floor}%")
    return {
        "ok": not failures,
        "failures": failures,
        "current": {
            "overall_pct": overall_now,
            "tracked_file_count": metrics["tracked_file_count"],
        },
        "baseline_summary": {
            "overall_pct": overall_was,
            "tracked_file_count": len(baseline_files),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bytevion deterministic coverage regression gate.")
    parser.add_argument("--baseline", default=str(DEFAULT_BASELINE_PATH))
    parser.add_argument("--coverage", default=str(DEFAULT_COVERAGE_PATH))
    parser.add_argument("--gate", action="store_true")
    parser.add_argument("--write-baseline", action="store_true")
    args = parser.parse_args(argv)
    coverage_path = (ROOT / args.coverage).resolve()
    baseline_path = (ROOT / args.baseline).resolve()
    if not coverage_path.exists():
        print(f"Missing coverage report: {coverage_path}", file=sys.stderr)
        return 2
    try:
        coverage_data = load_json(coverage_path)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Failed to read coverage report {coverage_path}: {exc}", file=sys.stderr)
        return 2
    audit = run_audit(coverage_data)
    if args.write_baseline:
        write_json(baseline_path, build_baseline(audit))
    if args.gate:
        if not baseline_path.exists():
            print(f"Missing coverage baseline: {baseline_path}", file=sys.stderr)
            return 2
        gate = check_gate(audit, load_json(baseline_path))
        if not gate["ok"]:
            print(json.dumps(gate, indent=2, sort_keys=True))
            return 1
        print(
            json.dumps(
                {
                    "ok": True,
                    "metrics": {
                        "overall_pct": audit["metrics"]["overall_pct"],
                        "tracked_file_count": audit["metrics"]["tracked_file_count"],
                    },
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    print(json.dumps(audit, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
