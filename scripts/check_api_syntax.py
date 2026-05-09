from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
API_ROOT = ROOT / "apps" / "api"


def main() -> int:
    failures: list[str] = []
    for path in sorted(API_ROOT.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        try:
            source = path.read_text(encoding="utf-8-sig")
            compile(source, str(path.relative_to(ROOT)), "exec")
        except Exception as exc:
            failures.append(f"{path.relative_to(ROOT)}: {exc}")
    if failures:
        for failure in failures:
            print(failure)
        return 1
    print(f"checked {sum(1 for _ in API_ROOT.rglob('*.py'))} Python files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
