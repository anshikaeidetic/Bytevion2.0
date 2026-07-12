from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from byte_api.brand import scan_brand

ROOT = Path(__file__).resolve().parents[3]


def test_native_provider_product_scan_passes() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/brand_scan.py"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        # Generous budget: under parallel coverage runs (xdist across every core) the scan
        # subprocess is CPU-starved and a tight 60s budget flakes even though the scan passes.
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_brand_scan_reads_local_terms_and_reports_source_line(tmp_path: Path) -> None:
    (tmp_path / ".byte-brand-denylist").write_text("forbiddenbrand", encoding="utf-8")
    (tmp_path / "README.md").write_text(
        "Byte documentation\nForbiddenBrand reference\n",
        encoding="utf-8",
    )
    result = scan_brand(tmp_path)
    assert result["ok"] is False
    assert result["findings"] == [
        {"path": "README.md", "line": 2, "term": "forbiddenbrand"}
    ]
