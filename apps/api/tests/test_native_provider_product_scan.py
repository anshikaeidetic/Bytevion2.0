from __future__ import annotations

import subprocess
import sys
from pathlib import Path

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
