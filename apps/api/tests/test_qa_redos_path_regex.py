r"""Regression: the path-detection regexes used in work-identity / distillation must be
LINEAR-time. A prior unbounded greedy form `(?:[\w.-]+[\\/])+[\w.-]+` catastrophically
backtracked (O(n^2)) on a long run of word-chars with no separator (a big token, base64
blob, minified code line), blocking the worker for ~2 minutes on a normal 64KB prompt.
The bounded, possessive form `(?:[\w.-]{1,256}+[\\/])++[\w.-]{1,256}+` is linear and still
matches genuine paths.
"""

import time

from byte_api.services import _DISTILL_FACT_RE
from byte_triad.engine import _PATH_RE, _canonical_work_text, _determinants


def test_path_regexes_are_linear_on_separatorless_runs() -> None:
    # 200K word-chars with no separator: the old ReDoS took ~minutes; bounded form is well under 1s.
    blob = "x" * 200_000
    for label, fn in (
        ("_canonical_work_text", lambda: _canonical_work_text(blob)),
        ("_determinants", lambda: _determinants(blob)),
        ("_PATH_RE.findall", lambda: _PATH_RE.findall(blob)),
        ("_DISTILL_FACT_RE.findall", lambda: _DISTILL_FACT_RE.findall(blob)),
    ):
        start = time.perf_counter()
        fn()
        elapsed = time.perf_counter() - start
        assert elapsed < 2.0, f"{label} took {elapsed:.2f}s on 200K chars (ReDoS regression)"


def test_path_regex_still_matches_real_paths() -> None:
    assert _PATH_RE.findall("/usr/local/bin") == ["/usr/local/bin"]
    assert _PATH_RE.findall("src/app/main.py") == ["src/app/main.py"]
    assert _PATH_RE.findall("C:\\Users\\zyte\\file.txt") == ["C:\\Users\\zyte\\file.txt"]
    assert _PATH_RE.findall("node_modules/.bin/tsc") == ["node_modules/.bin/tsc"]
    # plain prose with no path has no match
    assert _PATH_RE.findall("just some words here") == []


def test_determinants_still_extract_paths_dates_versions() -> None:
    text = "see /etc/hosts and version v1.2.3 on 2024-01-15 cost 42%"
    out = _determinants(text)
    assert any(d.startswith("path:") for d in out)
    assert any(d.startswith("version:") for d in out)
    assert any(d.startswith("date:") for d in out)
