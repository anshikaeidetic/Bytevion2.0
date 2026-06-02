"""Deterministic repair-ladder tests (byte_verifier.engine.repair_deterministic + helpers).

The ladder only ever proposes SAFE, value-preserving mechanical fixes for a verification-failed
answer; the services hook re-verifies and keeps a fix only if it then fully passes AND required
terms are preserved. These tests pin the helper's never-worse behavior: it fixes genuinely-fixable
structure, never fabricates values, and leaves unrepairable or already-clean content untouched.
"""
from __future__ import annotations

import json

from byte_verifier.engine import (
    _balance_code_fences,
    _repair_json_structure,
    repair_deterministic,
)


def test_repair_json_trailing_comma_and_fence() -> None:
    raw = '```json\n{"status": "ok", "count": 3,}\n```'
    fixed, applied = repair_deterministic(raw, [{"keyword": "parse"}])
    assert "json_structure" in applied
    assert json.loads(fixed) == {"status": "ok", "count": 3}


def test_repair_extracts_first_object_from_prose_wrapper() -> None:
    raw = 'Sure! Here is the object: {"a": 1, "b": 2} — let me know if you need more.'
    fixed, applied = repair_deterministic(raw, [{"keyword": "type"}])
    assert "json_structure" in applied
    assert json.loads(fixed) == {"a": 1, "b": 2}


def test_repair_balances_unclosed_fence() -> None:
    raw = "```python\nprint('hi')\n"  # missing closing fence
    fixed, applied = repair_deterministic(raw, [{"keyword": "syntax"}])
    assert "fence_balance" in applied
    assert fixed.count("```") % 2 == 0


def test_repair_never_fabricates_arithmetic() -> None:
    # A wrong-arithmetic failure is NOT deterministically repairable — the ladder must not touch it.
    raw = "The total is 2 + 2 = 5."
    fixed, applied = repair_deterministic(raw, [{"keyword": "arithmetic"}])
    assert applied == []
    assert fixed == raw


def test_repair_leaves_clean_prose_untouched() -> None:
    raw = "The deployment rolls back by promoting the previous known-good build."
    fixed, applied = repair_deterministic(raw, [{"keyword": "citation"}])
    assert applied == []
    assert fixed == raw


def test_repair_json_only_when_schema_keyword_present() -> None:
    # No JSON/schema keyword in the failures -> the JSON fix is not attempted even if a stray object exists.
    raw = 'note: {"x": 1,}'
    fixed, applied = repair_deterministic(raw, [{"keyword": "security"}])
    assert "json_structure" not in applied


def test_repair_json_structure_returns_none_on_non_json() -> None:
    assert _repair_json_structure("just a sentence, nothing structured here") is None


def test_repair_json_structure_returns_none_when_unfixable() -> None:
    # Missing a value — trailing-comma cleanup alone can't make it valid, so return None (no worse blob).
    assert _repair_json_structure('{"a": }') is None


def test_balance_fences_idempotent_when_balanced() -> None:
    balanced = "```py\nx = 1\n```"
    assert _balance_code_fences(balanced) == balanced


def test_repair_idempotent_on_already_valid_json() -> None:
    raw = '{"ok": true}'
    fixed, applied = repair_deterministic(raw, [{"keyword": "enum"}])
    # Already valid + single-line: extraction yields the same object, so no change is reported.
    assert json.loads(fixed) == {"ok": True}
    assert "fence_balance" not in applied
