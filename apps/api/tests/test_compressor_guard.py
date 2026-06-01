from __future__ import annotations

from byte_compressor.guard import faithfulness


# Word-count stand-in for the real tokenizer keeps these tests dependency-free.
def _tok(s: str) -> int:
    return len(s.split())


def test_identical_text_is_held() -> None:
    text = "The latency dropped to 42 ms after the FixCache change at https://x.io/p."
    v = faithfulness(text, text, min_keep_ratio=0.3, count_tokens=_tok)
    assert v.ok and v.state == "held" and v.score == 1.0


def test_dropping_a_number_is_entity_loss() -> None:
    original = "The budget is 4096 tokens and the timeout is 30 seconds for each call."
    compressed = "The budget is set and the timeout applies for each call."  # 4096 and 30 gone
    v = faithfulness(original, compressed, min_keep_ratio=0.3, count_tokens=_tok)
    assert not v.ok and v.state == "entity_loss"
    assert "4096" in v.missing and "30" in v.missing


def test_over_aggressive_ratio_hits_floor() -> None:
    original = "one two three four five six seven eight nine ten eleven twelve"
    compressed = "one two"  # ~17% kept, below a 0.5 floor
    v = faithfulness(original, compressed, min_keep_ratio=0.5, count_tokens=_tok)
    assert not v.ok and v.state == "ratio_floor"


def test_faithful_trim_holds() -> None:
    original = "Honestly, basically, the API key SECRET_TOKEN must be rotated every 90 days, you know."
    compressed = "The API key SECRET_TOKEN must be rotated every 90 days."  # filler dropped, anchors kept
    v = faithfulness(original, compressed, min_keep_ratio=0.3, count_tokens=_tok)
    assert v.ok and v.state == "held"
    assert v.missing == []


def test_url_and_quoted_string_must_survive() -> None:
    original = 'See https://byte.dev/guide and pass mode="strict" to enable it now.'
    dropped = "See the guide and pass the mode to enable it now."
    v = faithfulness(original, dropped, min_keep_ratio=0.3, count_tokens=_tok)
    assert not v.ok
    assert any("byte.dev" in m for m in v.missing)


def test_anchorless_prose_held_when_ratio_ok() -> None:
    original = "we should probably consider rewriting this whole thing at some point soon"
    compressed = "we should rewrite this soon"
    v = faithfulness(original, compressed, min_keep_ratio=0.3, count_tokens=_tok)
    assert v.ok and v.state == "held"
