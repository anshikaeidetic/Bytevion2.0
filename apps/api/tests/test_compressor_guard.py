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


def test_unit_loss_is_flagged_even_when_the_number_survives() -> None:
    """A6/A7 incident class: keeping "1.5" but dropping "weeks" passed the old guard
    (anchors were bare numbers) and the model verbalized "one unit of time". The
    number+unit pair is now ONE anchor, so unit loss fails the verdict."""
    original = "Either party may exit with a notice period of 1.5 weeks under this clause."
    compressed = "Either party may exit with a notice period of 1.5 under this clause."
    v = faithfulness(original, compressed, min_keep_ratio=0.3, count_tokens=_tok)
    assert not v.ok and v.state == "entity_loss"
    assert "1.5 weeks" in v.missing


def test_number_with_unit_kept_is_held() -> None:
    original = "The notice period is 1.5 weeks and the budget is 4096 tokens."
    compressed = "Notice period: 1.5 weeks; budget: 4096 tokens."
    v = faithfulness(original, compressed, min_keep_ratio=0.3, count_tokens=_tok)
    assert v.ok and v.state == "held"


def test_number_followed_by_function_word_is_not_a_unit_anchor() -> None:
    # "2 of" is not a unit; only the bare number anchors, so trimming "of the eight
    # options" while keeping the figure stays faithful.
    original = "We selected 2 of the eight options for review."
    compressed = "We selected 2 options for review."
    v = faithfulness(original, compressed, min_keep_ratio=0.3, count_tokens=_tok)
    assert v.ok


def test_dropped_proper_name_fails_the_guard() -> None:
    # P2-3 (D9): "Lakshay Sethi" / "Kae Capital" are what the answer is ABOUT —
    # compression that drops a proper name drops the subject.
    original = (
        "Lakshay Sethi built the analytics platform for Kae Capital using a streaming "
        "pipeline, and the rollout finished ahead of schedule across both regions there. "
        "The team recorded the rollout steps in the runbook for later reuse by everyone."
    )
    compressed = (
        "The analytics platform used a streaming pipeline, and the rollout finished "
        "ahead of schedule across both regions there."
    )
    v = faithfulness(original, compressed, min_keep_ratio=0.3, count_tokens=_tok)
    assert not v.ok and v.state == "entity_loss"
    assert any("Lakshay" in item for item in v.missing)


def test_dropped_negation_fails_the_guard() -> None:
    # P2-3 (D9): losing "do not deploy" flips the instruction into its opposite.
    original = (
        "Review the changes carefully and do not deploy before the audit completes. "
        "The audit team posts results to the channel every weekday morning at nine."
    )
    compressed = "Review the changes carefully and deploy. The audit team posts results every weekday morning at nine."
    v = faithfulness(original, compressed, min_keep_ratio=0.3, count_tokens=_tok)
    assert not v.ok and v.state == "entity_loss"
    assert any("not deploy" in item.lower() for item in v.missing)


def test_sparse_prompt_requires_every_anchor() -> None:
    # P2-3 (D9): with <= 20 anchors the floor is 1.0 — there is no crowd for the 10%
    # allowance to hide a lost anchor in.
    original = "Ship build 42 to the staging cluster after the smoke test passes tonight."
    compressed = "Ship the build to the staging cluster after the smoke test passes tonight."
    v = faithfulness(original, compressed, min_keep_ratio=0.3, count_tokens=_tok)
    assert not v.ok and v.state == "entity_loss"
    assert "42" in v.missing
