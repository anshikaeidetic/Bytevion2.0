from __future__ import annotations

from byte_compressor.scorer import compress_prose


def _tok(s: str) -> int:
    return len(s.split())


def test_short_text_unchanged() -> None:
    text = "One sentence only here. Two sentences total."
    assert compress_prose(text, target_keep=0.3, count_tokens=_tok) == text


def test_drops_low_value_sentences() -> None:
    text = (
        "The deployment pipeline builds the image and pushes it to the registry. "
        "Anyway, that is roughly how it goes I suppose. "
        "Honestly it was a nice sunny day outside. "
        "The registry then triggers a rolling update of the running service."
    )
    out = compress_prose(text, target_keep=0.5, count_tokens=_tok)
    assert _tok(out) < _tok(text)
    # The on-topic deployment sentences should survive over the filler.
    assert "registry" in out


def test_query_aware_keeps_relevant_sentence() -> None:
    text = (
        "Cats are wonderful pets that enjoy sleeping in the sun all afternoon. "
        "Dogs also make great companions for long walks in the park. "
        "The mitochondria is the powerhouse of the cell and produces ATP energy. "
        "Many people enjoy keeping fish in home aquariums as well."
    )
    out = compress_prose(text, query_terms=["mitochondria", "cell", "energy"], target_keep=0.3, count_tokens=_tok)
    assert "mitochondria" in out  # query-relevant sentence retained despite low corpus TF-IDF


def test_force_terms_always_kept() -> None:
    text = (
        "Some generic introductory sentence about nothing in particular here. "
        "Another filler sentence that adds little of value to the reader. "
        "Remember the API_KEY rotates every thirty days without fail. "
        "Yet another throwaway closing remark to pad things out a bit."
    )
    out = compress_prose(text, force_terms=["api_key"], target_keep=0.25, count_tokens=_tok)
    assert "API_KEY" in out  # forced sentence survives aggressive compression


def test_preserves_leading_and_trailing_whitespace() -> None:
    text = "\n\nalpha beta gamma delta. one two three four. five six seven eight. nine ten.\n"
    out = compress_prose(text, target_keep=0.5, count_tokens=_tok)
    assert out.startswith("\n\n") and out.endswith("\n")


def test_non_ascii_does_not_crash_and_compresses() -> None:
    text = (
        "La latence a chuté de manière significative après le changement. "
        "Le système est maintenant beaucoup plus rapide qu auparavant. "
        "Une phrase de remplissage sans grande importance ici. "
        "Les utilisateurs sont très satisfaits du résultat final obtenu."
    )
    out = compress_prose(text, target_keep=0.5, count_tokens=_tok)
    assert _tok(out) <= _tok(text) and out.strip() != ""


def test_empty_text_returns_unchanged() -> None:
    assert compress_prose("   ", target_keep=0.5, count_tokens=_tok) == "   "


def test_keep_all_when_target_is_high() -> None:
    text = "alpha one here. beta two there. gamma three everywhere. delta four somewhere."
    # A near-1.0 keep target retains every sentence -> the original text is returned unchanged.
    assert compress_prose(text, target_keep=0.99, count_tokens=_tok) == text


def test_punctuation_only_sentence_scores_zero_without_crashing() -> None:
    # A sentence with no scorable words (only symbols) must score 0 and not break selection.
    text = "the metric improved significantly this quarter overall. ... ??? . the revenue also grew a lot here."
    out = compress_prose(text, target_keep=0.5, count_tokens=_tok)
    assert "metric" in out or "revenue" in out


def test_forced_sentence_already_kept_is_skipped_in_ranking() -> None:
    # A forced sentence starts in the kept set; when the ranking loop reaches it the already-kept
    # branch is exercised (a high keep target makes the loop run long enough to hit it).
    text = (
        "The API_KEY rotates every ninety days here without fail at all. "
        "First filler sentence with several fairly common words here now. "
        "Second filler sentence with several fairly common words here too. "
        "Third filler sentence with several fairly common words here also."
    )
    out = compress_prose(text, force_terms=["api_key"], target_keep=0.8, count_tokens=_tok)
    assert "API_KEY" in out
