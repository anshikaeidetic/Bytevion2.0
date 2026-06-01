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
