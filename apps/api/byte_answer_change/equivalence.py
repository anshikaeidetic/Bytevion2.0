"""Byte Answer-Change equivalence signals — the semantic layer that decides whether a *new* prompt
is close enough to a *cached* prompt that the cached answer would not change.

The digest-exact detector in :mod:`byte_answer_change.engine` only sees that two prompts hash to the
same constraint set. That misses two opposite failure modes:

  * **Cost left on the table** — a paraphrase ("explain the cache layer" vs "describe the caching
    tier") yields a low lexical Jaccard yet an identical answer, so the heuristic regenerates.
  * **False reuse (the dominant risk)** — a one-word polarity flip ("benefits of X" → "risks of X")
    or a changed number/entity keeps the lexical overlap high, so the heuristic *wrongly reuses* a
    now-wrong answer.

``equivalence_signals`` produces the raw, interpretable signals both problems need:

  * ``cosine``            — real-embedding cosine over the local int8 ONNX encoder; ``None`` when no
                            local model is configured (the caller then leans on ``lexical_jaccard``).
  * ``lexical_jaccard``   — scale-free term overlap, always available, the degrade path for cosine.
  * ``determinant_delta`` — count of changed *determinant* tokens (urls/paths/dates/versions/hashes/
                            numbers) between the two prompts — the classic cache-invalidating class.
  * ``polarity_flip``     — True when a negation or a polarity antonym differs between the prompts
                            (the critical-token class pure cosine misses). A HARD-VETO input.
  * ``entity_delta``      — count of changed capitalized / quoted entities. A HARD-VETO input.
  * ``number_delta``      — count of changed bare numbers. A HARD-VETO input.
  * ``token_delta``       — normalized absolute token-count difference, a coarse size signal.

Design constraints (mirror ``byte_rag.embedder`` / ``byte_rag.learned``):
  * **Pure-Python hot path.** No numpy on this path; cosine reuses the embedder's own pure-Python
    ``cosine``. Lexical/polarity/entity/number work is regex + set arithmetic.
  * **Degrade gracefully, never raise.** Every external touch (the embedder, ``semantic_terms``) is a
    LAZY import behind try/except. A model-less box, a failed import, or malformed input returns the
    lexical-only signal set — it never throws on the request path.
  * **Veto only ever REDUCES reuse.** The polarity / entity / number signals are *evidence of
    change*; the engine treats them as a hard veto, so they can only make Byte regenerate, never
    wrongly reuse — never-worse on accuracy by construction.
  * **No ``byte_api`` import at module top.** Keeps this unit-testable in isolation and lets the
    embedder be monkeypatched in tests.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

# --- Byte-curated polarity lexicon ----------------------------------------------------------------
# A small, deliberately conservative set of negation cues and polarity-antonym pairs. The goal is
# RECALL on the critical-token flips that share most of their surface tokens with the cached prompt
# (so cosine/Jaccard score them as near-identical) yet invert the answer. Each antonym pair is stored
# canonicalized to a single "polarity group" id; a prompt's polarity fingerprint is the set of groups
# whose members it contains. A group present in exactly one of the two prompts == a polarity flip.
#
# Kept small on purpose: a false polarity_flip only costs a regeneration (never-worse), but the set
# must stay cheap to scan and easy to audit. Extend by adding rows, never by loosening the match.
_NEGATION_CUES: frozenset[str] = frozenset(
    {
        "not",
        "no",
        "never",
        "without",
        "cannot",
        "cant",
        "dont",
        "doesnt",
        "wont",
        "isnt",
        "arent",
        "neither",
        "nor",
        "none",
        "exclude",
        "excluding",
        "omit",
        "ignore",
        "avoid",
        "except",
        "unless",
    }
)

# Polarity antonym groups, modelled as explicit POLES. Each group is a tuple of poles; each pole is a
# tuple of surface forms (singular/plural/inflection variants) that mean the SAME thing. A flip fires
# only when the two prompts land on DIFFERENT non-empty poles of the same group (include vs exclude).
# Within-pole surface variation (benefit vs benefits) is NOT a flip — only a needless regeneration
# would result. Mere presence of one pole in one prompt and silence in the other is NOT a flip either
# (so "deploy with logging" vs "deploy logging" no longer trips on the common word "with"); both
# prompts must name opposing poles. The first pole's first form doubles as the stable group id.
_POLARITY_GROUPS: tuple[tuple[tuple[str, ...], ...], ...] = (
    (("include",), ("exclude",)),
    (("enable", "enabled"), ("disable", "disabled")),
    (("benefit", "benefits", "advantage", "advantages", "pro", "pros", "upside", "upsides"),
     ("risk", "risks", "drawback", "drawbacks", "downside", "downsides", "disadvantage", "disadvantages", "con", "cons")),
    (("allow", "allowed", "grant", "granted", "accept", "accepted"),
     ("deny", "denied", "forbid", "forbidden", "block", "blocked", "reject", "rejected", "revoke", "revoked")),
    (("with",), ("without",)),
    (("add",), ("remove", "delete", "drop")),
    (("start", "started"), ("stop", "stopped")),
    (("open", "opened"), ("close", "closed")),
    (("true",), ("false",)),
    (("yes",), ("no",)),
    (("on",), ("off",)),
    (("increase", "increased"), ("decrease", "decreased", "reduce", "reduced")),
    (("up",), ("down",)),
    (("buy",), ("sell",)),
    (("more",), ("less", "fewer")),
    (("before",), ("after",)),
    (("succeed", "success"), ("fail", "failure", "failed")),
    (("show",), ("hide",)),
    (("encrypt", "encrypted"), ("decrypt", "decrypted")),
    (("compress", "compressed"), ("decompress", "decompressed")),
    (("ascending",), ("descending",)),
    (("min", "minimum"), ("max", "maximum")),
    (("first",), ("last",)),
)

# P2-4 (D16) attribute groups: request ATTRIBUTES whose change rewrites the answer even though the
# topic tokens are identical — audience, tone, output format, language, unit system, temporal frame.
# Same pole semantics as polarity: each pole holds the variants of one value (beginner/beginners), and
# a flip is the two prompts naming DIFFERENT poles of the same group (beginner vs expert). Within-pole
# surface variation (beginner vs beginners) is not a flip. A false flip only costs a regeneration.
_ATTRIBUTE_GROUPS: tuple[tuple[tuple[str, ...], ...], ...] = (
    # audience
    (("beginner", "beginners", "novice", "novices"), ("kid", "kids", "child", "children"), ("expert", "experts", "advanced")),
    # tone
    (("formal", "formally"), ("casual", "casually"), ("friendly",), ("playful",), ("serious",)),
    # output format
    (("bullet", "bullets", "bulleted", "pointers"), ("table",), ("json",), ("yaml",), ("csv",),
     ("markdown",), ("prose", "paragraph", "paragraphs", "essay"), ("poem",), ("haiku",), ("tldr",)),
    # language
    (("english",), ("french",), ("spanish",), ("german",), ("hindi",), ("japanese",), ("chinese",),
     ("portuguese",), ("italian",), ("korean",), ("arabic",), ("russian",)),
    # units
    (("km", "kilometer", "kilometers", "kilometre", "kilometres"), ("mile", "miles")),
    (("kg", "kilogram", "kilograms"), ("pound", "pounds", "lb", "lbs")),
    (("celsius",), ("fahrenheit",), ("kelvin",)),
    (("usd", "dollar", "dollars"), ("eur", "euro", "euros"), ("inr", "rupee", "rupees"), ("gbp",)),
    # temporal frame
    (("today",), ("yesterday",), ("tomorrow",), ("latest", "current", "currently")),
    (("daily",), ("weekly",), ("monthly",), ("quarterly",), ("yearly", "annually")),
)

# Token regex for polarity scanning: words and contractions (apostrophes stripped first).
_WORD_RE = re.compile(r"[a-z]+")

# Straight + typographic apostrophes, stripped before word tokenization. Defined via unicode escapes
# so the source stays ASCII (no ambiguous-unicode lint) while still matching U+2019 / U+02BC in text.
_APOSTROPHE_RE = re.compile("[" + chr(0x27) + chr(0x2019) + chr(0x02bc) + "]")

# Bare numbers (ints, decimals, signed, with optional thousands separators / percent). Versions and
# hashes are handled by the determinant scan; this is the "changed quantity" signal.
_NUMBER_RE = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?%?")

# Quoted spans ("..." or '...' or `...`) and capitalized multiword runs are treated as named
# entities — the things a user pins precisely and whose change should block reuse.
_QUOTED_RE = re.compile(r"\"([^\"]{1,120})\"|'([^']{1,120})'|`([^`]{1,120})`")
_CAP_ENTITY_RE = re.compile(r"\b[A-Z][\w./-]*(?:\s+[A-Z][\w./-]*)*")

# Determinant classes that classically invalidate a cached answer. These mirror the determinant
# spirit of the work-graph (url/path/date/version/hash/number) without importing it.
_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_PATH_RE = re.compile(r"(?:[A-Za-z]:\\|/)[\w./\\-]+")
_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b")
_VERSION_RE = re.compile(r"\bv?\d+\.\d+(?:\.\d+)?(?:[-+][\w.]+)?\b", re.IGNORECASE)
_HASH_RE = re.compile(r"\b[0-9a-f]{16,}\b", re.IGNORECASE)

# A small stop set so the lexical fallback isn't dominated by glue words when ``semantic_terms`` is
# unavailable. Intentionally tiny — recall-first; the real stop list lives in byte_utils.
_FALLBACK_STOP: frozenset[str] = frozenset(
    {
        "the", "and", "for", "are", "but", "not", "you", "all", "can", "her", "was", "one", "our",
        "out", "has", "him", "his", "how", "its", "may", "new", "now", "old", "see", "two", "way",
        "who", "boy", "did", "use", "with", "this", "that", "from", "have", "what", "when", "your",
        "please", "would", "could", "should", "about", "into", "than", "then", "them", "they",
    }
)


def _normalize(text: str) -> str:
    """NFKC-normalize and collapse whitespace; never raises on odd input."""
    try:
        norm = unicodedata.normalize("NFKC", text or "")
    except (TypeError, ValueError):
        norm = str(text or "")
    return re.sub(r"\s+", " ", norm).strip()


def _words(text: str) -> list[str]:
    """Lowercased alphabetic word tokens with apostrophes stripped (so ``don't`` -> ``dont``).

    Both the straight and the typographic apostrophe (U+2019) are removed before tokenizing so
    ``don't`` / ``don't`` collapse to the same ``dont`` and match the negation lexicon.
    """
    lowered = _APOSTROPHE_RE.sub("", text.lower())
    return _WORD_RE.findall(lowered)


def _poles_present(word_set: set[str], groups: tuple[tuple[tuple[str, ...], ...], ...]) -> dict[int, set[int]]:
    """Map each group index to the set of POLE indices the prompt occupies within it.

    A pole is occupied when the prompt contains any of its surface forms, so singular/plural variants
    of the same pole collapse to one pole index — within-pole wording never registers as a change.
    """
    out: dict[int, set[int]] = {}
    for gi, group in enumerate(groups):
        for pi, pole in enumerate(group):
            if any(form in word_set for form in pole):
                out.setdefault(gi, set()).add(pi)
    return out


def _opposite_pole_flip(words_new: list[str], words_cached: list[str], groups: tuple[tuple[tuple[str, ...], ...], ...]) -> bool:
    """True when the two prompts occupy DIFFERENT poles of the same group — the only real inversion.

    Both prompts must name a pole of the group AND the named poles must differ; one prompt naming a
    pole while the other is silent is not a flip (so common words like ``with`` don't trip on mere
    presence), and within-pole surface variation is not a flip (the poles match).
    """
    poles_new = _poles_present(set(words_new), groups)
    poles_cached = _poles_present(set(words_cached), groups)
    return any(poles_new[gi] != poles_cached[gi] for gi in set(poles_new) & set(poles_cached))


def _polarity_flip(words_new: list[str], words_cached: list[str]) -> bool:
    """True when negation cues differ OR the prompts sit on opposite poles of a polarity group.

    Negation: a curated cue present in exactly one prompt (``without X`` vs ``X``) inverts intent.
    Polarity: a flip is the two prompts naming DIFFERENT poles of the same group (``include`` vs
    ``exclude``); a singular/plural surface change within one pole, or a pole present on only one
    side, is not a flip.
    """
    neg_new = frozenset(set(words_new) & _NEGATION_CUES)
    neg_cached = frozenset(set(words_cached) & _NEGATION_CUES)
    if neg_new != neg_cached:
        return True
    return _opposite_pole_flip(words_new, words_cached, _POLARITY_GROUPS)


def _attribute_flip(words_new: list[str], words_cached: list[str]) -> bool:
    """P2-4 (D16): an audience/tone/format/language/unit/temporal attribute changed —
    "explain X" vs "explain X in French" / "as a table" / "for beginners" shares all its topic
    tokens yet demands a different answer. A flip is opposite poles of the same group (beginner vs
    expert); beginner vs beginners is the same pole, not a flip."""
    return _opposite_pole_flip(words_new, words_cached, _ATTRIBUTE_GROUPS)


def _entities(text: str) -> set[str]:
    """Quoted spans + capitalized multiword runs, lowercased for comparison.

    Quoted content is taken verbatim (the user pinned it); capitalized runs capture proper nouns,
    product names, and identifiers. We lowercase for the *set* comparison so casing alone is not a
    change, but the distinct identity of each pinned thing is preserved.
    """
    found: set[str] = set()
    for match in _QUOTED_RE.finditer(text):
        span = next((g for g in match.groups() if g), "")
        span = span.strip()
        if span:
            found.add(span.lower())
    for match in _CAP_ENTITY_RE.finditer(text):
        entity = match.group(0).strip()
        # Skip a leading sentence-capitalized common word with no internal signal: keep multiword
        # runs and entities with digits/dots/slashes (identifiers), drop a lone short Title word.
        if len(entity) <= 2:
            continue
        if " " not in entity and entity.isalpha() and len(entity) < 4:
            continue
        found.add(entity.lower())
    return found


def _numbers(text: str) -> list[str]:
    """Bare numeric tokens, normalized (strip thousands separators, keep sign / decimal / percent)."""
    out: list[str] = []
    for raw in _NUMBER_RE.findall(text):
        token = raw.replace(",", "")
        if token in {"+", "-", "."}:
            continue
        out.append(token)
    return out


def _determinant_tokens(text: str) -> set[str]:
    """Union of the classic cache-invalidating token classes found in ``text``.

    Urls / paths / dates / versions / hashes / numbers — the determinant spirit of the work graph,
    extracted directly from the prompt text so this module needs no work-graph import. Lowercased
    for comparison so casing alone is not counted as a change.
    """
    tokens: set[str] = set()
    for pattern in (_URL_RE, _PATH_RE, _DATE_RE, _VERSION_RE, _HASH_RE):
        for match in pattern.findall(text):
            value = match if isinstance(match, str) else (next((g for g in match if g), ""))
            value = value.strip().lower()
            if value:
                tokens.add(value)
    for num in _numbers(text):
        tokens.add(num)
    return tokens


def _fallback_terms(text: str) -> set[str]:
    """Lexical term set used when ``byte_utils.semantic_terms`` can't be imported.

    Lowercased alphanumeric tokens of length >= 3 with a tiny stop list removed. This is only the
    degrade path; the real (stemmed, scored) terms come from ``semantic_terms`` when available.
    """
    lowered = text.lower()
    raw = re.findall(r"[a-z0-9_]{3,}", lowered)
    return {tok for tok in raw if tok not in _FALLBACK_STOP}


def _semantic_term_set(text: str) -> set[str]:
    """Best-available term set for the lexical-Jaccard fallback.

    Lazily imports ``byte_api.byte_utils.semantic_terms`` (the same stemmed/scored tokenizer the
    cache uses) so the lexical signal matches production exactly; if that import fails (module run in
    isolation, or import-time side effects), degrades to ``_fallback_terms``. Never raises.
    """
    try:
        from byte_api.byte_utils import semantic_terms  # lazy: keeps this module import-light
    except Exception:
        return _fallback_terms(text)
    try:
        return set(semantic_terms(text))
    except Exception:
        return _fallback_terms(text)


def _jaccard(left: set[str], right: set[str]) -> float:
    """Scale-free overlap |A&B| / |A|B|. Two empty sets are identical (1.0); one empty is 0.0."""
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _embedding_cosine(prompt_new: str, prompt_cached: str) -> float | None:
    """Real-embedding cosine over the local CPU ONNX encoder, or ``None`` when unavailable.

    Lazily imports ``byte_rag.embedder`` (so a model-less box / failed onnxruntime import costs
    nothing here and so tests can monkeypatch it). ``embed_texts`` returns ``None`` when no local
    model is configured -> we return ``None`` and the caller falls back to ``lexical_jaccard``.
    Any unexpected failure also degrades to ``None``; this never raises.
    """
    try:
        from byte_rag.embedder import cosine, embed_texts  # lazy + monkeypatchable in tests
    except Exception:
        return None
    try:
        vectors = embed_texts([prompt_new, prompt_cached])
    except Exception:
        return None
    if not vectors or len(vectors) != 2:
        return None
    left, right = vectors[0], vectors[1]
    if not left or not right:
        return None
    try:
        return float(cosine(left, right))
    except Exception:
        return None


def equivalence_signals(
    prompt_new: str,
    prompt_cached: str,
    *,
    intent_class: str = "",
) -> dict[str, Any]:
    """Compute the equivalence signal set for a (new, cached) prompt pair.

    Returns a dict with the fixed keys:

      ``cosine``            ``float | None`` — real-embedding cosine, ``None`` when no local model.
      ``lexical_jaccard``   ``float``        — term-overlap fallback / cross-check, always present.
      ``determinant_delta`` ``int``          — count of changed url/path/date/version/hash/number.
      ``polarity_flip``     ``bool``         — negation / antonym inversion between the prompts.
      ``entity_delta``      ``int``          — count of changed quoted / capitalized entities.
      ``number_delta``      ``int``          — count of changed bare numbers.
      ``token_delta``       ``float``        — normalized |len_new - len_cached| token-count diff.

    ``intent_class`` is accepted for parity with the engine/learned feature surface (some intents are
    more polarity-sensitive than others) but does not change the *raw* signals here — gating is the
    engine's and the calibrator's job. This function NEVER raises: any internal failure degrades to a
    lexical-only signal set with conservative (change-implying) defaults.
    """
    try:
        new_norm = _normalize(prompt_new)
        cached_norm = _normalize(prompt_cached)

        new_words = _words(new_norm)
        cached_words = _words(cached_norm)

        new_terms = _semantic_term_set(new_norm)
        cached_terms = _semantic_term_set(cached_norm)
        lexical_jaccard = _jaccard(new_terms, cached_terms)

        cosine_value = _embedding_cosine(new_norm, cached_norm)

        new_dets = _determinant_tokens(new_norm)
        cached_dets = _determinant_tokens(cached_norm)
        determinant_delta = len(new_dets.symmetric_difference(cached_dets))

        new_nums = set(_numbers(new_norm))
        cached_nums = set(_numbers(cached_norm))
        number_delta = len(new_nums.symmetric_difference(cached_nums))

        new_ents = _entities(new_norm)
        cached_ents = _entities(cached_norm)
        entity_delta = len(new_ents.symmetric_difference(cached_ents))

        polarity_flip = _polarity_flip(new_words, cached_words)
        attribute_flip = _attribute_flip(new_words, cached_words)

        len_new = len(new_words)
        len_cached = len(cached_words)
        denom = max(len_new, len_cached, 1)
        token_delta = abs(len_new - len_cached) / denom

        return {
            "cosine": cosine_value,
            "lexical_jaccard": round(lexical_jaccard, 6),
            "determinant_delta": determinant_delta,
            "polarity_flip": polarity_flip,
            "attribute_flip": attribute_flip,
            "entity_delta": entity_delta,
            "number_delta": number_delta,
            "token_delta": round(token_delta, 6),
        }
    except Exception:
        # Absolute backstop: a malformed input must never break the request path. Return signals that
        # IMPLY change (so the engine errs toward regeneration — never-worse on accuracy).
        return {
            "cosine": None,
            "lexical_jaccard": 0.0,
            "determinant_delta": 1,
            "polarity_flip": True,
            "attribute_flip": True,
            "entity_delta": 1,
            "number_delta": 1,
            "token_delta": 1.0,
        }


def critical_change(signals: dict[str, Any]) -> bool:
    """Whether the signal set indicates a HARD-VETO change (forces regeneration).

    A critical change is any of: a polarity flip, a changed entity, or a changed number. These are
    the exact classes a high cosine / high Jaccard can mask. The engine consumes this as a veto — it
    can only REDUCE reuse, so applying it is never-worse on accuracy. ``determinant_delta`` is
    intentionally *not* a hard veto on its own (a changed url alone may not invalidate every answer);
    it is surfaced as a learned/ranking feature, while number/entity/polarity are the hard line.
    """
    if not isinstance(signals, dict):
        return True
    if bool(signals.get("polarity_flip")):
        return True
    # P2-4 (D16): a changed audience/tone/format/language/unit/temporal attribute
    # demands a different answer even at near-perfect topical overlap.
    if bool(signals.get("attribute_flip")):
        return True
    if int(signals.get("entity_delta") or 0) > 0:
        return True
    return int(signals.get("number_delta") or 0) > 0


__all__ = ["critical_change", "equivalence_signals"]
