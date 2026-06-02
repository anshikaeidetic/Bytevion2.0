from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from byte_work_graph.engine import (
    ByteClaim,
    ByteWorkFingerprint,
    ByteWorkGraph,
    extract_claims,
)

from .calibration import ReuseCalibrator, cold_start_calibrator
from .equivalence import critical_change, equivalence_signals

# Per-token cost proxy for the content-aware reuse-savings estimate. Mirrors the project-wide
# 4-chars-per-token heuristic (``byte_utils.approx_tokens``) so the estimate lines up with the rest
# of the cost ledger; kept local to keep this module import-light and ``byte_api``-free.
_CHARS_PER_TOKEN = 4

# Flat per-claim fallback used only when no claim carries any content text (e.g. digests rehydrated
# without bodies). Preserves today's ``len(safe) * 50`` magnitude so the estimate is never-worse for
# the legacy bodiless path.
_FLAT_SAVINGS_PER_CLAIM = 50

# The embedding second-chance pass reuses ONLY same-type claims (a paraphrased constraint may stand
# in for a constraint, never for a decision/output_section). These two types ARE eligible for the
# digest-exact safe path today, but a paraphrase of them changes the deliverable's wording, so they
# are deliberately excluded from the *paraphrase* rescue (precision-first, never-worse).
_SECOND_CHANCE_EXCLUDED_TYPES = frozenset({"decision", "output_section"})


def approx_tokens(text: str) -> int:
    """Cheap token-count proxy (≈4 chars/token), matching ``byte_utils.approx_tokens``.

    Local copy so this module imports nothing from ``byte_api`` and stays unit-testable in isolation.
    """
    if not text:
        return 0
    return max(1, (len(text) + _CHARS_PER_TOKEN - 1) // _CHARS_PER_TOKEN)


def _content_aware_savings(safe_claims: list[ByteClaim]) -> float:
    """Token-weighted reuse savings: the sum of approximate tokens across the claims that are safe to
    reuse, so reusing one long verified section is valued above reusing a one-word fact.

    Falls back to the legacy flat ``count * 50`` only when NO safe claim carries content text (the
    bodiless-digest path), so the estimate is content-aware when bodies exist and never-worse when
    they don't.
    """
    token_sum = sum(approx_tokens(c.content) for c in safe_claims if c.content)
    if token_sum > 0:
        return float(token_sum)
    return float(len(safe_claims) * _FLAT_SAVINGS_PER_CLAIM)


def _second_chance_similarity(
    new_content: str,
    cached_content: str,
    new_vec: list[float] | None,
    cached_vec: list[float] | None,
) -> tuple[float, bool]:
    """Similarity of a (new, cached) claim content pair for the second-chance reuse pass.

    Returns ``(similarity, used_embedding)``. Prefers real-embedding cosine when both vectors are
    present and non-degenerate; otherwise degrades to a lexical Jaccard over word sets — exactly the
    embedder-absent fallback the rest of the answer-change layer uses, so a model-less box still gets
    a (more conservative) paraphrase signal rather than nothing.
    """
    if new_vec and cached_vec:
        try:
            from byte_rag.embedder import cosine  # lazy + monkeypatchable in tests

            sim = float(cosine(new_vec, cached_vec))
        except Exception:
            sim = 0.0
        if sim > 0.0:
            return sim, True
    return _lexical_jaccard(new_content, cached_content), False


def _lexical_jaccard(left: str, right: str) -> float:
    """Word-set Jaccard in [0, 1]; 1.0 for two empty strings, 0.0 when exactly one is empty."""
    a = {w for w in left.lower().split() if w}
    b = {w for w in right.lower().split() if w}
    if not a and not b:
        return 1.0
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def _embed_claim_contents(contents: list[str]) -> list[list[float] | None]:
    """Embed claim contents in ONE batched call, degrading to all-``None`` when no local embedder is
    available (or the import/inference fails). Never raises on the request path."""
    if not contents:
        return []
    try:
        from byte_rag.embedder import embed_texts  # lazy + monkeypatchable in tests

        vectors = embed_texts(contents)
    except Exception:
        return [None] * len(contents)
    if vectors is None or len(vectors) != len(contents):
        return [None] * len(contents)
    return [vec if vec else None for vec in vectors]


@dataclass
class ByteChangeReport:
    same_work_class: bool
    changed_variables: list[str]
    invalidated_claims: list[str]
    safe_to_reuse: list[str]
    required_model_work: list[str]
    reuse_savings_estimate: float
    fingerprint_match_score: float
    # Equivalence signals computed against the cached source prompt (empty when no source text was
    # supplied). Surfaced so the caller / calibrator can rank borderline hits and so a HARD VETO is
    # auditable. JSON-safe dict; defaults to empty so existing constructions stay valid.
    equivalence: dict[str, Any] = field(default_factory=dict)
    # True when a critical semantic change (polarity flip / changed entity / changed number) forced
    # the answer to be treated as changed regardless of digest overlap. Veto only ever REDUCES reuse.
    semantic_veto: bool = False


def _message_texts(messages: list[dict[str, Any]]) -> list[str]:
    texts: list[str] = []
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str) and content.strip():
            texts.append(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    text = part.get("text", "")
                    if text:
                        texts.append(text)
    return texts


def detect_answer_changes(
    *,
    new_messages: list[dict[str, Any]],
    new_intent_class: str,
    new_fingerprint: ByteWorkFingerprint,
    existing_graph: ByteWorkGraph | None,
    existing_claims: list[ByteClaim],
    existing_source_text: str = "",
    calibrator: ReuseCalibrator | None = None,
    reuse_delta: float | None = None,
) -> ByteChangeReport:
    new_claims = extract_claims(
        _message_texts(new_messages), intent_class=new_intent_class
    )

    if existing_graph is None or not existing_claims:
        return ByteChangeReport(
            same_work_class=False,
            changed_variables=[],
            invalidated_claims=[c.claim_id for c in existing_claims],
            safe_to_reuse=[],
            required_model_work=[c.claim_id for c in new_claims],
            reuse_savings_estimate=0.0,
            fingerprint_match_score=0.0,
        )

    same_work_class = new_fingerprint.intent_hash == existing_graph.fingerprint

    if not same_work_class:
        return ByteChangeReport(
            same_work_class=False,
            changed_variables=[],
            invalidated_claims=[c.claim_id for c in existing_claims],
            safe_to_reuse=[],
            required_model_work=[c.claim_id for c in new_claims],
            reuse_savings_estimate=0.0,
            fingerprint_match_score=0.0,
        )

    # Semantic equivalence layer (precision-first). When the caller threads in the cached source
    # prompt text we compute interpretable signals between the new prompt and the cached one and
    # apply a HARD VETO on a critical change (polarity flip / changed entity / changed number). The
    # veto can only ever turn a would-be reuse into a regeneration — it NEVER enables a new reuse —
    # so it is never-worse on accuracy. Full back-compat: an empty ``existing_source_text`` skips the
    # whole block and the digest-exact behavior below is unchanged.
    equivalence: dict[str, Any] = {}
    veto = False
    if existing_source_text and existing_source_text.strip():
        new_prompt_text = "\n".join(_message_texts(new_messages))
        equivalence = equivalence_signals(
            new_prompt_text,
            existing_source_text,
            intent_class=new_intent_class,
        )
        veto = critical_change(equivalence)
        if veto:
            # Force "answer changed": nothing is safe to reuse and every new claim is model work, so
            # neither the full-section nor the partial-reuse path in the caller can fire. The work
            # class is still the same (it's the *answer* that changed, not the task), which keeps the
            # caller on the delta-required lane rather than a misleading full reset.
            changed = sorted(_veto_changed_variables(new_fingerprint, equivalence))
            return ByteChangeReport(
                same_work_class=True,
                changed_variables=changed,
                invalidated_claims=[c.claim_id for c in existing_claims],
                safe_to_reuse=[],
                required_model_work=[c.claim_id for c in new_claims]
                or [c.claim_id for c in existing_claims],
                reuse_savings_estimate=0.0,
                fingerprint_match_score=0.0,
                equivalence=equivalence,
                semantic_veto=True,
            )

    existing_by_id = {c.claim_id: c for c in existing_claims}
    existing_by_digest = {c.content_digest: c for c in existing_claims}
    new_by_id = {c.claim_id: c for c in new_claims}
    new_all_digests = {c.content_digest for c in new_claims}

    new_constraint_set = set(new_fingerprint.constraint_hashes)
    existing_constraint_set = {
        c.content_digest
        for c in existing_claims
        if c.claim_type not in {"decision", "output_section"}
    }

    changed_digests = new_constraint_set.symmetric_difference(existing_constraint_set)
    changed_variables = sorted(changed_digests)

    invalidated_ids: list[str] = []
    safe_ids: list[str] = []
    # Existing claims that failed the digest-exact test ONLY because their content digest is absent
    # from the new prompt (NOT because a determinant changed) are eligible for the embedding
    # second-chance pass below — a paraphrase may carry the same meaning. Determinant-invalidated
    # claims are never rescued: their dependency genuinely changed.
    rescue_candidates: list[ByteClaim] = []

    for claim in existing_claims:
        if claim.content_digest not in new_all_digests:
            invalidated_ids.append(claim.claim_id)
            if claim.claim_type not in _SECOND_CHANCE_EXCLUDED_TYPES and (claim.content or "").strip():
                rescue_candidates.append(claim)
            continue
        has_changed_det = False
        for det_id in claim.determinants:
            det_claim = existing_by_id.get(det_id)
            if det_claim is not None and det_claim.content_digest in changed_digests:
                has_changed_det = True
                break
        if has_changed_det:
            invalidated_ids.append(claim.claim_id)
            continue
        safe_ids.append(claim.claim_id)

    # Embedding second-chance reuse pass. For each digest-miss existing claim, find the best same-type
    # new claim by cosine (degrade to lexical Jaccard with no embedder) and PROMOTE it to safe-to-reuse
    # only if the calibrator clears it under the false-reuse budget. The calibrator's cold-start
    # boundary equals the incumbent 0.88, so with no learned history this pass reuses a paraphrase iff
    # its similarity clears 0.88 — strictly additive recall that can never reuse something the
    # digest-exact path would have (those are already in ``safe_ids``), so it's never-worse on the
    # claims it touches and gated for precision on the ones it adds.
    rescued = _second_chance_reuse(
        rescue_candidates=rescue_candidates,
        new_claims=new_claims,
        already_safe=set(safe_ids),
        calibrator=calibrator,
        reuse_delta=reuse_delta,
    )
    if rescued:
        rescued_set = set(rescued)
        safe_ids.extend(rescued)
        invalidated_ids = [cid for cid in invalidated_ids if cid not in rescued_set]

    work_ids: list[str] = []
    for new_claim in new_claims:
        if new_claim.content_digest not in existing_by_digest:
            work_ids.append(new_claim.claim_id)
            continue
        if new_claim.claim_type in {"decision", "output_section"}:
            has_invalidated_det = False
            for det_id in new_claim.determinants:
                det_claim = new_by_id.get(det_id)
                if det_claim is not None and det_claim.content_digest in changed_digests:
                    has_invalidated_det = True
                    break
            if has_invalidated_det:
                work_ids.append(new_claim.claim_id)

    intersection_size = len(new_constraint_set & existing_constraint_set)
    union_size = len(new_constraint_set | existing_constraint_set)
    jaccard = intersection_size / union_size if union_size else 1.0

    safe_claim_objs = [existing_by_id[cid] for cid in safe_ids if cid in existing_by_id]

    return ByteChangeReport(
        same_work_class=True,
        changed_variables=changed_variables,
        invalidated_claims=invalidated_ids,
        safe_to_reuse=safe_ids,
        required_model_work=work_ids,
        reuse_savings_estimate=_content_aware_savings(safe_claim_objs),
        fingerprint_match_score=jaccard,
        equivalence=equivalence,
        semantic_veto=False,
    )


def _second_chance_reuse(
    *,
    rescue_candidates: list[ByteClaim],
    new_claims: list[ByteClaim],
    already_safe: set[str],
    calibrator: ReuseCalibrator | None,
    reuse_delta: float | None,
) -> list[str]:
    """Embedding (cosine, lexical-degrade) second-chance reuse for digest-miss claims.

    For each candidate, pick the best same-type new claim by similarity and promote the candidate to
    safe-to-reuse iff the calibrator's :meth:`ReuseCalibrator.should_reuse` clears it under the
    false-reuse budget. Returns the list of promoted existing-claim ids (a subset of the candidates).

    Never-worse guarantees:
      * Only existing claims that the digest-exact path already discarded are considered, so this can
        never reuse something the exact path would have flagged as model work.
      * The calibrator gates every promotion. With no learned history the cold-start boundary equals
        the incumbent constant (0.88 at the default delta), so a sample-less deployment behaves like a
        fixed 0.88 paraphrase threshold rather than a new, looser rule.
      * Determinism: ``should_reuse(..., explore=0.0)`` disables the calibrator's exploratory decline
        so a clearing similarity always reuses (the explore path only ever *declines*, which would
        still be safe).
    """
    if not rescue_candidates:
        return []

    cal = calibrator if calibrator is not None else cold_start_calibrator()
    delta = reuse_delta

    # Group eligible new claims by type and embed every distinct content (candidates + new) in ONE
    # batched call. ``new_by_type`` carries (claim, vector) so the inner loop is vector arithmetic.
    eligible_new = [
        c for c in new_claims
        if c.claim_type not in _SECOND_CHANCE_EXCLUDED_TYPES and (c.content or "").strip()
    ]
    if not eligible_new:
        return []

    candidate_contents = [c.content for c in rescue_candidates]
    new_contents = [c.content for c in eligible_new]
    all_vectors = _embed_claim_contents(candidate_contents + new_contents)
    candidate_vecs = all_vectors[: len(rescue_candidates)]
    new_vecs = all_vectors[len(rescue_candidates):]

    new_by_type: dict[str, list[tuple[ByteClaim, list[float] | None]]] = {}
    for claim, vec in zip(eligible_new, new_vecs, strict=False):
        new_by_type.setdefault(claim.claim_type, []).append((claim, vec))

    promoted: list[str] = []
    for candidate, cand_vec in zip(rescue_candidates, candidate_vecs, strict=False):
        if candidate.claim_id in already_safe:
            continue
        pool = new_by_type.get(candidate.claim_type)
        if not pool:
            continue
        best_sim = 0.0
        for new_claim, new_vec in pool:
            sim, _ = _second_chance_similarity(
                candidate.content, new_claim.content, cand_vec, new_vec
            )
            if sim > best_sim:
                best_sim = sim
        if best_sim <= 0.0:
            continue
        should = (
            cal.should_reuse(best_sim, delta=delta, explore=0.0)
            if delta is not None
            else cal.should_reuse(best_sim, explore=0.0)
        )
        if should:
            promoted.append(candidate.claim_id)
    return promoted


def _veto_changed_variables(
    fingerprint: ByteWorkFingerprint, signals: dict[str, Any]
) -> list[str]:
    """Synthesize a ``changed_variables`` list for a vetoed report so downstream telemetry shows
    *why* reuse was blocked. Combines the new fingerprint's own constraint hashes (the things the
    prompt pins) with named markers for each critical signal that tripped the veto."""
    changed = list(fingerprint.constraint_hashes)
    if signals.get("polarity_flip"):
        changed.append("semantic:polarity_flip")
    if int(signals.get("entity_delta") or 0) > 0:
        changed.append("semantic:entity_delta")
    if int(signals.get("number_delta") or 0) > 0:
        changed.append("semantic:number_delta")
    return changed
