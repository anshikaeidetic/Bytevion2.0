from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

# Per-type priors for claim salience: how load-bearing a claim of each type is for the *answer*.
# Decisions (the imperative the answer must satisfy) and the output sections / signatures that carry
# the deliverable itself rank highest; constraints that pin the answer rank next; raw facts / evidence
# / urls are supporting material and rank lowest. The values are a fixed, auditable ordering — they
# are RELATIVE weights only (a tiebreak input), never a gate. An unknown type falls to a neutral
# midpoint so a future claim type is never silently dropped to the bottom.
_SALIENCE_TYPE_PRIOR: dict[str, float] = {
    "decision": 1.0,
    "output_section": 0.95,
    "signature": 0.85,
    "constraint": 0.8,
    "fact": 0.55,
    "evidence": 0.5,
}
_SALIENCE_DEFAULT_TYPE_PRIOR = 0.6

# Each resolved determinant a claim depends on makes it more load-bearing (it sits downstream of more
# of the prompt), but with diminishing returns so a claim that happens to reference many earlier
# claims can't dominate purely on edge count. Coverage = 1 + ln(1 + n_determinants).
# A claim with no determinants keeps coverage 1.0 (neutral), so adding determinants only ever raises
# salience — it can never push a determinant-free claim below where it sits today.
_SALIENCE_DET_WEIGHT = 1.0

# Length contributes on a log scale (substance, not raw size) and is bounded so a single very long
# claim can't crowd out everything shorter. ~`_SALIENCE_LEN_DIVISOR` chars ≈ one length-unit.
_SALIENCE_LEN_DIVISOR = 48.0
_SALIENCE_LEN_CAP = 3.0


@dataclass
class ByteClaim:
    claim_id: str
    claim_type: str
    content_digest: str
    source_messages: list[str]
    determinants: list[str]
    output_contract: str | None
    created_at: str
    content: str = ""
    reuse_count: int = 0
    last_verified_at: str = ""


@dataclass
class ByteWorkGraph:
    graph_id: str
    org_id: int
    alias: str
    claims: list[ByteClaim]
    fingerprint: str


@dataclass
class ByteWorkFingerprint:
    intent_hash: str
    constraint_hashes: list[str]
    output_contract_hash: str
    model_ref: str
    alias: str


_claim_extractor: Callable | None = None


def _sha256(data: str) -> str:
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _canonicalize(content: str) -> str:
    return content.strip().lower()


def _make_claim_id(content: str, claim_type: str) -> str:
    return _sha256(content + claim_type)[:16]


def _make_content_digest(content: str) -> str:
    return _sha256(_canonicalize(content))[:32]


def build_claim(
    content: str,
    claim_type: str,
    source_hashes: list[str],
    output_contract: str | None,
    created_at: str,
) -> ByteClaim:
    return ByteClaim(
        claim_id=_make_claim_id(content, claim_type),
        claim_type=claim_type,
        content_digest=_make_content_digest(content),
        source_messages=list(source_hashes),
        determinants=[],
        output_contract=output_contract,
        created_at=created_at,
        content=content,
    )


def _resolve_determinants(
    content: str,
    existing_claims: list[ByteClaim],
    reference_pattern: re.Pattern[str],
) -> list[str]:
    if not reference_pattern.search(content):
        return []
    if not existing_claims:
        return []
    matched: list[str] = []
    for claim in reversed(existing_claims):
        matched.append(claim.claim_id)
        if len(matched) >= 3:
            break
    return matched


def _is_duplicate(content: str, claim_type: str, claims: list[ByteClaim]) -> bool:
    cid = _make_claim_id(content, claim_type)
    return any(c.claim_id == cid for c in claims)


def extract_claims(
    messages: list[str],
    *,
    intent_class: str,
    output_contract: str | None = None,
) -> list[ByteClaim]:
    claims: list[ByteClaim] = []
    source_hashes = [_sha256(msg) for msg in messages]
    now = datetime.now(UTC).isoformat()
    combined = "\n".join(messages)

    reference_pattern = re.compile(r"\b(above|previous|earlier)\b", re.IGNORECASE)

    for match in re.finditer(r'"([^"]+)"|`([^`]+)`', combined):
        content = match.group(1) or match.group(2)
        claim = build_claim(content, "constraint", source_hashes, output_contract, now)
        claim.determinants = _resolve_determinants(content, claims, reference_pattern)
        claims.append(claim)

    # Fact claims keep their currency symbol + magnitude suffix ("$4.2M", "€3bn") so the
    # claim text round-trips through the verifier's quantity parser exactly like the
    # answer text does. The old bare \d+\.\d+ stripped "$4.2M" down to "4.2", which the
    # numeric verifier then parsed as a unitless 4.2 and failed against the answer's own
    # 4.2e6 currency figure (value_absent on a CORRECT answer).
    for match in re.finditer(r"[$€£¥₹]?\d[\d,]*\.\d+\s?(?:[KkMmBbTt][nN]?(?![A-Za-z]))?|\d{4}-\d{2}-\d{2}", combined):
        content = match.group(0).strip()
        if _is_duplicate(content, "fact", claims):
            continue
        claim = build_claim(content, "fact", source_hashes, output_contract, now)
        claim.determinants = _resolve_determinants(content, claims, reference_pattern)
        claims.append(claim)

    for match in re.finditer(r"^#{2,3}\s+(.+)$", combined, re.MULTILINE):
        content = match.group(1).strip()
        claim = build_claim(content, "output_section", source_hashes, output_contract, now)
        claim.determinants = _resolve_determinants(content, claims, reference_pattern)
        claims.append(claim)

    for match in re.finditer(r"```(\w*)\n(.*?)```", combined, re.DOTALL):
        lang = match.group(1)
        code = match.group(2)
        first_line = code.split("\n")[0].strip() if code.strip() else (lang or "code")
        sig_match = re.match(r"(?:def|function|fn|pub)\s+\w+\s*\(", first_line)
        content = sig_match.group(0) if sig_match else first_line
        claim = build_claim(content, "signature", source_hashes, output_contract, now)
        claim.determinants = _resolve_determinants(content, claims, reference_pattern)
        claims.append(claim)

    imperative_re = re.compile(
        r"(?:^|[.!?]\s+)(provide|list|compare|analyze|summarize|explain|describe|create|generate|implement|write|build|design|optimize|refactor|debug|fix|test)\b",
        re.IGNORECASE,
    )
    for match in imperative_re.finditer(combined):
        start = match.start()
        end = combined.find("\n", start)
        if end == -1:
            end = min(start + 120, len(combined))
        content = combined[start:end].strip()
        if _is_duplicate(content, "decision", claims):
            continue
        claim = build_claim(content, "decision", source_hashes, output_contract, now)
        claim.determinants = _resolve_determinants(content, claims, reference_pattern)
        claims.append(claim)

    for match in re.finditer(r"https?://[^\s<>\"\')\]]+", combined):
        content = match.group(0)
        claim = build_claim(content, "evidence", source_hashes, output_contract, now)
        claim.determinants = _resolve_determinants(content, claims, reference_pattern)
        claims.append(claim)

    return claims


def build_work_graph(
    claims: list[ByteClaim],
    *,
    org_id: int = 0,
    alias: str = "",
) -> ByteWorkGraph:
    sorted_ids = sorted(c.claim_id for c in claims)
    graph_id = _sha256("".join(sorted_ids))[:16]
    fingerprint = _compute_fingerprint_str(claims)
    return ByteWorkGraph(
        graph_id=graph_id,
        org_id=org_id,
        alias=alias,
        claims=claims,
        fingerprint=fingerprint,
    )


def _compute_fingerprint_str(claims: list[ByteClaim]) -> str:
    sorted_ids = sorted(c.claim_id for c in claims)
    intent_ids = "".join(c.claim_id for c in claims if c.claim_type == "decision")
    data = "".join(sorted_ids) + intent_ids
    return _sha256(data)


def compute_fingerprint(graph: ByteWorkGraph) -> str:
    return _compute_fingerprint_str(graph.claims)


def _build_fingerprint(graph: ByteWorkGraph) -> ByteWorkFingerprint:
    constraint_hashes = [c.content_digest for c in graph.claims if c.claim_type == "constraint"]
    fact_hashes = [c.content_digest for c in graph.claims if c.claim_type == "fact"]
    evidence_hashes = [c.content_digest for c in graph.claims if c.claim_type == "evidence"]
    signature_hashes = [c.content_digest for c in graph.claims if c.claim_type == "signature"]
    decision_claims = [c for c in graph.claims if c.claim_type == "decision"]
    output_claims = [c for c in graph.claims if c.claim_type == "output_section"]

    all_other_hashes = fact_hashes + evidence_hashes + signature_hashes
    all_hashes = constraint_hashes + all_other_hashes + [c.content_digest for c in decision_claims] + [c.content_digest for c in output_claims]

    intent_hash = _sha256("".join(c.content_digest for c in decision_claims)) if decision_claims else ""
    output_contract_hash = _sha256("".join(c.content_digest for c in output_claims)) if output_claims else ""

    return ByteWorkFingerprint(
        intent_hash=intent_hash,
        constraint_hashes=all_hashes,
        output_contract_hash=output_contract_hash,
        model_ref="",
        alias=graph.alias,
    )


def find_reusable_claims(
    new_graph: ByteWorkGraph,
    existing_graph: ByteWorkGraph,
) -> list[str]:
    new_fingerprint = _build_fingerprint(new_graph)
    invalidated_ids = set(find_invalidated_claims(new_fingerprint, existing_graph.claims))

    new_digests = {c.content_digest for c in new_graph.claims}
    reusable: list[str] = []
    for claim in existing_graph.claims:
        if claim.content_digest not in new_digests:
            continue
        if any(det in invalidated_ids for det in claim.determinants):
            continue
        reusable.append(claim.claim_id)
    return reusable


def find_invalidated_claims(
    new_fingerprint: ByteWorkFingerprint,
    existing_claims: list[ByteClaim],
) -> list[str]:
    valid_digests: set[str] = set(new_fingerprint.constraint_hashes)
    valid_digests.add(new_fingerprint.intent_hash)
    valid_digests.add(new_fingerprint.output_contract_hash)
    valid_digests.discard("")

    invalidated: list[str] = []
    for claim in existing_claims:
        if claim.content_digest not in valid_digests:
            invalidated.append(claim.claim_id)
            continue
        for det_id in claim.determinants:
            det_claim = next(
                (c for c in existing_claims if c.claim_id == det_id),
                None,
            )
            if det_claim is not None and det_claim.content_digest not in valid_digests:
                invalidated.append(claim.claim_id)
                break
    return invalidated


def claim_salience(claim: ByteClaim, *, difficulty: float | None = None) -> float:
    """How load-bearing a claim is, in (0, ∞) — higher means "verify / keep this first".

    Salience is a product of independent, interpretable factors:

      * **type prior** — decisions and the deliverable's own sections/signatures matter more than raw
        facts or evidence (see :data:`_SALIENCE_TYPE_PRIOR`).
      * **determinant coverage** — ``1 + ln(1 + n_determinants)``: a claim that sits downstream of more
        of the prompt is more consequential, with diminishing returns. A determinant-free claim keeps
        coverage ``1.0`` so adding determinants can only ever raise its score.
      * **length** — a bounded log of the claim's content size (substance, not raw bulk).
      * **difficulty** (optional) — when the caller passes a difficulty signal in ``[0, 1]``
        (e.g. ``byte_reasoning_difficulty``) it scales salience in ``[1, 2]`` so harder work is
        verified earlier; ``None`` leaves it neutral (``1.0``).

    This function is **pure** and side-effect-free: the caller sorts claims by ``claim_salience``
    DESCENDING with a *stable* sort before applying the ``[:96]`` / ``[:64]`` caps, so the most
    load-bearing claims survive truncation instead of whichever happened to be discovered first. Equal
    salience preserves the incumbent discovery order (Python's stable sort), so when every claim scores
    the same the slice is byte-identical to today — never-worse by construction.
    """
    type_prior = _SALIENCE_TYPE_PRIOR.get(claim.claim_type, _SALIENCE_DEFAULT_TYPE_PRIOR)

    n_determinants = len(claim.determinants or [])
    determinant_coverage = 1.0 + _SALIENCE_DET_WEIGHT * math.log1p(max(0, n_determinants))

    content = claim.content or ""
    length_factor = 1.0 + min(_SALIENCE_LEN_CAP, math.log1p(len(content) / _SALIENCE_LEN_DIVISOR))

    difficulty_factor = 1.0
    if difficulty is not None:
        try:
            d = float(difficulty)
        except (TypeError, ValueError):
            d = 0.0
        if d < 0.0:
            d = 0.0
        elif d > 1.0:
            d = 1.0
        difficulty_factor = 1.0 + d

    return type_prior * determinant_coverage * length_factor * difficulty_factor


def rank_claims_by_salience(
    claims: list[ByteClaim], *, difficulty: float | None = None
) -> list[ByteClaim]:
    """Return ``claims`` ordered by :func:`claim_salience` descending, stably.

    Convenience for the caller's pre-cap reorder. Python's ``sorted`` is stable, so claims of equal
    salience keep their original relative (discovery) order — the never-worse guarantee. Pure: returns
    a new list and never mutates the input.
    """
    return sorted(claims, key=lambda c: claim_salience(c, difficulty=difficulty), reverse=True)


def set_claim_extractor(
    extractor_fn: Callable[[list[str], str, str | None], Coroutine[Any, Any, list[ByteClaim]]] | None,
) -> None:
    global _claim_extractor
    _claim_extractor = extractor_fn
