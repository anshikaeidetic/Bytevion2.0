from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Coroutine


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
    now = datetime.now(timezone.utc).isoformat()
    combined = "\n".join(messages)

    reference_pattern = re.compile(r"\b(above|previous|earlier)\b", re.IGNORECASE)

    for match in re.finditer(r'"([^"]+)"|`([^`]+)`', combined):
        content = match.group(1) or match.group(2)
        claim = build_claim(content, "constraint", source_hashes, output_contract, now)
        claim.determinants = _resolve_determinants(content, claims, reference_pattern)
        claims.append(claim)

    for match in re.finditer(r"\d+\.\d+|\d{4}-\d{2}-\d{2}", combined):
        content = match.group(0)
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


def set_claim_extractor(
    extractor_fn: Callable[[list[str], str, str | None], Coroutine[Any, Any, list[ByteClaim]]] | None,
) -> None:
    global _claim_extractor
    _claim_extractor = extractor_fn
