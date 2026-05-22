from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from byte_work_graph.engine import (
    ByteClaim,
    ByteWorkFingerprint,
    ByteWorkGraph,
    extract_claims,
)


@dataclass
class ByteChangeReport:
    same_work_class: bool
    changed_variables: list[str]
    invalidated_claims: list[str]
    safe_to_reuse: list[str]
    required_model_work: list[str]
    reuse_savings_estimate: float
    fingerprint_match_score: float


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

    for claim in existing_claims:
        if claim.content_digest not in new_all_digests:
            invalidated_ids.append(claim.claim_id)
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

    return ByteChangeReport(
        same_work_class=True,
        changed_variables=changed_variables,
        invalidated_claims=invalidated_ids,
        safe_to_reuse=safe_ids,
        required_model_work=work_ids,
        reuse_savings_estimate=float(len(safe_ids) * 50),
        fingerprint_match_score=jaccard,
    )