"""Pillar 3 round-2 wiring — groundwire, coprocessor, immune, lexicon hooks.

Three seams, called from :mod:`byte_api.services` with everything best-effort and
exception-suppressed (a round-2 failure can never affect a request):

  * :func:`round2_prefill`     — pre-call: grounding contract, computed facts, vaccine
                                 line, macro offer (suffix SYSTEM messages; the
                                 compressor never touches system role).
  * :func:`round2_expand_answer` — post-call, BEFORE verification: lexicon macro
                                 expansion (the verifier judges the full answer).
  * :func:`round2_fold_outcome` — post-verdict: immune stats fold, antibody distill
                                 from a successful salvage patch, lexicon mining of
                                 verified answers + compliance folds.

The groundwire audit/restore rung is a pure-engine call made inline by the services
repair ladder (it needs the re-verify callables in scope there).

Every layer: env MODE (off|shadow|active) is the operator ceiling; the org column is
the per-org opt-out; SHADOW computes and stamps metrics but never mutates anything.
"""

from __future__ import annotations

import contextlib
from typing import Any

from byte_coprocessor.engine import CoprocessorPolicy, compute_facts, detect_computables, facts_suffix
from byte_groundwire.engine import GroundwirePolicy, extract_anchor_set, grounding_contract
from byte_immune.engine import (
    AntibodyRule,
    ImmunePolicy,
    ImmuneStats,
    antibody_from_patch,
    failure_signature,
    fold_outcome,
    immune_scope,
    should_vaccinate,
    vaccine_line,
)
from byte_lexicon.engine import (
    LexiconPolicy,
    deserialize_motifs,
    expand_macros,
    fold_compliance,
    lexicon_scope,
    mine_motifs,
    offer_block,
    serialize_motifs,
)
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from .config import get_settings
from .crypto import decrypt_text, encrypt_text
from .models import ByteImmuneRule, ByteImmuneStat, ByteLexiconMotif


def _read_motifs(payload: str) -> list[Any]:
    """Motif rows hold VERIFIED answer sentences — encrypted at rest like the answers
    they came from. Legacy/plain payloads still parse (decrypt falls through)."""
    try:
        return deserialize_motifs(decrypt_text(payload))
    except Exception:
        return deserialize_motifs(payload)


def _write_motifs(motifs: list[Any]) -> str:
    return encrypt_text(serialize_motifs(motifs))


def _policies(optimizations: dict[str, Any]) -> dict[str, Any]:
    settings = get_settings()
    return {
        "groundwire": GroundwirePolicy(mode=settings.groundwire_mode, org_enabled=bool(optimizations.get("grounding_contract", True))),
        "coprocessor": CoprocessorPolicy(mode=settings.coprocessor_mode, org_enabled=bool(optimizations.get("deterministic_coprocessor", True))),
        "immune": ImmunePolicy(mode=settings.immune_mode, org_enabled=bool(optimizations.get("immune_memory", True))),
        "lexicon": LexiconPolicy(mode=settings.lexicon_mode, org_enabled=bool(optimizations.get("lexicon_macros", True))),
    }


def _injected_source_text(messages: list[dict[str, Any]]) -> str:
    """The gateway-injected source blocks ("[Attached file:" ...) across the transcript."""
    parts: list[str] = []
    for message in messages:
        content = message.get("content")
        text = content if isinstance(content, str) else ""
        if "[Attached file:" in text:
            start = text.index("[Attached file:")
            parts.append(text[start:])
    return "\n\n".join(parts)


def _round2_scope(optimizations: dict[str, Any], model_ref: str) -> str:
    work_class = str(optimizations.get("work_class_hash") or optimizations.get("intent_class") or "")
    return immune_scope(model_ref, work_class)


async def round2_prefill(
    session: AsyncSession,
    *,
    question: str,
    messages: list[dict[str, Any]],
    optimizations: dict[str, Any],
    org_id: int,
    model_ref: str,
) -> list[dict[str, Any]]:
    """Pre-call suffixes. Returns the (possibly extended) message list."""
    try:
        policies = _policies(optimizations)
        suffixes: list[str] = []
        metrics: dict[str, Any] = {}

        # Groundwire: anchors from the INJECTED source only.
        ground = policies["groundwire"]
        if ground.engaged:
            source = _injected_source_text(messages)
            anchors = extract_anchor_set(source) if source else []
            if anchors:
                contract = grounding_contract(anchors)
                optimizations["groundwire_anchors"] = [
                    {"kind": anchor.kind, "span": anchor.span, "mantissa": anchor.mantissa} for anchor in anchors
                ]
                metrics["groundwire"] = {
                    "status": "contract_injected" if (ground.active and contract) else "shadow_anchored",
                    "anchors": len(anchors),
                    "contract_tokens": len(contract) // 4,
                }
                if ground.active and contract:
                    suffixes.append(contract)
            else:
                metrics["groundwire"] = {"status": "no_anchors", "anchors": 0}

        # Coprocessor: literal computables from the QUESTION.
        copro = policies["coprocessor"]
        if copro.engaged and question:
            facts, disagreements = compute_facts(detect_computables(question))
            if facts or disagreements:
                suffix = facts_suffix(facts)
                metrics["coprocessor"] = {
                    "status": "facts_injected" if (copro.active and suffix) else ("shadow_computed" if facts else "disagreement_only"),
                    "facts": len(facts),
                    "disagreements": disagreements,
                }
                if copro.active and suffix:
                    suffixes.append(suffix)
                    # Computed facts double as groundwire anchors: a model that
                    # contradicts one trips the free restore rung.
                    extra = optimizations.setdefault("groundwire_anchors", [])
                    for fact in facts:
                        rendered_value = fact.rendered.split("=", 1)[-1].strip()
                        if rendered_value:
                            extra.append({"kind": "computed_fact", "span": rendered_value, "mantissa": ""})

        # Immune vaccine: EV-gated single line per recurring signature.
        immune = policies["immune"]
        if immune.engaged:
            scope = _round2_scope(optimizations, model_ref)
            rows = (
                await session.execute(
                    select(ByteImmuneStat).where(ByteImmuneStat.org_id == org_id, ByteImmuneStat.scope == scope)
                )
            ).scalars().all()
            lines: list[str] = []
            vaccinated_signatures: list[str] = []
            for row in rows:
                stats = ImmuneStats.from_dict(_json_dict(row.stats_json))
                if should_vaccinate(stats):
                    line = vaccine_line(row.signature)
                    if line:
                        lines.append(line)
                        vaccinated_signatures.append(str(row.signature))
                if len(lines) >= 2:
                    break
            if lines:
                metrics["immune"] = {"status": "vaccinated" if immune.active else "shadow_would_vaccinate", "lines": len(lines)}
                optimizations["immune_vaccinated"] = bool(immune.active)
                if immune.active:
                    # Which signatures actually carried a line — the fold needs this to
                    # attribute vaccinated outcomes (and false positives) per signature.
                    optimizations["immune_vaccinated_signatures"] = vaccinated_signatures
                    suffixes.append("[Byte guidance] " + " ".join(lines))

        # Lexicon offer: at most three verified motifs for this scope.
        lexicon = policies["lexicon"]
        if lexicon.engaged:
            scope = lexicon_scope(model_ref, str(optimizations.get("work_class_hash") or optimizations.get("intent_class") or ""))
            row = (
                await session.execute(
                    select(ByteLexiconMotif).where(ByteLexiconMotif.org_id == org_id, ByteLexiconMotif.scope == scope).limit(1)
                )
            ).scalar_one_or_none()
            motifs = _read_motifs(row.motifs_json) if row else []
            block, offered = offer_block(motifs)
            if offered:
                metrics["lexicon"] = {"status": "offered" if lexicon.active else "shadow_would_offer", "motifs": len(offered)}
                optimizations["lexicon_offered"] = [motif.model_dump() for motif in offered]
                optimizations["lexicon_scope"] = scope
                # Compliance may only fold when the model actually SAW the offer:
                # shadow would-offers must not decay motifs toward delisting.
                optimizations["lexicon_offer_injected"] = bool(lexicon.active and block)
                if lexicon.active and block:
                    suffixes.append(block)

        if metrics:
            optimizations["round2_metrics"] = metrics
        if suffixes:
            return [*messages, {"role": "system", "content": "\n\n".join(suffixes)}]
        return messages
    except Exception:
        return messages


def round2_expand_answer(content: str, optimizations: dict[str, Any]) -> str:
    """Lexicon macro expansion — BEFORE verification/caching/billing accounting.

    Expansion text is GATEWAY-AUTHORED: ``lexicon_expanded_tokens`` is stamped so the
    compare divergence guard can subtract it from cross-lane token math. An unknown
    marker is surfaced (and counted) — the caller treats it as a failed contract.
    """
    try:
        offered_bodies = optimizations.get("lexicon_offered") or []
        if not offered_bodies or "[[byte:" not in (content or ""):
            return content
        from byte_lexicon.engine import LexiconMotif

        offered = [LexiconMotif.from_dict(body) for body in offered_bodies if isinstance(body, dict)]
        policy = _policies(optimizations)["lexicon"]
        expanded, expanded_tokens, unknown, used_ids = expand_macros(content, offered)
        if unknown:
            optimizations["lexicon_unknown_markers"] = unknown
        if not policy.active:
            optimizations.setdefault("round2_metrics", {})["lexicon_expand"] = {"status": "shadow_markers_seen", "tokens": expanded_tokens}
            return content
        if expanded_tokens:
            optimizations["lexicon_expanded_tokens"] = expanded_tokens
            # Only the motifs whose markers actually expanded earn compliance credit.
            optimizations["lexicon_used_ids"] = used_ids
            optimizations.setdefault("round2_metrics", {})["lexicon_expand"] = {"status": "expanded", "tokens": expanded_tokens}
        return expanded
    except Exception:
        return content


async def round2_fold_outcome(
    session: AsyncSession,
    *,
    optimizations: dict[str, Any],
    org_id: int,
    model_ref: str,
    content: str,
    verification_failures: list[Any],
    quality_passed: bool,
    salvage_original: str = "",
    salvage_repaired: str = "",
) -> None:
    """Post-verdict folds: immune stats (+ antibody distill) and lexicon mining/compliance."""
    try:
        policies = _policies(optimizations)
        immune = policies["immune"]
        if immune.engaged:
            signature = failure_signature(verification_failures)
            scope = _round2_scope(optimizations, model_ref)
            rows = (
                await session.execute(
                    select(ByteImmuneStat).where(ByteImmuneStat.org_id == org_id, ByteImmuneStat.scope == scope)
                )
            ).scalars().all()
            by_signature = {str(row.signature): row for row in rows}
            if signature and signature not in by_signature:
                row = ByteImmuneStat(org_id=org_id, scope=scope, signature=signature)
                session.add(row)
                by_signature[signature] = row
            # EVERY outcome folds into EVERY tracked signature of the scope —
            # failed only for the matching one. Folding failures alone pinned
            # the EWMA at 1.0 and made the recurrence-rate floor dead.
            vaccinated_signatures = {str(item) for item in (optimizations.get("immune_vaccinated_signatures") or [])}
            for tracked_signature, row in by_signature.items():
                stats = ImmuneStats.from_dict(_json_dict(row.stats_json))
                fold_outcome(
                    stats,
                    failed=(tracked_signature == signature),
                    was_vaccinated=tracked_signature in vaccinated_signatures,
                )
                row.stats_json = _json_dumps(stats.model_dump())
            # A successful salvage patch distills into a DORMANT antibody rule.
            if signature and salvage_original and salvage_repaired:
                rule = antibody_from_patch(signature, salvage_original, salvage_repaired)
                if rule is not None:
                    rule_row = (
                        await session.execute(
                            select(ByteImmuneRule)
                            .where(ByteImmuneRule.org_id == org_id, ByteImmuneRule.scope == scope, ByteImmuneRule.signature == signature)
                            .limit(1)
                        )
                    ).scalar_one_or_none()
                    if rule_row is None:
                        rule_row = ByteImmuneRule(org_id=org_id, scope=scope, signature=signature)
                        session.add(rule_row)
                    rule_row.rule_json = _json_dumps(rule.model_dump())

        lexicon = policies["lexicon"]
        if lexicon.engaged and quality_passed and content.strip():
            scope = str(optimizations.get("lexicon_scope") or lexicon_scope(model_ref, str(optimizations.get("work_class_hash") or optimizations.get("intent_class") or "")))
            row = (
                await session.execute(
                    select(ByteLexiconMotif).where(ByteLexiconMotif.org_id == org_id, ByteLexiconMotif.scope == scope).limit(1)
                )
            ).scalar_one_or_none()
            motifs = _read_motifs(row.motifs_json) if row else []
            offered_bodies = optimizations.get("lexicon_offered") or []
            mine_text = content
            # Compliance folds ONLY for offers the model actually received: a shadow
            # would-offer was never in the prompt, so used=False there would delist
            # motifs before the layer ever activates. Credit goes per expanded marker.
            if offered_bodies and bool(optimizations.get("lexicon_offer_injected")):
                from byte_lexicon.engine import LexiconMotif

                used_ids = {str(item) for item in (optimizations.get("lexicon_used_ids") or [])}
                by_id = {motif.motif_id: motif for motif in motifs}
                for body in offered_bodies:
                    offered_motif = LexiconMotif.from_dict(body) if isinstance(body, dict) else None
                    if offered_motif is None:
                        continue
                    live = by_id.get(offered_motif.motif_id)
                    if live is not None:
                        fold_compliance(live, used=offered_motif.motif_id in used_ids)
                    # Mine the PRE-expansion answer: a just-expanded marker injects the
                    # motif's OWN text back into content, which would re-inflate that
                    # motif's count off gateway-authored output, not organic regeneration.
                    if offered_motif.motif_id in used_ids and offered_motif.text:
                        mine_text = mine_text.replace(offered_motif.text, " ")
            motifs = mine_motifs([mine_text], existing=motifs)
            if row is None:
                row = ByteLexiconMotif(org_id=org_id, scope=scope)
                session.add(row)
            row.motifs_json = _write_motifs(motifs)
        with contextlib.suppress(Exception):
            await session.flush()
    except Exception as exc:  # pragma: no cover - observability for a suppressed path
        optimizations.setdefault("round2_metrics", {})["fold_error"] = f"{type(exc).__name__}: {exc}"[:160]
        return


def load_antibody_rule(payload: str) -> AntibodyRule | None:
    body = _json_dict(payload)
    return AntibodyRule.from_dict(body) if body else None


def _json_dict(payload: str | None) -> dict[str, Any]:
    import json

    try:
        body = json.loads(payload or "{}")
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}
    return body if isinstance(body, dict) else {}


def _json_dumps(body: dict[str, Any]) -> str:
    import json

    return json.dumps(body, sort_keys=True)


__all__ = ["load_antibody_rule", "round2_expand_answer", "round2_fold_outcome", "round2_prefill"]
