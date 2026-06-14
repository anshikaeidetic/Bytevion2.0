"""Byte Immune — per-workload failure-signature memory: VACCINES and ANTIBODIES.

THE PROBLEM: the same (org, model, work-class) hits the same verifier failure again and
again — the model always wraps JSON in a fence for one workload, always drops a required
term for another. Today every recurrence pays the repair ladder (or a salvage call) anew;
nothing remembers that THIS workload fails THIS way.

THE MECHANISM (two arms, both bounded and typed):

1. VACCINE (pre-call, EV-gated): typed verifier failures fold into per-scope EWMAs
   (:func:`fold_outcome` over :class:`ImmuneStats`, scope = model_ref_hash:work_class_hash).
   When a signature's recurrence clears the EV gate (:func:`should_vaccinate` — rate AND
   sample floors), ONE fixed-template line (:func:`vaccine_line`) is appended to the
   system suffix: "Return raw JSON without a code fence." — a few tokens that pre-empt a
   paid repair. The taxonomy is FIXED; an unknown failure kind never vaccinates.

2. ANTIBODY (post-call, free rung-0i): when a PAID salvage repaired an answer with a
   patch of at most two literal find->replace ops, the ops are distilled into an
   :class:`AntibodyRule`. The rule stays DORMANT until the same signature recurs and the
   rule's replay (:func:`apply_antibody` + the caller's FULL re-verification) keeps three
   consecutive times; then it is ARMED and replays as a free repair rung before any paid
   rung. A rule whose keep-EWMA drops below 0.9 is auto-RETIRED. Rules are literal string
   surgery only — no model call, cost 0.

HONESTY: an immune win is booked as the ABSENCE of byte_extra repair spend (the salvage /
escalation calls that no longer happen) — never as a savings row. The vaccine tokens ride
tokens_in as real spend.

Shadow-first: BYTE_IMMUNE_MODE defaults to "shadow" (fold stats + log would-vaccinate /
would-replay, never inject or mutate). Org column ``immune_memory_enabled`` (0106).
Kill criteria: vaccine false-positive (a vaccinated request whose answer then fails the
SAME signature) rate > 2%; armed-rule keep-rate < 0.9 retires the rule automatically.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any

# The FIXED failure taxonomy. Keys are the verifier's typed failure keywords (plus the
# quality gate's structural states); anything outside this map never vaccinates.
_SIGNATURES: dict[str, str] = {
    "arithmetic": "arithmetic",
    "value_absent": "value_absent",
    "citation_ungrounded": "citation_ungrounded",
    "json_invalid": "json_invalid",
    "json_schema": "json_schema",
    "fence_unclosed": "fence_unclosed",
    "code_fence": "fence_unclosed",
    "required_terms": "required_term_missing",
    "required_term_missing": "required_term_missing",
    "unit_stripped": "unit_stripped",
    "magnitude_mismatch": "unit_stripped",
}

# One fixed vaccine line per signature. Extend by adding rows, never free text.
_VACCINES: dict[str, str] = {
    "json_invalid": "Return raw, valid JSON only - no code fence, no surrounding prose.",
    "json_schema": "Match the requested JSON schema exactly; include every required key.",
    "fence_unclosed": "Close every markdown code fence you open.",
    "required_term_missing": "Address every named item from the request explicitly.",
    "value_absent": "When you state a figure, copy its exact value from the source.",
    "arithmetic": "Recheck each arithmetic result digit by digit before stating it.",
    "citation_ungrounded": "Cite only URLs that appear in the provided context.",
    "unit_stripped": "Keep every figure's unit and magnitude exactly as the source writes it.",
}

_EWMA_ALPHA = 0.3
_VACCINE_RATE_FLOOR = 0.25
_VACCINE_MIN_SAMPLES = 5
_VACCINE_FP_KILL_RATE = 0.02  # documented kill criterion: vaccinated false-positive rate
_ARM_CONSECUTIVE_KEEPS = 3
_RETIRE_KEEP_EWMA = 0.9
_MAX_RULE_OPS = 2


@dataclass
class ImmuneStats:
    """Per-(scope, signature) EWMAs. Serializable via dict round-trip."""

    seen: int = 0
    failure_ewma: float = 0.0
    vaccinated: int = 0
    vaccinated_failures: int = 0

    def model_dump(self) -> dict[str, Any]:
        return {
            "seen": self.seen,
            "failure_ewma": round(self.failure_ewma, 6),
            "vaccinated": self.vaccinated,
            "vaccinated_failures": self.vaccinated_failures,
        }

    @classmethod
    def from_dict(cls, body: dict[str, Any]) -> ImmuneStats:
        return cls(
            seen=int(body.get("seen") or 0),
            failure_ewma=float(body.get("failure_ewma") or 0.0),
            vaccinated=int(body.get("vaccinated") or 0),
            vaccinated_failures=int(body.get("vaccinated_failures") or 0),
        )


@dataclass
class AntibodyRule:
    signature: str
    ops: list[tuple[str, str]]          # literal (find, replace) pairs, <= 2
    consecutive_keeps: int = 0
    armed: bool = False
    keep_ewma: float = 1.0
    retired: bool = False
    replays: int = 0

    def model_dump(self) -> dict[str, Any]:
        return {
            "signature": self.signature,
            "ops": [list(op) for op in self.ops],
            "consecutive_keeps": self.consecutive_keeps,
            "armed": self.armed,
            "keep_ewma": round(self.keep_ewma, 6),
            "retired": self.retired,
            "replays": self.replays,
        }

    @classmethod
    def from_dict(cls, body: dict[str, Any]) -> AntibodyRule:
        return cls(
            signature=str(body.get("signature") or ""),
            ops=[(str(pair[0]), str(pair[1])) for pair in (body.get("ops") or []) if isinstance(pair, list | tuple) and len(pair) == 2],
            consecutive_keeps=int(body.get("consecutive_keeps") or 0),
            armed=bool(body.get("armed")),
            keep_ewma=float(body.get("keep_ewma") or 1.0),
            retired=bool(body.get("retired")),
            replays=int(body.get("replays") or 0),
        )


@dataclass(frozen=True)
class ImmunePolicy:
    mode: str = "shadow"
    org_enabled: bool = True

    @property
    def engaged(self) -> bool:
        return self.mode in {"shadow", "active"} and self.org_enabled

    @property
    def active(self) -> bool:
        return self.mode == "active" and self.org_enabled


def immune_scope(model_ref: str, work_class_hash: str) -> str:
    model_hash = hashlib.sha256((model_ref or "").encode("utf-8")).hexdigest()[:12]
    return f"{model_hash}:{(work_class_hash or 'unclassed')[:24]}"


def failure_signature(failures: list[Any]) -> str:
    """The FIRST recognized typed failure's canonical signature, or '' (never vaccinate).

    ``failures`` is the verifier's failure dict list ({"keyword": ...}) or receipt dicts
    ({"type": ...}); both shapes are read. Fixed taxonomy only.
    """
    for failure in failures or []:
        if not isinstance(failure, dict):
            continue
        keyword = str(failure.get("keyword") or failure.get("type") or "").strip().lower()
        if keyword in _SIGNATURES:
            return _SIGNATURES[keyword]
    return ""


def fold_outcome(stats: ImmuneStats, *, failed: bool, was_vaccinated: bool = False) -> ImmuneStats:
    stats.seen += 1
    stats.failure_ewma = (1 - _EWMA_ALPHA) * stats.failure_ewma + _EWMA_ALPHA * (1.0 if failed else 0.0)
    if was_vaccinated:
        stats.vaccinated += 1
        if failed:
            stats.vaccinated_failures += 1
    return stats


def should_vaccinate(stats: ImmuneStats) -> bool:
    """EV gate: the signature must RECUR (rate and sample floors) before one line is spent.

    Kill criterion (documented above): once enough vaccinated samples exist, a
    vaccinated false-positive rate above 2% — requests that carried the vaccine
    line and still failed the same signature — demotes the signature.
    """
    if stats.vaccinated >= _VACCINE_MIN_SAMPLES and (stats.vaccinated_failures / stats.vaccinated) > _VACCINE_FP_KILL_RATE:
        return False
    return stats.seen >= _VACCINE_MIN_SAMPLES and stats.failure_ewma >= _VACCINE_RATE_FLOOR


def vaccine_line(signature: str) -> str:
    return _VACCINES.get(signature, "")


def antibody_from_patch(signature: str, original: str, repaired: str) -> AntibodyRule | None:
    """Distill a PAID salvage patch into a literal rule when it is at most two
    contiguous find->replace ops. Anything larger is not a rule — it stays a salvage."""
    if not signature or original == repaired or not original or not repaired:
        return None
    ops = _literal_ops(original, repaired)
    if not ops or len(ops) > _MAX_RULE_OPS:
        return None
    return AntibodyRule(signature=signature, ops=ops)


def _literal_ops(original: str, repaired: str) -> list[tuple[str, str]] | None:
    """The minimal contiguous-diff ops between two strings (1 op when a single region
    changed; 2 when exactly two disjoint regions changed). None when more."""
    import difflib

    matcher = difflib.SequenceMatcher(None, original, repaired, autojunk=False)
    ops: list[tuple[str, str]] = []
    for tag, a_start, a_end, b_start, b_end in matcher.get_opcodes():
        if tag == "equal":
            continue
        find = original[a_start:a_end]
        replace = repaired[b_start:b_end]
        # A pure INSERTION has an empty find: anchor it on one char of adjacent
        # context so the op is non-empty and positioned.
        if not find:
            if a_start > 0:
                find = original[a_start - 1:a_start]
                replace = find + repaired[b_start:b_end]
            elif a_end < len(original):
                find = original[a_end:a_end + 1]
                replace = repaired[b_start:b_end] + find
            else:
                return None
        ops.append((find, replace))
        if len(ops) > _MAX_RULE_OPS:
            return None
    return ops or None


def apply_antibody(rule: AntibodyRule, answer: str) -> str | None:
    """Replay the rule's literal ops. None when any op's find is absent or ambiguous
    (appears more than once) — a rule never guesses where to cut."""
    if rule.retired or not rule.ops:
        return None
    patched = answer
    for find, replace in rule.ops:
        if patched.count(find) != 1:
            return None
        patched = patched.replace(find, replace, 1)
    return patched if patched != answer else None


def fold_rule_outcome(rule: AntibodyRule, *, kept: bool) -> AntibodyRule:
    """Fold one replay verdict: arm after three consecutive keeps; retire below the
    keep-EWMA floor once armed."""
    rule.replays += 1
    rule.keep_ewma = (1 - _EWMA_ALPHA) * rule.keep_ewma + _EWMA_ALPHA * (1.0 if kept else 0.0)
    if kept:
        rule.consecutive_keeps += 1
        if not rule.armed and rule.consecutive_keeps >= _ARM_CONSECUTIVE_KEEPS:
            rule.armed = True
    else:
        rule.consecutive_keeps = 0
    # Retire the moment an armed rule's keep-EWMA drops below the floor, whatever this replay's
    # verdict was. Gating this on the not-kept branch let a rule decaying through a run of barely
    # kept replays stay armed below 0.9 — the documented kill criterion would never fire.
    if rule.armed and rule.keep_ewma < _RETIRE_KEEP_EWMA:
        rule.retired = True
    return rule


def serialize_rules(rules: list[AntibodyRule]) -> str:
    return json.dumps([rule.model_dump() for rule in rules], sort_keys=True)


def deserialize_rules(payload: str) -> list[AntibodyRule]:
    try:
        body = json.loads(payload or "[]")
    except (TypeError, ValueError, json.JSONDecodeError):
        return []
    return [AntibodyRule.from_dict(item) for item in body if isinstance(item, dict)]


_WS_RE = re.compile(r"\s+")


__all__ = [
    "AntibodyRule",
    "ImmunePolicy",
    "ImmuneStats",
    "antibody_from_patch",
    "apply_antibody",
    "deserialize_rules",
    "failure_signature",
    "fold_outcome",
    "fold_rule_outcome",
    "immune_scope",
    "serialize_rules",
    "should_vaccinate",
    "vaccine_line",
]
