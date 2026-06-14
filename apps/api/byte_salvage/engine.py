"""Byte Salvage engine — verified draft transmutation.

The asymmetry this engine exploits: provider output tokens are priced 4-5x input tokens, and
decode time (proportional to output tokens) dominates end-to-end latency, while input prefill is
cheap and fast. Byte regularly HOLDS a draft of the answer it is about to pay full generation
price for: a near-miss cached answer in the reuse gray zone, a cheap-model probe answer the
cascade is about to discard on escalation, a structurally failing answer deterministic repair
could not fix, or a speculative pre-generation. Today every one of those drafts is thrown away
and the answer regenerated from scratch.

Salvage converts the draft instead. One bounded provider call carries the original request plus
the draft under a strict verdict-first contract:

    BYTE-SALVAGE: VALID                      -- the draft is correct; serve it (output ~ 4 tokens)
    BYTE-SALVAGE: PATCH + edit blocks        -- minimal unique-anchor search/replace edits (or a
                                                JSON merge patch for JSON answers)
    BYTE-SALVAGE: REWRITE + full answer      -- the draft is unusable; the corrected answer is
                                                inlined in the SAME call (worst case == one
                                                regeneration, exactly what the request would have
                                                paid anyway)

Edits are applied DETERMINISTICALLY: a FIND anchor must appear exactly once in the draft or the
patch is rejected; a rejected/unparseable response falls back to the regular generation path.
The transmuted answer then flows through the same deterministic verifier, repair ladder, and
cache-store gates as any fresh answer, so a salvage can never ship anything a generation could
not. Admission is expected-value gated from measured per-(org, intent) acceptance and patch-size
statistics at live alias prices, so the engine only bids where the math wins. Failure paths land
byte-for-byte on today's behaviour, with the attempt cost booked honestly as extra cost.

Streaming uses burst mode: the verdict call runs first (short output, seconds), then the
verified/patched draft is emitted through the existing stream synthesizer -- the stream completes
in O(patch) instead of O(answer-decode) time. The general form of this mechanism is a
COMMIT-HORIZON stream: tokens may be emitted optimistically while verification is in flight as
long as emission never passes the verified boundary, with suffix-only patches spliced into the
un-emitted region. This module ships the conservative horizon=0 instantiation (verdict first,
then burst); the horizon parameter exists so later phases can raise it without re-architecture.

Design constraints (house rules):
  * Pure functions and dataclasses only; no DB, no network, no byte_api import. Wiring lives in
    services.py.
  * Never raise on the request path: parsers return an explicit "invalid" verdict instead of
    throwing; appliers return None instead of partial output.
  * Deterministic: same inputs -> same outputs, byte for byte.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

VERDICT_VALID = "valid"
VERDICT_PATCH = "patch"
VERDICT_REWRITE = "rewrite"
VERDICT_INVALID = "invalid"

_VERDICT_RE = re.compile(r"^\s*BYTE-SALVAGE:\s*(VALID|PATCH|REWRITE)\s*$", re.IGNORECASE | re.MULTILINE)
_REPLACE_BLOCK_RE = re.compile(
    r"<<<<<<<[^\n]*\n(?P<search>.*?)\n=======[^\n]*\n(?P<replace>.*?)\n>>>>>>>[^\n]*",
    re.DOTALL,
)
_MERGE_BLOCK_RE = re.compile(r"@@@\s*MERGE[^\n]*\n(?P<body>.*?)\n@@@\s*END", re.DOTALL)

MAX_PATCH_OPS = 8
_REWRITE_MARKER_RE = re.compile(r"^\s*BYTE-SALVAGE:\s*REWRITE\s*$", re.IGNORECASE | re.MULTILINE)

DRAFT_BEGIN = "BYTE-DRAFT-BEGIN"
DRAFT_END = "BYTE-DRAFT-END"


@dataclass(frozen=True)
class SalvageOp:
    kind: str  # "replace" | "merge_patch"
    search: str = ""
    replace: str = ""
    merge_patch: dict[str, Any] | None = None


@dataclass(frozen=True)
class SalvageVerdict:
    verdict: str
    ops: tuple[SalvageOp, ...] = ()
    rewrite_content: str = ""
    reason: str = ""


@dataclass(frozen=True)
class SalvagePolicy:
    """Resolved per-request salvage policy. ``enabled`` already folds the env mode and the org
    toggle together; ``shadow`` means decisions are computed and stamped but no call is made."""

    mode: str = "shadow"  # off | shadow | active
    org_enabled: bool = True
    similarity_floor: float = 0.60
    min_draft_tokens: int = 24
    max_draft_tokens: int = 1600
    patch_budget_ratio: float = 0.45

    @property
    def engaged(self) -> bool:
        return self.mode in {"shadow", "active"} and self.org_enabled

    @property
    def active(self) -> bool:
        return self.mode == "active" and self.org_enabled

    def as_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "org_enabled": self.org_enabled,
            "similarity_floor": self.similarity_floor,
            "min_draft_tokens": self.min_draft_tokens,
            "max_draft_tokens": self.max_draft_tokens,
            "patch_budget_ratio": self.patch_budget_ratio,
        }


@dataclass
class SalvageStats:
    """EWMA acceptance and patch-size statistics per (org, intent_class). Conservative cold
    start: a 0.60 acceptance prior with a 0.35 patch-size prior clears the EV gate for typical
    price ratios while a few failures quickly price an unsuitable intent class out."""

    attempts: int = 0
    accepts: int = 0
    rejects: int = 0
    ewma_accept: float = 0.60
    ewma_patch_ratio: float = 0.35
    alpha: float = field(default=0.2, repr=False)

    def observe(self, *, accepted: bool, patch_ratio: float | None = None) -> None:
        self.attempts += 1
        if accepted:
            self.accepts += 1
        else:
            self.rejects += 1
        self.ewma_accept = (1.0 - self.alpha) * self.ewma_accept + self.alpha * (1.0 if accepted else 0.0)
        if patch_ratio is not None:
            ratio = min(2.0, max(0.0, float(patch_ratio)))
            self.ewma_patch_ratio = (1.0 - self.alpha) * self.ewma_patch_ratio + self.alpha * ratio

    def serialize(self) -> str:
        return json.dumps(
            {
                "attempts": self.attempts,
                "accepts": self.accepts,
                "rejects": self.rejects,
                "ewma_accept": round(self.ewma_accept, 6),
                "ewma_patch_ratio": round(self.ewma_patch_ratio, 6),
            },
            sort_keys=True,
        )

    @classmethod
    def deserialize(cls, payload: str | None) -> SalvageStats:
        if not payload:
            return cls()
        try:
            data = json.loads(payload)
        except (TypeError, ValueError):
            return cls()
        if not isinstance(data, dict):
            return cls()
        stats = cls()
        stats.attempts = max(0, int(data.get("attempts") or 0))
        stats.accepts = max(0, int(data.get("accepts") or 0))
        stats.rejects = max(0, int(data.get("rejects") or 0))
        try:
            stats.ewma_accept = min(1.0, max(0.0, float(data.get("ewma_accept", 0.60))))
            stats.ewma_patch_ratio = min(2.0, max(0.0, float(data.get("ewma_patch_ratio", 0.35))))
        except (TypeError, ValueError):
            stats.ewma_accept, stats.ewma_patch_ratio = 0.60, 0.35
        return stats


def patch_token_budget(draft_tokens: int, *, ratio: float = 0.45, floor: int = 96, cap: int = 900) -> int:
    """The EXPECTED patch output size used for cost math. Not the provider max_tokens cap --
    see salvage_call_max_tokens for that."""
    return max(floor, min(cap, int(draft_tokens * ratio) + 64))


def salvage_call_max_tokens(draft_tokens: int, *, model_output_cap: int = 0) -> int:
    """max_tokens for the salvage call. Generous enough that an inline REWRITE can carry the
    full corrected answer (max_tokens is a cap, not a cost -- only produced tokens are billed),
    while still guarding against runaway output."""
    generous = int(draft_tokens * 1.3) + 192
    if model_output_cap > 0:
        generous = min(generous, model_output_cap)
    return max(256, generous)


def build_salvage_messages(
    request_messages: list[dict[str, Any]],
    draft: str,
    *,
    json_mode: bool = False,
    extra_instruction: str = "",
) -> list[dict[str, Any]]:
    """The salvage conversation: the original request messages followed by one user turn that
    carries the draft and the verdict contract. Deterministic; no message mutation.
    ``extra_instruction`` (optional) is appended between the contract and the draft — the
    claim-level cascade uses it to carry the failed-claim manifest so the verdict lane knows
    exactly which sections are final and which must be regenerated. Empty (the default) keeps
    the messages byte-identical to before the parameter existed."""
    merge_clause = (
        "\nFor a JSON draft you may instead supply a single JSON merge patch (null deletes a key):\n"
        "@@@ MERGE\n{\"key\": \"new value\"}\n@@@ END\n"
        if json_mode
        else ""
    )
    extra_clause = f"{extra_instruction.strip()}\n\n" if extra_instruction.strip() else ""
    instruction = (
        "[Byte salvage check]\n"
        "A draft answer for the conversation above is between the markers below. Judge it strictly\n"
        "against the latest request. Reply in EXACTLY one of these three forms and nothing else.\n"
        "1. The draft is fully correct and complete:\n"
        "BYTE-SALVAGE: VALID\n"
        "2. Small corrections make it correct (keep edits minimal; the FIND text must be copied\n"
        "exactly from the draft and must appear in it exactly once):\n"
        "BYTE-SALVAGE: PATCH\n"
        "<<<<<<< FIND\n"
        "text copied exactly from the draft\n"
        "=======\n"
        "replacement text\n"
        ">>>>>>> END\n"
        f"(repeat one block per edit, at most {MAX_PATCH_OPS} blocks){merge_clause}\n"
        "3. The draft is wrong or unusable; write the full corrected answer yourself:\n"
        "BYTE-SALVAGE: REWRITE\n"
        "<the complete corrected answer>\n\n"
        f"{extra_clause}"
        f"{DRAFT_BEGIN}\n{draft}\n{DRAFT_END}"
    )
    return [*[dict(item) for item in request_messages], {"role": "user", "content": instruction}]


def parse_salvage_response(text: str) -> SalvageVerdict:
    """Strict, never-raising parser for the salvage wire contract. Anything that does not match
    the contract comes back as VERDICT_INVALID, which callers treat as 'fall back to full
    generation' -- a malformed response can never corrupt an answer."""
    if not text or not text.strip():
        return SalvageVerdict(VERDICT_INVALID, reason="empty response")
    match = _VERDICT_RE.search(text)
    if match is None:
        return SalvageVerdict(VERDICT_INVALID, reason="no verdict line")
    verdict = match.group(1).lower()
    if verdict == "valid":
        return SalvageVerdict(VERDICT_VALID, reason="draft confirmed valid")
    if verdict == "rewrite":
        marker = _REWRITE_MARKER_RE.search(text)
        content = text[marker.end():].strip() if marker else ""
        if not content:
            return SalvageVerdict(VERDICT_INVALID, reason="rewrite verdict without content")
        return SalvageVerdict(VERDICT_REWRITE, rewrite_content=content, reason="inline rewrite")
    ops: list[SalvageOp] = []
    for block in _REPLACE_BLOCK_RE.finditer(text):
        search = block.group("search")
        if not search:
            return SalvageVerdict(VERDICT_INVALID, reason="empty FIND anchor")
        ops.append(SalvageOp(kind="replace", search=search, replace=block.group("replace")))
    for block in _MERGE_BLOCK_RE.finditer(text):
        try:
            body = json.loads(block.group("body"))
        except (TypeError, ValueError):
            return SalvageVerdict(VERDICT_INVALID, reason="unparseable merge patch")
        if not isinstance(body, dict):
            return SalvageVerdict(VERDICT_INVALID, reason="merge patch is not an object")
        ops.append(SalvageOp(kind="merge_patch", merge_patch=body))
    if not ops:
        return SalvageVerdict(VERDICT_INVALID, reason="patch verdict without edit blocks")
    if len(ops) > MAX_PATCH_OPS:
        return SalvageVerdict(VERDICT_INVALID, reason="too many edit blocks")
    return SalvageVerdict(VERDICT_PATCH, ops=tuple(ops), reason=f"{len(ops)} edit block(s)")


def _merge_patch(target: Any, patch: dict[str, Any]) -> Any:
    if not isinstance(target, dict):
        target = {}
    merged = dict(target)
    for key, value in patch.items():
        if value is None:
            merged.pop(key, None)
        elif isinstance(value, dict):
            merged[key] = _merge_patch(merged.get(key), value)
        else:
            merged[key] = value
    return merged


def apply_salvage_ops(draft: str, ops: tuple[SalvageOp, ...] | list[SalvageOp]) -> str | None:
    """Apply patch ops deterministically. Every replace anchor must appear EXACTLY once in the
    current text (so the edit is unambiguous); a merge patch requires the draft to parse as a
    JSON object. Any violation returns None -- never a partially patched answer."""
    if not ops:
        return None
    text = draft
    for op in ops:
        if op.kind == "replace":
            if not op.search or text.count(op.search) != 1:
                return None
            text = text.replace(op.search, op.replace, 1)
        elif op.kind == "merge_patch":
            if op.merge_patch is None:
                return None
            try:
                parsed = json.loads(text)
            except (TypeError, ValueError):
                return None
            if not isinstance(parsed, dict):
                return None
            text = json.dumps(_merge_patch(parsed, op.merge_patch), ensure_ascii=False, indent=2)
        else:
            return None
    if not text.strip():
        return None
    return text


def salvage_expected_value(
    *,
    draft_tokens: int,
    prompt_tokens: int,
    input_price_per_million: float,
    output_price_per_million: float,
    p_accept: float,
    expected_patch_ratio: float,
    contract_tokens: int = 220,
) -> dict[str, float]:
    """Expected value of attempting a salvage versus regenerating outright, in USD.

    Regeneration cost:   prompt * in_price + draft_tokens * out_price
                         (the cached/draft answer length is the best regen-length predictor)
    Attempt cost:        (prompt + draft + contract) * in_price + expected_patch * out_price
    Failure: a REWRITE arrives inline in the SAME call. Its OUTPUT is the regeneration the request
    would have paid anyway (same draft-length proxy as regen_cost), so it NETS against the regen
    baseline and is not extra. The only genuine overhead over going direct is the re-sent salvage
    framing input plus the short verdict header before the rewrite — pricing the full rewrite output
    here too would double-count it against regen_cost:
                         failure_extra = (draft + contract) * in_price + verdict_header * out_price
    EV = p * (regen - attempt) - (1 - p) * failure_extra
    """
    in_price = max(0.0, float(input_price_per_million)) / 1_000_000.0
    out_price = max(0.0, float(output_price_per_million)) / 1_000_000.0
    expected_patch_tokens = patch_token_budget(draft_tokens, ratio=max(0.05, float(expected_patch_ratio)))
    regen_cost = prompt_tokens * in_price + draft_tokens * out_price
    attempt_cost = (prompt_tokens + draft_tokens + contract_tokens) * in_price + expected_patch_tokens * out_price
    failure_extra = (draft_tokens + contract_tokens) * in_price + 8 * out_price
    p = min(1.0, max(0.0, float(p_accept)))
    ev = p * (regen_cost - attempt_cost) - (1.0 - p) * failure_extra
    return {
        "ev_usd": round(ev, 8),
        "regen_cost_usd": round(regen_cost, 8),
        "attempt_cost_usd": round(attempt_cost, 8),
        "failure_extra_usd": round(failure_extra, 8),
        "expected_patch_tokens": float(expected_patch_tokens),
    }


def should_attempt_salvage(
    *,
    policy: SalvagePolicy,
    draft_tokens: int,
    similarity: float | None,
    intent_protected: bool,
    has_tools: bool,
    semantic_veto: bool,
    ev_usd: float,
) -> tuple[bool, str]:
    """The admission gate. Order matters: structural skips first (free), then the veto, then the
    EV check. similarity=None means the draft did not come from the similarity lane (cascade /
    verification / speculative feeds) and the floor does not apply."""
    if not policy.engaged:
        return False, "disabled"
    if has_tools:
        return False, "tool_request"
    if intent_protected:
        return False, "protected_intent"
    if draft_tokens < policy.min_draft_tokens:
        return False, "draft_too_small"
    if draft_tokens > policy.max_draft_tokens:
        return False, "draft_too_large"
    if similarity is not None and similarity < policy.similarity_floor:
        return False, "below_similarity_floor"
    if semantic_veto:
        return False, "semantic_veto"
    if ev_usd <= 0.0:
        return False, "negative_expected_value"
    return True, "admitted"
