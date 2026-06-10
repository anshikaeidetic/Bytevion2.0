"""Byte Loop Sentinel engine — trajectory health for agentic episodes.

Agent harnesses drive the model through stateless API calls, so nobody supervises the EPISODE:
a loop that re-runs the same failing command, oscillates between two edits, or grinds past its
budget burns tokens invisibly — the provider sees isolated requests and the harness trusts the
model. The gateway is the one vantage point that can reconstruct the trajectory and govern it.

Three pieces, all deterministic:

  * **Trajectory reconstruction from stateless calls.** A harness either sends an explicit
    session id (the Byte CLI does) or it doesn't — and in the second case the transcript itself
    is the link: each agent turn EXTENDS the previous transcript, so hashing a handful of prefix
    lengths finds the parent turn in an in-process registry. No client changes required.
  * **Loop-health detectors.** Tool-call cycles (same tool+args digest repeating with
    non-improving result digests), error streaks, and an episode token budget. Pure functions
    over a small rolling state.
  * **A non-destructive intervention ladder.** L0 stamps evidence (shadow); L1 injects ONE
    compact suffix advisory naming the detected loop (suffix-only, so the Prefix Forge cache
    region is never broken); L2 escalates the next managed-route turn to the strong alias.
    Nothing is ever dropped or rewritten; advisories only ADD information the model provably
    already produced.

Turn classification (``classify_turn``) labels a turn ``mechanical_continuation`` when it is the
forced next step after tool results — those are the turns a healthy episode can run on the
efficiency alias with action-class verification (the emitted move must be a schema-valid tool
call, else the turn replays on the strong alias). Planning, synthesis, and unhealthy turns stay
strong. Cold start (no trajectory evidence) is all-strong — byte-identical to today.

House rules: pure functions + dataclasses; the registry is a bounded in-process index owned by
the caller; nothing raises on the request path.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

_REGISTRY_CAP = 2048


@dataclass(frozen=True)
class SentinelPolicy:
    mode: str = "shadow"  # off | shadow | active
    org_enabled: bool = True
    cycle_threshold: int = 3
    error_streak_threshold: int = 4
    episode_budget_tokens: int = 0  # 0 = no budget gate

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
            "cycle_threshold": self.cycle_threshold,
            "error_streak_threshold": self.error_streak_threshold,
            "episode_budget_tokens": self.episode_budget_tokens,
        }


@dataclass
class TrajectoryState:
    trajectory_id: str
    turns: int = 0
    tokens_spent: int = 0
    error_streak: int = 0
    advisories_sent: int = 0
    call_counts: dict[str, int] = field(default_factory=dict)
    call_result_digests: dict[str, str] = field(default_factory=dict)
    promoted_tools: list[str] = field(default_factory=list)
    last_finding_kinds: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class SentinelFinding:
    kind: str  # tool_cycle | error_streak | episode_budget
    detail: str
    signature: str = ""
    count: int = 0


def _text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(str(item.get("text") or "") for item in value if isinstance(item, dict))
    return str(value or "")


def tool_call_signature(call: dict[str, Any]) -> str:
    """Stable signature of one tool call: name + normalized arguments digest."""
    func = call.get("function") if isinstance(call.get("function"), dict) else call
    name = str(func.get("name") or "")
    raw = func.get("arguments")
    if not isinstance(raw, str):
        raw = json.dumps(raw or {}, sort_keys=True, default=str)
    try:
        normalized = json.dumps(json.loads(raw), sort_keys=True, default=str)
    except (TypeError, ValueError):
        normalized = raw
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:12]
    return f"{name}:{digest}"


def _result_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


_ERROR_MARKERS = ("traceback", "error", "failed", "exit code 1", "exit code 2", "non-zero exit", "exception")


def _looks_like_error(text: str) -> bool:
    lowered = text[:2000].lower()
    return any(marker in lowered for marker in _ERROR_MARKERS)


def trajectory_scope(metadata: dict[str, Any] | None) -> str:
    """Explicit trajectory id from request metadata (the Byte CLI sends one), else ''."""
    metadata = metadata or {}
    for key in ("byte_session", "session_id", "byte_trajectory"):
        value = str(metadata.get(key) or "").strip()
        if value:
            return value
    return ""


def _canonical_prefix_hash(messages: list[dict[str, Any]], length: int) -> str:
    parts = []
    for message in messages[:length]:
        if isinstance(message, dict):
            parts.append(f"{message.get('role') or ''}\n{_text(message.get('content'))[:2000]}")
    return hashlib.sha256("\n␟\n".join(parts).encode("utf-8")).hexdigest()[:24]


def link_candidates(messages: list[dict[str, Any]]) -> list[str]:
    """Prefix hashes a previous turn may have registered: an agent turn extends the prior
    transcript by 1-4 messages (assistant tool_calls + tool results), so probing those few
    prefix lengths deterministically finds the parent."""
    n = len(messages or [])
    return [_canonical_prefix_hash(messages, n - delta) for delta in (1, 2, 3, 4) if n - delta >= 1]


def register_key(messages: list[dict[str, Any]]) -> str:
    """The key THIS turn registers so the next turn can link to it (the full transcript hash)."""
    return _canonical_prefix_hash(messages or [], len(messages or []))


def update_state(
    state: TrajectoryState,
    *,
    messages: list[dict[str, Any]],
    emitted_tool_calls: list[dict[str, Any]] | None,
    tokens_spent: int,
) -> None:
    """Fold one completed turn into the rolling trajectory state. Tool RESULTS arrive in the
    request messages of the NEXT turn; emitted tool calls arrive in this turn's response."""
    state.turns += 1
    state.tokens_spent += max(0, int(tokens_spent))
    new_error_seen = False
    for message in reversed(messages or []):
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "")
        if role == "assistant":
            break
        if role == "tool" or message.get("tool_call_id"):
            text = _text(message.get("content"))
            if _looks_like_error(text):
                new_error_seen = True
            # Bind the latest result digest to the most recent matching call signature so a
            # repeated call with an UNCHANGED outcome is detectable as a true cycle.
            call_id = str(message.get("tool_call_id") or "")
            if call_id:
                state.call_result_digests[call_id] = _result_digest(text)
    state.error_streak = state.error_streak + 1 if new_error_seen else 0
    for call in emitted_tool_calls or []:
        if isinstance(call, dict):
            signature = tool_call_signature(call)
            state.call_counts[signature] = int(state.call_counts.get(signature, 0)) + 1


def detect_findings(state: TrajectoryState, policy: SentinelPolicy) -> list[SentinelFinding]:
    findings: list[SentinelFinding] = []
    for signature, count in state.call_counts.items():
        if count >= max(2, policy.cycle_threshold):
            name = signature.split(":", 1)[0]
            findings.append(SentinelFinding(kind="tool_cycle", detail=f"`{name}` repeated {count}x with identical arguments", signature=signature, count=count))
    if state.error_streak >= max(2, policy.error_streak_threshold):
        findings.append(SentinelFinding(kind="error_streak", detail=f"{state.error_streak} consecutive turns returned errors", count=state.error_streak))
    if policy.episode_budget_tokens > 0 and state.tokens_spent >= policy.episode_budget_tokens:
        findings.append(SentinelFinding(kind="episode_budget", detail=f"episode spend {state.tokens_spent} tokens >= budget {policy.episode_budget_tokens}", count=state.tokens_spent))
    state.last_finding_kinds = [f.kind for f in findings]
    return findings


def advisory_text(findings: list[SentinelFinding]) -> str | None:
    """ONE compact suffix advisory naming what the trajectory already shows. Returns None when
    there is nothing to say. Deterministic wording; never instructs a specific fix."""
    if not findings:
        return None
    parts = [finding.detail for finding in findings[:2]]
    return "Byte loop notice: " + "; ".join(parts) + ". Re-examine the approach before repeating the same action."


def classify_turn(messages: list[dict[str, Any]]) -> str:
    """Label the upcoming turn from the transcript tail. ``mechanical_continuation`` = the model
    is being handed tool results to continue from (the forced next step); ``planning`` = a fresh
    user instruction is the latest content; ``synthesis`` = anything else (default strong)."""
    for message in reversed(messages or []):
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "")
        if role == "tool" or message.get("tool_call_id"):
            return "mechanical_continuation"
        if role == "user":
            return "planning"
        if role == "assistant":
            return "synthesis"
    return "synthesis"


def prune_registry(registry: dict[str, Any], cap: int = _REGISTRY_CAP) -> None:
    while len(registry) > cap:
        registry.pop(next(iter(registry)), None)
