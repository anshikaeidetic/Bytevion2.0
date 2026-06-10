"""Byte Loop Sentinel — trajectory health and turn-level arbitrage for agentic episodes.

Public surface for the sentinel engine. See :mod:`byte_loop_sentinel.engine` for the design
document.
"""

from .engine import (
    SentinelFinding,
    SentinelPolicy,
    TrajectoryState,
    advisory_text,
    classify_turn,
    detect_findings,
    link_candidates,
    register_key,
    tool_call_signature,
    trajectory_scope,
    update_state,
)

__all__ = [
    "SentinelFinding",
    "SentinelPolicy",
    "TrajectoryState",
    "advisory_text",
    "classify_turn",
    "detect_findings",
    "link_candidates",
    "register_key",
    "tool_call_signature",
    "trajectory_scope",
    "update_state",
]
