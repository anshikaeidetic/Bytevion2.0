"""Byte Context Engine public surface: payload crushing, history trim planning, turn deltas, crush economics."""

from .engine import (
    HANDLE_LINE,
    CrushDecision,
    CrushResult,
    DeltaResult,
    TrimResult,
    crush_decision,
    crush_payload,
    delta_turns,
    trim_history,
)

__all__ = [
    "HANDLE_LINE",
    "CrushDecision",
    "CrushResult",
    "DeltaResult",
    "TrimResult",
    "crush_decision",
    "crush_payload",
    "delta_turns",
    "trim_history",
]
