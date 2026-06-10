"""Byte Conversation Futures + Loop Short-Circuit.

Public surface for the futures engine. See :mod:`byte_futures.engine` for the design document.
"""

from .engine import (
    FuturesPolicy,
    continuation_prompt,
    loop_short_circuit_admitted,
    loop_trace_entry,
    speculative_messages,
    synthetic_tool_turns,
    transition_prediction,
)

__all__ = [
    "FuturesPolicy",
    "continuation_prompt",
    "loop_short_circuit_admitted",
    "loop_trace_entry",
    "speculative_messages",
    "synthetic_tool_turns",
    "transition_prediction",
]
