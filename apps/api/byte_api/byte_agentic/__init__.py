"""Byte agentic execution: an opt-in loop that lets the gateway execute the tool calls a
model returns (against MCP servers or the sandbox), feed results back, and iterate to a
final answer — executing independent tool calls in a turn in parallel.

Opt-in only (BYTE_AGENTIC_EXEC_ENABLED, per-org/per-key). The loop itself is dependency-
injected (model caller + tool executor) so it stays pure and testable and never widens the
trust boundary on its own — the injected executor decides what may actually run.
"""

from .loop import AgenticResult, run_agentic_loop

__all__ = ["AgenticResult", "run_agentic_loop"]
