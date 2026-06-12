"""Byte Coprocessor — deterministic in-gateway computation of literal subtasks.

Public surface for the coprocessor engine. See :mod:`byte_coprocessor.engine` for the
design document.
"""

from .engine import (
    ComputedFact,
    CoprocessorPolicy,
    compute_facts,
    detect_computables,
    facts_suffix,
)

__all__ = [
    "ComputedFact",
    "CoprocessorPolicy",
    "compute_facts",
    "detect_computables",
    "facts_suffix",
]
