"""Byte Groundwire — typed anchor grounding for injected sources.

Public surface for the groundwire engine. See :mod:`byte_groundwire.engine` for the
design document.
"""

from .engine import (
    GroundAnchor,
    GroundViolation,
    GroundwirePolicy,
    audit_answer,
    extract_anchor_set,
    grounding_contract,
    restore_anchor_spans,
)

__all__ = [
    "GroundAnchor",
    "GroundViolation",
    "GroundwirePolicy",
    "audit_answer",
    "extract_anchor_set",
    "grounding_contract",
    "restore_anchor_spans",
]
