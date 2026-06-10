"""Byte Salvage — verified draft transmutation.

Public surface for the salvage engine. See :mod:`byte_salvage.engine` for the design document.
"""

from .engine import (
    SalvageOp,
    SalvagePolicy,
    SalvageStats,
    SalvageVerdict,
    apply_salvage_ops,
    build_salvage_messages,
    parse_salvage_response,
    patch_token_budget,
    salvage_call_max_tokens,
    salvage_expected_value,
    should_attempt_salvage,
)

__all__ = [
    "SalvageOp",
    "SalvagePolicy",
    "SalvageStats",
    "SalvageVerdict",
    "apply_salvage_ops",
    "build_salvage_messages",
    "parse_salvage_response",
    "patch_token_budget",
    "salvage_call_max_tokens",
    "salvage_expected_value",
    "should_attempt_salvage",
]
