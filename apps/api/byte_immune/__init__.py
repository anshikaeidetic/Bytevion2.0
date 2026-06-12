"""Byte Immune — failure-signature memory: vaccines and antibodies.

Public surface for the immune engine. See :mod:`byte_immune.engine` for the design
document.
"""

from .engine import (
    AntibodyRule,
    ImmunePolicy,
    ImmuneStats,
    antibody_from_patch,
    apply_antibody,
    failure_signature,
    fold_outcome,
    should_vaccinate,
    vaccine_line,
)

__all__ = [
    "AntibodyRule",
    "ImmunePolicy",
    "ImmuneStats",
    "antibody_from_patch",
    "apply_antibody",
    "failure_signature",
    "fold_outcome",
    "should_vaccinate",
    "vaccine_line",
]
