"""Byte Prefix Forge — prompt physical design for provider caches.

Public surface for the forge engine. See :mod:`byte_prefix_forge.engine` for the design document.
"""

from .engine import (
    ForgePolicy,
    canonicalize_tools,
    forge_observe_cached_tokens,
    forge_observed_cached_tokens,
    mutation_allowed,
    prefix_affinity_key,
    reset_forge_observations,
)

__all__ = [
    "ForgePolicy",
    "canonicalize_tools",
    "forge_observe_cached_tokens",
    "forge_observed_cached_tokens",
    "mutation_allowed",
    "prefix_affinity_key",
    "reset_forge_observations",
]
