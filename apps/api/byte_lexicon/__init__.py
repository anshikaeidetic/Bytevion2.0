"""Byte Lexicon — verified-motif macro compression for recurring output.

Public surface for the lexicon engine. See :mod:`byte_lexicon.engine` for the design
document.
"""

from .engine import (
    LexiconMotif,
    LexiconPolicy,
    expand_macros,
    fold_compliance,
    mine_motifs,
    offer_block,
)

__all__ = [
    "LexiconMotif",
    "LexiconPolicy",
    "expand_macros",
    "fold_compliance",
    "mine_motifs",
    "offer_block",
]
