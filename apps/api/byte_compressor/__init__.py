"""Byte faithfulness guard. The sentence-level compression engine was removed after the
value audit convicted it (answer damage + provider prefix-cache forfeiture); the guard
remains as the reusable text-faithfulness checker for the distill and context paths."""

from .guard import faithfulness

__all__ = ["faithfulness"]
