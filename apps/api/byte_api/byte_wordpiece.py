"""Pure-Python WordPiece tokenizer for Byte's local ONNX optimizers (C4 pruner / R4 cross-encoder).

Turns text into a vendored model's REAL input ids using a ``vocab.txt`` baked next to the ONNX file
(one token per line, id == line index). It does BERT-style basic tokenization — optional lowercase +
accent stripping, whitespace split, punctuation split — then greedy longest-match WordPiece with
``##`` continuation and an ``[UNK]`` fallback. This replaces the dependency-free hash tokenizer so a
vendored model's keep/relevance scores are SEMANTICALLY MEANINGFUL rather than noise; with real
in-vocab ids the model's baked ``Mod(input_ids, vocab)`` guard is just a harmless no-op.

Zero third-party dependencies (no transformers / tokenizers) and no external product names — only a
vocab file and standard string operations. When no vocab is present the loaders fall back to the
hash tokenizer, so a model-less or vocab-less box still degrades gracefully and never raises.
"""

from __future__ import annotations

import os
import unicodedata
from pathlib import Path

# Special tokens, looked up in the vocab by name. BERT-family conventions; a vocab that names them
# differently can be supported later, but these cover the int8 token-classifier / cross-encoder
# families this layer targets.
_UNK, _CLS, _SEP, _PAD = "[UNK]", "[CLS]", "[SEP]", "[PAD]"


def _is_punctuation(ch: str) -> bool:
    # BERT treats ASCII punctuation plus any Unicode P*/S* category char as a standalone token.
    cp = ord(ch)
    if (33 <= cp <= 47) or (58 <= cp <= 64) or (91 <= cp <= 96) or (123 <= cp <= 126):
        return True
    return unicodedata.category(ch).startswith(("P", "S"))


def _strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


class WordPiece:
    """A loaded WordPiece vocabulary + tokenizer. ``encode`` returns flat content-token ids (for the
    cross-encoder's query/chunk sides); ``encode_words`` returns per-word id groups so the pruner can
    aggregate subword scores back to a whole-word keep/drop decision."""

    __slots__ = ("cls_id", "lower", "max_chars", "pad_id", "sep_id", "unk_id", "vocab")

    def __init__(self, vocab: dict[str, int], *, lower: bool = True, max_chars: int = 100) -> None:
        self.vocab = vocab
        self.lower = lower
        self.max_chars = max_chars
        self.unk_id = vocab.get(_UNK, 0)
        self.cls_id = vocab.get(_CLS, self.unk_id)
        self.sep_id = vocab.get(_SEP, self.unk_id)
        self.pad_id = vocab.get(_PAD, 0)

    def _basic_tokens(self, text: str) -> list[str]:
        if self.lower:
            text = _strip_accents(text.lower())
        out: list[str] = []
        for piece in text.split():
            buf = ""
            for ch in piece:
                if _is_punctuation(ch):
                    if buf:
                        out.append(buf)
                        buf = ""
                    out.append(ch)
                else:
                    buf += ch
            if buf:
                out.append(buf)
        return out

    def _wordpiece(self, token: str) -> list[str]:
        if not token or len(token) > self.max_chars:
            return [_UNK]
        pieces: list[str] = []
        start = 0
        n = len(token)
        while start < n:
            end = n
            found: str | None = None
            while start < end:
                sub = token[start:end]
                if start > 0:
                    sub = "##" + sub
                if sub in self.vocab:
                    found = sub
                    break
                end -= 1
            if found is None:
                return [_UNK]  # any unmatchable piece => whole word is unknown (BERT behaviour)
            pieces.append(found)
            start = end
        return pieces

    def encode(self, text: str) -> list[int]:
        """Flat list of content-token ids for ``text`` (no special tokens)."""
        ids: list[int] = []
        for basic in self._basic_tokens(text):
            for piece in self._wordpiece(basic):
                ids.append(self.vocab.get(piece, self.unk_id))
        return ids

    def encode_words(self, words: list[str]) -> list[list[int]]:
        """One sublist of subword ids per input word, so a caller can map per-subword model outputs
        back to a per-word decision. A word that yields no subwords maps to ``[unk_id]``."""
        groups: list[list[int]] = []
        for word in words:
            ids = [self.vocab.get(p, self.unk_id) for basic in self._basic_tokens(word) for p in self._wordpiece(basic)]
            groups.append(ids or [self.unk_id])
        return groups


def load_vocab(path: str | os.PathLike[str]) -> dict[str, int] | None:
    """Load a WordPiece vocab.txt (token per line, id == line index). None on any error / empty."""
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    vocab: dict[str, int] = {}
    for index, line in enumerate(lines):
        token = line.rstrip("\n")
        if token and token not in vocab:
            vocab[token] = index
    return vocab or None


def from_model_path(model_path: str, *, lower: bool = True) -> WordPiece | None:
    """Build a WordPiece from the vocab baked beside ``model_path``, or None when absent (loaders
    then keep the hash-tokenizer fallback). The vocab is named per-model so the pruner and
    cross-encoder can sit in the same directory with different vocabularies:
    ``foo.int8.onnx`` -> ``foo.int8.vocab.txt`` (a shared ``vocab.txt`` is also accepted)."""
    if not model_path:
        return None
    per_model = Path(model_path).with_suffix(".vocab.txt")
    shared = Path(model_path).with_name("vocab.txt")
    vocab_path = per_model if per_model.is_file() else shared
    if not vocab_path.is_file():
        return None
    vocab = load_vocab(vocab_path)
    return WordPiece(vocab, lower=lower) if vocab else None


__all__ = ["WordPiece", "from_model_path", "load_vocab"]
