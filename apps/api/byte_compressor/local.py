"""Byte Compressor C4 phase — optional, local, CPU-only ONNX token-classification pruner.

This is the *learned token pruner* tier of the Byte Compressor. Where C1
(``byte_compressor.scorer``) drops whole low-value sentences with hand-tuned
heuristics and C3 (``byte_compressor.learned``) learns per-span drop weights, this
phase scores *each token* keep/drop with a small CPU int8 ONNX token-classifier and
re-emits only the tokens it keeps, toward ``target_keep`` of the original length.

Byte is a provider-agnostic gateway, so this pruner is strictly OPTIONAL. When no
local model is configured (``BYTE_COMPRESSOR_PRUNER_PATH`` unset/blank), or
onnxruntime / numpy is missing, or the session fails to load, or inference raises,
every entry point degrades to ``None`` / ``False`` and the caller falls back to the
pure-Python C1 heuristic. It must NEVER raise on a box with no model — graceful
degradation only.

Design constraints (must hold on AWS):
  * Runs on CPU int8 ONNX inside the existing container — no GPU, no Azure VM (that
    box is a reclaimable spot instance). The session is pinned to
    ``CPUExecutionProvider`` with deterministic, bounded threading so it behaves the
    same on a small Fargate task.
  * onnxruntime + numpy already ship in prod via ``rapidocr-onnxruntime``. They are
    lazy-imported behind try/except exactly like ``byte_image.ocr`` /
    ``byte_rag.embedder`` so importing this module never costs anything and never
    fails.
  * The model is a VENDORED, Byte-owned ONNX asset loaded from a path. This module
    never ``pip install``s or imports a third-party model package at runtime, and
    carries no external product names — the graph's identity is its own concern.

The model path comes from the env var ``BYTE_COMPRESSOR_PRUNER_PATH`` (default "").
Empty path ⇒ no local pruner ⇒ ``prune`` returns ``None`` and ``available`` is
``False``. The ONNX session load itself is lazy and wrapped so any failure (bad
file, unsupported graph, missing runtime) is swallowed and reported as "unavailable".
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import threading
from typing import Any

_LOG = logging.getLogger("byte_compressor.local")

# Env var holding the absolute path to a local CPU ONNX token-classification pruner.
# Unset/blank means "no local pruner" — the whole module then degrades to None/False.
_MODEL_PATH_ENV = "BYTE_COMPRESSOR_PRUNER_PATH"

# Fixed token budget for the dependency-free tokenizer. Prose spans are short and the
# caller already segments structured content out; this caps per-call cost and keeps
# every input the same shape for the ONNX session. Inputs longer than this are pruned
# only within the leading window (the tail is appended verbatim) so we never silently
# drop the document's end on a long span.
_MAX_TOKENS = 512

# Tokenizer: split on runs of whitespace but KEEP the separators so the original
# spacing/newlines can be reconstructed exactly. Even indices are tokens, odd indices
# are the whitespace gaps between them.
_SPLIT_RE = re.compile(r"(\s+)")

# Loaded sessions are cached per path behind this lock so available() and repeated
# prune() calls reuse one InferenceSession instead of reloading the graph.
_LOCK = threading.Lock()
_SESSIONS: dict[str, _Session] = {}
# Paths that already failed to load are remembered so we don't retry (and re-log) the
# same broken model on every call. A sentinel set keyed by path.
_FAILED: set[str] = set()


class _Session:
    """Thin wrapper around an onnxruntime InferenceSession for token classification.

    Records which of the common encoder inputs the loaded graph actually declares
    (``input_ids`` / ``attention_mask`` / ``token_type_ids``) so we only feed what the
    model expects, plus the output name to read the per-token keep/drop logits from.
    """

    __slots__ = ("input_names", "output_name", "session", "tokenizer")

    def __init__(self, session: Any, input_names: list[str], output_name: str, tokenizer: Any = None) -> None:
        self.session = session
        self.input_names = input_names
        self.output_name = output_name
        # Optional real WordPiece tokenizer (vocab.txt baked next to the model). When present each
        # word is split into the model's real subword ids and the per-subword keep scores are
        # aggregated back to a per-word decision; when None we fall back to one hash id per word.
        self.tokenizer = tokenizer


def _resolve_model_path() -> str | None:
    """Return the configured model path, or None when the env var is unset/blank.

    Read at call time (not import time) so the env can be set after process start and
    so tests can toggle it via monkeypatch.
    """
    raw = os.getenv(_MODEL_PATH_ENV, "") or ""
    path = raw.strip()
    return path or None


def _model_key(model_ref: str, path: str) -> str:
    """Stable cache/model key for a (model_ref, path) pair.

    The explicit ``model_ref`` wins when supplied (callers can pin a logical name);
    otherwise the model is identified by a short hash of its path so two different
    local files never share a bucket.
    """
    ref = (model_ref or "").strip()
    if ref:
        return ref
    digest = hashlib.sha1(path.encode("utf-8")).hexdigest()[:16]
    return f"byte-compressor-pruner:{digest}"


def _build_session(path: str) -> _Session | None:
    """Lazily load a CPU-only ONNX token-classifier. Returns None on any failure.

    Mirrors the lazy-import + graceful-degradation shape of byte_image.ocr /
    byte_rag.embedder: the import is deferred and every failure mode (missing runtime,
    missing file, bad graph) is logged at warning and turned into None so the caller
    falls back to the C1 heuristic.
    """
    if not path or not os.path.isfile(path):
        _LOG.warning("BYTE_COMPRESSOR_PRUNER_PATH_MISSING path=%s", path)
        return None
    try:
        import onnxruntime as ort  # lazy: ships via rapidocr-onnxruntime in prod
    except Exception:
        _LOG.warning("BYTE_COMPRESSOR_PRUNER_ONNXRUNTIME_IMPORT_FAILED", exc_info=True)
        return None
    try:
        import numpy  # noqa: F401  — required by the inference path; fail early if absent
    except Exception:
        _LOG.warning("BYTE_COMPRESSOR_PRUNER_NUMPY_IMPORT_FAILED", exc_info=True)
        return None
    try:
        opts = ort.SessionOptions()
        # Deterministic, bounded CPU execution so behavior matches a small Fargate task.
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session = ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])
        input_names = [i.name for i in session.get_inputs()]
        outputs = session.get_outputs()
        if not input_names or not outputs:
            _LOG.warning("BYTE_COMPRESSOR_PRUNER_GRAPH_HAS_NO_IO path=%s", path)
            return None
        from byte_api.byte_wordpiece import from_model_path
        tokenizer = from_model_path(path)  # real ids when a vocab.txt is baked next to the model; else None
        return _Session(session=session, input_names=input_names, output_name=outputs[0].name, tokenizer=tokenizer)
    except Exception:
        _LOG.warning("BYTE_COMPRESSOR_PRUNER_SESSION_LOAD_FAILED path=%s", path, exc_info=True)
        return None


def _get_session(path: str) -> _Session | None:
    """Return a cached session for ``path``, loading it once. None if it can't load.

    A path that previously failed to load is short-circuited so a broken model doesn't
    get retried (or re-logged) on every prune call.
    """
    with _LOCK:
        if path in _FAILED:
            return None
        cached = _SESSIONS.get(path)
        if cached is not None:
            return cached
    # Build outside the lock; loading an ONNX graph can be slow.
    built = _build_session(path)
    with _LOCK:
        if built is None:
            _FAILED.add(path)
            return None
        # Another thread may have built it meanwhile; keep a single instance.
        existing = _SESSIONS.get(path)
        if existing is not None:
            return existing
        _SESSIONS[path] = built
        return built


def _tokenize_keep_gaps(text: str) -> tuple[list[str], list[str]]:
    """Split ``text`` into (tokens, gaps), preserving every character.

    ``gaps[0]`` is the leading whitespace, ``gaps[i+1]`` is the whitespace that follows
    ``tokens[i]``; rebuilding ``gaps[0] + tokens[0] + gaps[1] + ...`` reproduces the
    input exactly. This lets the pruner drop whole tokens while keeping the surrounding
    layout coherent for the tokens it keeps.
    """
    # re.split on a capturing group yields an odd-length list that alternates
    # text-piece, separator, text-piece, ... (even indices are non-separator pieces,
    # which may be empty; odd indices are the captured whitespace runs). We carry the
    # whitespace seen since the previous token as that token's *preceding* gap, so
    # gaps[0] is the document lead and gaps[i] precedes tokens[i]; whatever whitespace
    # trails the last token becomes gaps[len(tokens)].
    parts = _SPLIT_RE.split(text)
    tokens: list[str] = []
    gaps: list[str] = []
    pending = ""
    for i, part in enumerate(parts):
        if not part:
            continue
        if i % 2 == 1:  # captured separator (whitespace)
            pending += part
            continue
        tokens.append(part)
        gaps.append(pending)
        pending = ""
    gaps.append(pending)  # trailing whitespace after the final token (lead if no tokens)
    return tokens, gaps


def _token_to_id(tok: str) -> int:
    """Map one token to a stable non-negative int id (0 reserved as pad).

    Deliberately dependency-free and deterministic: a vendored deployment pairs the
    ONNX graph with its own vocab, but this layer's contract is structure + graceful
    degradation, so we hash to a stable id space rather than carry a tokenizer.
    """
    h = int(hashlib.sha1(tok.encode("utf-8")).hexdigest()[:8], 16) % (2**31 - 1)
    return h + 1


def _keep_scores(sess: _Session, tokens: list[str]) -> list[float] | None:
    """Run the ONNX token-classifier and return one keep-score per token in ``tokens``.

    The score is the model's per-token "keep" probability (higher ⇒ more important to
    retain). Returns None on any inference failure so the caller degrades to None.

    Handles the common token-classification output shapes: a 3-D logits tensor
    ``(batch, seq, num_classes)`` (softmax over classes; class index 1 is "keep" for a
    2-class graph, else the last class), or a 2-D per-token score tensor
    ``(batch, seq)`` (sigmoid). Either way the result is one float per real token,
    index-aligned with ``tokens``.
    """
    try:
        import numpy as np
    except Exception:
        _LOG.warning("BYTE_COMPRESSOR_PRUNER_NUMPY_IMPORT_FAILED", exc_info=True)
        return None
    try:
        tok = getattr(sess, "tokenizer", None)
        spans: list[tuple[int, int] | None] | None = None
        if tok is not None:
            # Real tokenizer: split each WORD into its model subword ids, score the subwords, then
            # aggregate back per word. Cap total subwords at the model window; any word past the cap
            # is kept (score 1.0) so we never drop a word we did not actually score.
            groups = tok.encode_words(tokens)
            ids = []
            spans = []
            for group in groups:
                if len(ids) + len(group) <= _MAX_TOKENS and group:
                    spans.append((len(ids), len(ids) + len(group)))
                    ids.extend(group)
                else:
                    spans.append(None)
            if not ids:
                return [1.0] * len(tokens)
        else:
            ids = [_token_to_id(t) for t in tokens]
        input_ids = np.asarray([ids], dtype=np.int64)
        attention_mask = np.ones_like(input_ids)
        feed: dict[str, Any] = {}
        for name in sess.input_names:
            if name == "input_ids":
                feed[name] = input_ids
            elif name == "attention_mask":
                feed[name] = attention_mask
            elif name == "token_type_ids":
                feed[name] = np.zeros_like(input_ids)
            else:
                # Unknown extra input: feed zeros shaped like input_ids so the call
                # still runs on the common encoder family.
                feed[name] = np.zeros_like(input_ids)
        outputs = sess.session.run([sess.output_name], feed)
        raw = np.asarray(outputs[0], dtype=np.float32)
        scores = _keep_from_logits(raw, np)
        if scores is None:
            return None
        if spans is None:
            # Hash path: one score per word already, index-aligned with tokens.
            return [float(s) for s in scores] if len(scores) == len(tokens) else None
        # Tokenizer path: mean-aggregate each word's subword keep-scores; unscored words -> keep.
        if len(scores) != len(ids):
            return None
        out: list[float] = []
        for span in spans:
            if span is None:
                out.append(1.0)
            else:
                a, b = span
                out.append(float(sum(scores[a:b]) / (b - a)) if b > a else 1.0)
        return out
    except Exception:
        _LOG.warning("BYTE_COMPRESSOR_PRUNER_INFERENCE_FAILED", exc_info=True)
        return None


def _keep_from_logits(raw: Any, np: Any) -> Any | None:
    """Reduce a token-classifier output to one keep-score per token (the first row).

    ``(batch, seq, classes)`` ⇒ softmax over the class axis, take the "keep" class
    (index 1 for a binary head, else the last class). ``(batch, seq)`` ⇒ sigmoid of the
    per-token score. Returns None for any other rank so the caller degrades.
    """
    if raw.ndim == 3:
        logits = raw[0]
        m = logits.max(axis=-1, keepdims=True)
        exp = np.exp(logits - m)
        probs = exp / np.clip(exp.sum(axis=-1, keepdims=True), 1e-9, None)
        # Binary head: index 1 is "keep" (the convention this token-classifier follows).
        # Any other class count has no universal keep index, so take the last class.
        keep_idx = 1 if probs.shape[-1] == 2 else probs.shape[-1] - 1
        return probs[:, keep_idx]
    if raw.ndim == 2:
        row = raw[0]
        return 1.0 / (1.0 + np.exp(-row))
    return None


def _select_kept(scores: list[float], target_keep: float) -> set[int]:
    """Indices of the tokens to keep: the highest-scoring ``target_keep`` fraction.

    At least one token is kept whenever there is any token. Ties are broken toward the
    earlier token (stable) so the result is deterministic. ``target_keep`` is clamped to
    a sane open interval; callers asking to keep "all" (>=1) get every token.
    """
    n = len(scores)
    if n == 0:
        return set()
    keep_frac = max(0.0, min(1.0, float(target_keep)))
    if keep_frac >= 1.0:
        return set(range(n))
    keep_count = max(1, int(round(n * keep_frac)))
    if keep_count >= n:
        return set(range(n))
    # Rank by (score desc, index asc) so ties favor earlier tokens deterministically.
    order = sorted(range(n), key=lambda i: (-scores[i], i))
    return set(order[:keep_count])


def _rebuild(tokens: list[str], gaps: list[str], kept: set[int]) -> str:
    """Re-emit kept tokens in original order, preserving each kept token's leading gap.

    ``gaps[0]`` (document lead whitespace) is kept only if the first token survives, so
    we don't resurrect leading blank lines around a dropped opener. The first kept
    token's own preceding gap collapses to nothing to avoid a stray leading separator.
    """
    out: list[str] = []
    first_emitted = True
    for i, tok in enumerate(tokens):
        if i not in kept:
            continue
        gap = gaps[i] if i < len(gaps) else ""
        if first_emitted:
            # Lead whitespace only if the very first token survived; otherwise no gap.
            out.append(gaps[0] if i == 0 else "")
            first_emitted = False
        else:
            out.append(gap)
        out.append(tok)
    # Trailing gap after the last token (if that token survived) preserves end layout.
    if tokens and (len(tokens) - 1) in kept:
        tail = gaps[len(tokens)] if len(tokens) < len(gaps) else ""
        out.append(tail)
    return "".join(out)


def prune(text: str, *, target_keep: float, model_ref: str = "") -> str | None:
    """Prune low-importance tokens from ``text`` toward ``target_keep`` of its length.

    Returns the pruned text, or ``None`` when no local pruner is available — i.e.
    ``BYTE_COMPRESSOR_PRUNER_PATH`` is unset/blank, the onnxruntime/numpy import fails,
    the session can't load, or inference fails. Returning ``None`` is the signal for the
    caller to fall back to the pure-Python C1 heuristic; this function never raises on a
    model-less box.

    Behavior when a pruner *is* available:
      * Empty / whitespace-only ``text`` is returned unchanged (nothing to prune).
      * Each whitespace-delimited token is scored keep/drop by the ONNX classifier; the
        highest-scoring ``target_keep`` fraction is kept in original order, with at
        least one token retained. ``target_keep`` is clamped to ``[0, 1]``; ``>= 1``
        keeps everything.
      * Inputs longer than ``_MAX_TOKENS`` tokens are scored over the leading window and
        the remaining tail is appended verbatim, so a long span never loses its end.
    """
    path = _resolve_model_path()
    if path is None:
        return None
    sess = _get_session(path)
    if sess is None:
        return None
    if not text or not text.strip():
        return text

    tokens, gaps = _tokenize_keep_gaps(text)
    if not tokens:
        return text

    # Score within a bounded leading window; re-emit the untouched tail verbatim so we
    # keep both a fixed input shape and the document's ending.
    head = tokens[:_MAX_TOKENS]
    scores = _keep_scores(sess, head)
    if scores is None:
        return None

    kept = _select_kept(scores, target_keep)
    if len(head) < len(tokens):
        # Everything past the scored window is kept (verbatim tail).
        kept.update(range(_MAX_TOKENS, len(tokens)))
    return _rebuild(tokens, gaps, kept)


def available() -> bool:
    """Whether a local pruner is currently usable.

    True only when ``BYTE_COMPRESSOR_PRUNER_PATH`` resolves to a file AND an ONNX
    session loads for it. Cheap to call repeatedly: the session is cached and a
    known-bad path is remembered. Never raises.
    """
    path = _resolve_model_path()
    if path is None:
        return False
    return _get_session(path) is not None


def reset_pruner_cache() -> None:
    """Drop cached sessions and the failed-path set. Used by tests; harmless in prod."""
    with _LOCK:
        _SESSIONS.clear()
        _FAILED.clear()


__all__ = ["available", "prune", "reset_pruner_cache"]
