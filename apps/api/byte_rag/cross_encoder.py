"""Byte RAG cross-encoder phase (R4) — optional, local, CPU-only ONNX re-scorer.

This is phase R4 of the Byte reranker: a *cross-encoder* that re-scores a small
top-N set of ``(query, chunk)`` pairs *jointly* (the query and the candidate text
go through the model together, unlike the dense phase which encodes each side
independently). It emits one scalar relevance score per pair — the sharpest signal
the reranker has — which the caller fuses on top of its lexical/dense ranks.

Byte is a provider-agnostic gateway, so this re-scorer is strictly OPTIONAL. When no
local model is configured (or onnxruntime / numpy is missing, or the session fails to
load or run), every entry point degrades to ``None`` / ``False`` and the caller simply
fuses the signals it already has. It must never raise on a box with no model —
graceful degradation only.

Design constraints (must hold on AWS):
  * Runs on CPU int8 ONNX inside the existing container — no GPU, no Azure VM (which
    is a reclaimable spot instance). The session is pinned to ``CPUExecutionProvider``
    with deterministic, bounded threading so it behaves the same on a small Fargate
    task. A cross-encoder is heavier than the dense encoder, so the *caller* limits how
    many candidates reach this phase; this module only re-scores what it is handed.
  * onnxruntime + numpy already ship in prod via ``rapidocr-onnxruntime``. They are
    lazy-imported behind try/except exactly like ``byte_rag.embedder`` so importing
    this module never costs anything and never fails.
  * The model is a VENDORED, Byte-owned asset loaded from a path — never a runtime
    third-party download/import. No external product names appear here by design.

The model path comes from the env var ``BYTE_RAG_CROSS_ENCODER_PATH`` (default ""). An
empty path ⇒ no local cross-encoder ⇒ ``score_pairs`` returns ``None`` and ``available``
is ``False``. The ONNX session load itself is lazy and wrapped so any failure (bad file,
unsupported graph, missing runtime) is swallowed and reported as "unavailable".
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import threading
from typing import Any

_LOG = logging.getLogger("byte_rag.cross_encoder")

# Env var holding the absolute path to a local CPU ONNX cross-encoder. Unset/blank means
# "no local cross-encoder" — the whole module then degrades to None/False.
_MODEL_PATH_ENV = "BYTE_RAG_CROSS_ENCODER_PATH"

# Fixed token budget for the dependency-free tokenizer. A cross-encoder packs the query
# and one chunk into a single sequence, so the budget covers BOTH sides together.
_MAX_TOKENS = 256

# Reserved low ids for the dependency-free tokenizer: 0 pads, 1 is the leading classifier
# token, 2 separates the query segment from the chunk segment. Real content tokens start
# above these so they never collide with the structural ids.
_PAD_ID = 0
_CLS_ID = 1
_SEP_ID = 2
_FIRST_CONTENT_ID = 3

# Loaded sessions are cached per (path) behind this lock so available() and repeated
# score_pairs() calls reuse one InferenceSession instead of reloading the graph.
_LOCK = threading.Lock()
_SESSIONS: dict[str, _Session] = {}
# Paths that already failed to load are remembered so we don't retry (and re-log) the
# same broken model on every call. A sentinel keyed by path.
_FAILED: set[str] = set()


class _Session:
    """Thin wrapper around an onnxruntime InferenceSession for a cross-encoder.

    Records which of the common pair-encoder inputs the loaded graph actually declares
    (``input_ids`` / ``attention_mask`` / ``token_type_ids``) so we only feed what the
    model expects, and the output name to read the relevance logit from.
    """

    __slots__ = ("input_names", "output_name", "session", "tokenizer")

    def __init__(self, session: Any, input_names: list[str], output_name: str, tokenizer: Any = None) -> None:
        self.session = session
        self.input_names = input_names
        self.output_name = output_name
        # Optional real WordPiece tokenizer (vocab.txt baked next to the model). When present the
        # model sees real in-vocab ids => meaningful scores; when None we fall back to hash ids.
        self.tokenizer = tokenizer


def _resolve_model_path() -> str | None:
    """Return the configured model path, or None when the env var is unset/blank.

    Read at call time (not import time) so the env can be set after process start and so
    tests can toggle it via monkeypatch.
    """
    raw = os.getenv(_MODEL_PATH_ENV, "") or ""
    path = raw.strip()
    return path or None


def _model_key(model_ref: str, path: str) -> str:
    """Stable identifier for a (model_ref, path) pair, used only for log correlation.

    The explicit ``model_ref`` wins when supplied (callers can pin a logical name);
    otherwise the model is identified by a short hash of its path. Unlike the dense
    phase there is no per-pair cache to key — a cross-encoder score is specific to one
    (query, chunk) pair and is not reused across queries — so this is purely diagnostic.
    """
    ref = (model_ref or "").strip()
    if ref:
        return ref
    digest = hashlib.sha1(path.encode("utf-8")).hexdigest()[:16]
    return f"byte-rag-cross-encoder:{digest}"


def _build_session(path: str) -> _Session | None:
    """Lazily load a CPU-only ONNX cross-encoder. Returns None on any failure.

    Mirrors the lazy-import + graceful-degradation shape of ``byte_rag.embedder``: the
    import is deferred and every failure mode (missing runtime, missing file, bad graph)
    is logged at warning and turned into None so the caller falls back to its other signals.
    """
    if not path or not os.path.isfile(path):
        _LOG.warning("BYTE_RAG_CROSS_ENCODER_PATH_MISSING path=%s", path)
        return None
    try:
        import onnxruntime as ort  # lazy: ships via rapidocr-onnxruntime in prod
    except Exception:
        _LOG.warning("BYTE_RAG_CROSS_ENCODER_ONNXRUNTIME_IMPORT_FAILED", exc_info=True)
        return None
    try:
        import numpy  # noqa: F401  — required by the inference path; fail early if absent
    except Exception:
        _LOG.warning("BYTE_RAG_CROSS_ENCODER_NUMPY_IMPORT_FAILED", exc_info=True)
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
            _LOG.warning("BYTE_RAG_CROSS_ENCODER_GRAPH_HAS_NO_IO path=%s", path)
            return None
        from byte_api.byte_wordpiece import from_model_path
        tokenizer = from_model_path(path)  # real ids when a vocab.txt is baked next to the model; else None
        return _Session(session=session, input_names=input_names, output_name=outputs[0].name, tokenizer=tokenizer)
    except Exception:
        _LOG.warning("BYTE_RAG_CROSS_ENCODER_SESSION_LOAD_FAILED path=%s", path, exc_info=True)
        return None


def _get_session(path: str) -> _Session | None:
    """Return a cached session for ``path``, loading it once. None if it can't load.

    A path that previously failed to load is short-circuited so a broken model doesn't
    get retried (or re-logged) on every score call.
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


def _token_ids(text: str) -> list[int]:
    """Map text to a list of content token ids (no structural tokens, no padding).

    A deliberately dependency-free, deterministic tokenizer: lowercase, split on
    whitespace, hash each token into a stable id at or above ``_FIRST_CONTENT_ID`` so it
    never collides with the pad/cls/sep ids. Real deployments pair the ONNX graph with
    its own vocab; this keeps the module self-contained while still producing the integer
    ``input_ids`` shape pair-encoders expect. Token *content* fidelity is the deployed
    model's concern — this layer's contract is structure + graceful degradation.
    """
    ids: list[int] = []
    for tok in (text or "").lower().split():
        # 30-bit stable id offset above the reserved structural ids.
        h = int(hashlib.sha1(tok.encode("utf-8")).hexdigest()[:8], 16) % (2**30)
        ids.append(h + _FIRST_CONTENT_ID)
    return ids


def _encode_pair(query_ids: list[int], text: str, *, tokenizer: Any = None) -> tuple[list[int], list[int]]:
    """Pack a precomputed query into one sequence with a chunk: ``[CLS] query [SEP] text [SEP]``.

    Returns ``(input_ids, token_type_ids)`` truncated/padded to ``_MAX_TOKENS``. The token-type ids
    mark segment 0 (cls + query + its sep) vs segment 1 (text + trailing pad). With a real WordPiece
    ``tokenizer`` the structural and content ids are the model's actual vocab ids (meaningful);
    without one they fall back to the structural constants and the hash tokenizer.
    """
    if tokenizer is not None:
        cls_id, sep_id, pad_id = tokenizer.cls_id, tokenizer.sep_id, tokenizer.pad_id
        text_ids = tokenizer.encode(text)
    else:
        cls_id, sep_id, pad_id = _CLS_ID, _SEP_ID, _PAD_ID
        text_ids = _token_ids(text)
    # Reserve room for the leading [CLS] and the [SEP] after the query.
    seq: list[int] = [cls_id, *query_ids, sep_id]
    types: list[int] = [0] * len(seq)
    if len(seq) >= _MAX_TOKENS:
        # Query alone fills the budget: keep the head and force a trailing [SEP].
        seq = seq[: _MAX_TOKENS - 1] + [sep_id]
        types = [0] * _MAX_TOKENS
        return seq, types
    remaining = _MAX_TOKENS - len(seq)
    # Leave one slot for the trailing [SEP] that closes the text segment.
    take = max(0, remaining - 1)
    chunk = text_ids[:take]
    seq = seq + chunk + [sep_id]
    types = types + [1] * (len(chunk) + 1)
    if len(seq) < _MAX_TOKENS:
        pad = _MAX_TOKENS - len(seq)
        seq = seq + [pad_id] * pad
        types = types + [1] * pad
    return seq, types


def _run_session(sess: _Session, query: str, texts: list[str]) -> list[float] | None:
    """Run the ONNX cross-encoder over each ``(query, text)`` pair and return one scalar
    relevance score per text. Returns None on any inference failure so the caller degrades.
    """
    try:
        import numpy as np
    except Exception:
        _LOG.warning("BYTE_RAG_CROSS_ENCODER_NUMPY_IMPORT_FAILED", exc_info=True)
        return None
    try:
        tok = sess.tokenizer
        query_ids = tok.encode(query) if tok is not None else _token_ids(query)
        pad_id = tok.pad_id if tok is not None else _PAD_ID
        encoded = [_encode_pair(query_ids, t, tokenizer=tok) for t in texts]
        input_ids = np.asarray([row for row, _ in encoded], dtype=np.int64)
        token_type_ids = np.asarray([types for _, types in encoded], dtype=np.int64)
        attention_mask = (input_ids != pad_id).astype(np.int64)
        feed: dict[str, Any] = {}
        for name in sess.input_names:
            if name == "input_ids":
                feed[name] = input_ids
            elif name == "attention_mask":
                feed[name] = attention_mask
            elif name == "token_type_ids":
                feed[name] = token_type_ids
            else:
                # Unknown extra input: feed zeros shaped like input_ids so the call still
                # runs on the common pair-encoder family.
                feed[name] = np.zeros_like(input_ids)
        outputs = sess.session.run([sess.output_name], feed)
        return _reduce_scores(np.asarray(outputs[0], dtype=np.float32), len(texts), np)
    except Exception:
        _LOG.warning("BYTE_RAG_CROSS_ENCODER_INFERENCE_FAILED", exc_info=True)
        return None


def _reduce_scores(raw: Any, n: int, np: Any) -> list[float] | None:
    """Reduce a cross-encoder's raw output to one relevance score per input pair.

    Handles the shapes a sequence-classification head may emit: a 1-D ``(batch,)`` of
    logits (used as-is, higher = more relevant), a 2-D ``(batch, 1)`` regression head
    (squeezed), or a 2-D ``(batch, 2)`` relevant/irrelevant head (the relevant-class
    logit minus the irrelevant one, so a higher margin still means more relevant). Any
    wider head falls back to the last column. Returns None only if the batch dimension
    doesn't line up with the inputs, so the caller never mis-aligns scores to chunks.
    """
    arr = raw
    if arr.ndim == 1:
        scores = arr
    elif arr.ndim == 2:
        if arr.shape[1] == 1:
            scores = arr[:, 0]
        elif arr.shape[1] == 2:
            scores = arr[:, 1] - arr[:, 0]
        else:
            scores = arr[:, -1]
    else:
        scores = arr.reshape(arr.shape[0], -1)[:, -1]
    if int(scores.shape[0]) != n:
        _LOG.warning("BYTE_RAG_CROSS_ENCODER_BATCH_MISMATCH got=%s want=%s", scores.shape[0], n)
        return None
    return [float(v) for v in scores]


def score_pairs(query: str, texts: list[str], *, model_ref: str = "") -> list[float] | None:
    """Re-score each ``(query, text)`` pair with the local CPU ONNX cross-encoder.

    Returns one relevance score per input text (index-aligned, higher = more relevant),
    or ``None`` when no local cross-encoder is available — i.e. ``BYTE_RAG_CROSS_ENCODER_PATH``
    is unset/blank, the onnxruntime/numpy import fails, the session can't load, or inference
    fails. Returning ``None`` is the signal for the reranker to fuse only its other signals;
    this function never raises on a model-less box.

    An empty ``texts`` list returns ``[]`` when a cross-encoder IS available (it's usable,
    there is just nothing to score); an unavailable cross-encoder always returns ``None``.
    The caller is responsible for limiting how many candidates reach this heavier phase.
    """
    path = _resolve_model_path()
    if path is None:
        return None
    sess = _get_session(path)
    if sess is None:
        return None
    if not texts:
        return []
    # Tagged with the model key so a failure can be traced to the configured asset.
    _ = _model_key(model_ref, path)
    return _run_session(sess, query, [str(t or "") for t in texts])


def available() -> bool:
    """Whether a local cross-encoder is currently usable.

    True only when ``BYTE_RAG_CROSS_ENCODER_PATH`` resolves to a file AND an ONNX session
    loads for it. Cheap to call repeatedly: the session is cached and a known-bad path is
    remembered. Never raises.
    """
    path = _resolve_model_path()
    if path is None:
        return False
    return _get_session(path) is not None


def sigmoid(score: float) -> float:
    """Numerically stable logistic squashing of a raw cross-encoder logit into (0, 1).

    Optional convenience for callers that want a calibrated probability rather than a raw
    margin (e.g. to blend with the learned phase's probabilities). Pure Python, so it
    works on a model-less box; relevance *ordering* is preserved since sigmoid is monotone.
    """
    if score >= 0.0:
        return 1.0 / (1.0 + math.exp(-score))
    e = math.exp(score)
    return e / (1.0 + e)


def reset_cross_encoder_cache() -> None:
    """Drop cached sessions and the failed-path set. Used by tests; harmless in prod."""
    with _LOCK:
        _SESSIONS.clear()
        _FAILED.clear()


__all__ = ["available", "reset_cross_encoder_cache", "score_pairs", "sigmoid"]
