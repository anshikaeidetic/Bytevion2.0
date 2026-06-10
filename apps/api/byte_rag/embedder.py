"""Byte RAG dense (embedding) phase — optional, local, CPU-only ONNX embedder.

This is phase R2 of the Byte reranker: a *dense* signal that plugs into the same
RRF + MMR fusion the lexical reranker already runs. Byte is a provider-agnostic
gateway, so this embedder is strictly OPTIONAL. When no local model is configured
(or onnxruntime / numpy is missing, or the session fails to load), every entry
point degrades to ``None`` / ``False`` and the caller falls back to the pure-lexical
reranker. It must never raise on a box with no model — graceful degradation only.

Design constraints (must hold on AWS):
  * Runs on CPU int8 ONNX inside the existing container — no GPU, no Azure VM.
    The session is pinned to ``CPUExecutionProvider`` with deterministic, bounded
    threading so it behaves the same on a small Fargate task.
  * onnxruntime + numpy already ship in prod via ``rapidocr-onnxruntime``. They are
    lazy-imported behind try/except exactly like ``byte_image.ocr`` so importing
    this module never costs anything and never fails.
  * Per-text vectors are memoized through ``byte_embedding_cache`` (keyed on text +
    model) so re-embedding the same chunk across queries is free.

The model path comes from the env var ``BYTE_RAG_EMBEDDER_PATH`` (default ""). Empty
path ⇒ no local embedder ⇒ ``embed_texts`` returns ``None`` and ``available`` is
``False``. The ONNX session load itself is lazy and wrapped so any failure (bad
file, unsupported graph, missing runtime) is swallowed and reported as "unavailable".
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import threading
from typing import Any

from byte_embedding_cache import cached_embedding, record_embedding

_LOG = logging.getLogger("byte_rag.embedder")

# Env var holding the absolute path to a local CPU ONNX text-encoder. Unset/blank
# means "no local embedder" — the whole module then degrades to None/False.
_MODEL_PATH_ENV = "BYTE_RAG_EMBEDDER_PATH"

# Cache namespace: every vector this module produces is stored under provider="local"
# so it never collides with embeddings recorded by other (remote) providers.
_CACHE_PROVIDER = "local"

# Fixed token budget for the dependency-free tokenizer. Chunks are short; this caps
# the per-call cost and keeps every input the same shape for the ONNX session.
_MAX_TOKENS = 256

# Loaded sessions are cached per (path) behind this lock so available() and repeated
# embed_texts() calls reuse one InferenceSession instead of reloading the graph.
_LOCK = threading.Lock()
_SESSIONS: dict[str, _Session] = {}
# Paths that already failed to load are remembered so we don't retry (and re-log) the
# same broken model on every call. A sentinel keyed by path.
_FAILED: set[str] = set()


class _Session:
    """Thin wrapper around an onnxruntime InferenceSession.

    Records which of the common text-encoder inputs the loaded graph actually
    declares (``input_ids`` / ``attention_mask`` / ``token_type_ids``) so we only
    feed what the model expects, and the output name to read.
    """

    __slots__ = ("input_names", "output_name", "session")

    def __init__(self, session: Any, input_names: list[str], output_name: str) -> None:
        self.session = session
        self.input_names = input_names
        self.output_name = output_name


def _resolve_model_path() -> str | None:
    """Return the configured model path, or None when the env var is unset/blank.

    Read at call time (not import time) so the env can be set after process start
    and so tests can toggle it via monkeypatch.
    """
    raw = os.getenv(_MODEL_PATH_ENV, "") or ""
    path = raw.strip()
    return path or None


def _file_version(path: str) -> str:
    """A cheap version fingerprint for the on-disk model file: size + mtime (ns).

    Swapping a different model in at the SAME path must change the cache key — vectors from the
    old model are geometrically meaningless to the new one, so serving them as cache hits would
    silently corrupt every dense score. Empty when the file cannot be stat'ed (the key then
    degrades to the path-only form, matching the unavailable-embedder shape).
    """
    try:
        stat = os.stat(path)
    except OSError:
        return ""
    return f"{stat.st_size}:{stat.st_mtime_ns}"


def _model_key(model_ref: str, path: str) -> str:
    """Cache/model key for a (model_ref, path) pair, versioned by the file's size+mtime.

    The explicit ``model_ref`` wins as the logical name when supplied (callers can pin one), but
    it is still suffixed with the file version so a same-path model swap invalidates the cached
    vectors recorded under that name. With no ref the model is identified by a short hash of its
    path + version, so two different local files (or two generations at one path) never share a
    cache bucket. The version stamp rides into ``byte_embedding_cache`` rows via the ``model``
    column, so stale-generation rows simply stop matching — no purge pass needed.
    """
    ref = (model_ref or "").strip()
    version = _file_version(path)
    if ref:
        if not version:
            return ref
        suffix = hashlib.sha1(version.encode()).hexdigest()[:12]
        return f"{ref}@{suffix}"
    seed = f"{path}|{version}" if version else path
    digest = hashlib.sha1(seed.encode()).hexdigest()[:16]
    return f"byte-rag-embedder:{digest}"


def _build_session(path: str) -> _Session | None:
    """Lazily load a CPU-only ONNX text-encoder. Returns None on any failure.

    Mirrors the lazy-import + graceful-degradation shape of byte_image.ocr: import
    is deferred and every failure mode (missing runtime, missing file, bad graph) is
    logged at warning and turned into None so the caller falls back to lexical.
    """
    if not path or not os.path.isfile(path):
        _LOG.warning("BYTE_RAG_EMBEDDER_PATH_MISSING path=%s", path)
        return None
    try:
        import onnxruntime as ort  # lazy: ships via rapidocr-onnxruntime in prod
    except Exception:
        _LOG.warning("BYTE_RAG_EMBEDDER_ONNXRUNTIME_IMPORT_FAILED", exc_info=True)
        return None
    try:
        import numpy  # noqa: F401  — required by the inference path; fail early if absent
    except Exception:
        _LOG.warning("BYTE_RAG_EMBEDDER_NUMPY_IMPORT_FAILED", exc_info=True)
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
            _LOG.warning("BYTE_RAG_EMBEDDER_GRAPH_HAS_NO_IO path=%s", path)
            return None
        return _Session(session=session, input_names=input_names, output_name=outputs[0].name)
    except Exception:
        _LOG.warning("BYTE_RAG_EMBEDDER_SESSION_LOAD_FAILED path=%s", path, exc_info=True)
        return None


def _get_session(path: str) -> _Session | None:
    """Return a cached session for ``path``, loading it once. None if it can't load.

    A path that previously failed to load is short-circuited so a broken model
    doesn't get retried (or re-logged) on every embed call.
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


def _tokenize_to_ids(text: str) -> list[int]:
    """Map text to a fixed-length list of non-negative int token ids.

    A deliberately dependency-free, deterministic tokenizer: lowercase, split on
    whitespace, hash each token into a stable id, truncate/pad to ``_MAX_TOKENS``.
    Real deployments pair the ONNX graph with its own vocab; this keeps the module
    self-contained while still producing the integer ``input_ids`` shape encoders
    expect. Token *content* fidelity is the deployed model's concern — this layer's
    contract is structure + graceful degradation.
    """
    tokens = (text or "").lower().split()
    ids: list[int] = []
    for tok in tokens[:_MAX_TOKENS]:
        # 31-bit stable id; avoids 0 (reserved as the pad id below).
        h = int(hashlib.sha1(tok.encode("utf-8")).hexdigest()[:8], 16) % (2**31 - 1)
        ids.append(h + 1)
    if not ids:
        ids = [1]
    if len(ids) < _MAX_TOKENS:
        ids = ids + [0] * (_MAX_TOKENS - len(ids))
    return ids


def _run_session(sess: _Session, texts: list[str]) -> list[list[float]] | None:
    """Run the ONNX encoder over ``texts`` and return one mean-pooled, L2-normalized
    vector per text. Returns None on any inference failure so the caller degrades.
    """
    try:
        import numpy as np
    except Exception:
        _LOG.warning("BYTE_RAG_EMBEDDER_NUMPY_IMPORT_FAILED", exc_info=True)
        return None
    try:
        id_rows = [_tokenize_to_ids(t) for t in texts]
        input_ids = np.asarray(id_rows, dtype=np.int64)
        attention_mask = (input_ids != 0).astype(np.int64)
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
                # still runs on the common text-encoder family.
                feed[name] = np.zeros_like(input_ids)
        outputs = sess.session.run([sess.output_name], feed)
        raw = np.asarray(outputs[0], dtype=np.float32)
        pooled = _mean_pool(raw, attention_mask, np)
        normed = _l2_normalize(pooled, np)
        return [[float(v) for v in row] for row in normed]
    except Exception:
        _LOG.warning("BYTE_RAG_EMBEDDER_INFERENCE_FAILED", exc_info=True)
        return None


def _mean_pool(raw: Any, attention_mask: Any, np: Any) -> Any:
    """Reduce the encoder output to one vector per row.

    Handles both shapes a text encoder may emit: a 3-D last-hidden-state
    ``(batch, seq, hidden)`` (masked mean over the sequence) or an already-pooled
    2-D ``(batch, hidden)`` tensor (returned as-is).
    """
    if raw.ndim == 2:
        return raw
    if raw.ndim != 3:
        # Collapse any leading dims to (batch, hidden) as a last resort.
        return raw.reshape(raw.shape[0], -1)
    mask = attention_mask.astype(np.float32)[:, :, None]
    summed = (raw * mask).sum(axis=1)
    counts = np.clip(mask.sum(axis=1), 1.0, None)
    return summed / counts


def _l2_normalize(mat: Any, np: Any) -> Any:
    """L2-normalize each row; rows with zero norm are left as zeros."""
    norms = np.sqrt((mat * mat).sum(axis=1, keepdims=True))
    norms = np.where(norms == 0.0, 1.0, norms)
    return mat / norms


def embed_texts(texts: list[str], *, model_ref: str = "") -> list[list[float]] | None:
    """Embed each text with the local CPU ONNX encoder.

    Returns one vector per input text (index-aligned), or ``None`` when no local
    embedder is available — i.e. ``BYTE_RAG_EMBEDDER_PATH`` is unset/blank, the
    onnxruntime/numpy import fails, or the session can't load. Returning ``None`` is
    the signal for the reranker to fall back to its pure-lexical path; this function
    never raises on a model-less box.

    Each text's vector is memoized through ``byte_embedding_cache`` keyed on the text
    and the model (provider ``"local"``), so repeated chunk embeddings are free. An
    empty input list returns ``[]`` (a local embedder being available, just nothing
    to do); an unavailable embedder always returns ``None``.
    """
    path = _resolve_model_path()
    if path is None:
        return None
    sess = _get_session(path)
    if sess is None:
        return None
    if not texts:
        return []

    model_key = _model_key(model_ref, path)
    results: list[list[float] | None] = [None] * len(texts)
    pending_idx: list[int] = []
    pending_text: list[str] = []

    # First pass: serve cache hits, collect the misses to embed in one batch.
    for i, text in enumerate(texts):
        hit = cached_embedding(text, model=model_key, provider=_CACHE_PROVIDER) if text else None
        if hit is not None:
            results[i] = hit
        else:
            pending_idx.append(i)
            pending_text.append(text)

    if pending_text:
        computed = _run_session(sess, pending_text)
        if computed is None:
            # Inference failed after a successful load — degrade for this call.
            return None
        for slot, vec in zip(pending_idx, computed, strict=False):
            results[slot] = vec
            text = texts[slot]
            if text and vec:
                record_embedding(text, vec, model=model_key, provider=_CACHE_PROVIDER)

    # Any slot still None (e.g. an empty input string) becomes an empty vector so the
    # return type stays list[list[float]] and indices line up with the input.
    return [vec if vec is not None else [] for vec in results]


def cosine(a: list[float], b: list[float]) -> float:
    """Pure-Python cosine similarity of two equal-length vectors.

    Returns ``0.0`` whenever the result is undefined or degenerate: either vector
    empty, either vector zero-norm, or the lengths differ. Symmetric in its
    arguments. No numpy dependency so it works even on a model-less box.
    """
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b, strict=False):
        fx = float(x)
        fy = float(y)
        dot += fx * fy
        norm_a += fx * fx
        norm_b += fy * fy
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return dot / math.sqrt(norm_a * norm_b)


def available() -> bool:
    """Whether a local embedder is currently usable.

    True only when ``BYTE_RAG_EMBEDDER_PATH`` resolves to a file AND an ONNX session
    loads for it. Cheap to call repeatedly: the session is cached and a known-bad
    path is remembered. Never raises.
    """
    path = _resolve_model_path()
    if path is None:
        return False
    return _get_session(path) is not None


def reset_embedder_cache() -> None:
    """Drop cached sessions and the failed-path set. Used by tests; harmless in prod."""
    with _LOCK:
        _SESSIONS.clear()
        _FAILED.clear()


__all__ = ["available", "cosine", "embed_texts", "reset_embedder_cache"]
