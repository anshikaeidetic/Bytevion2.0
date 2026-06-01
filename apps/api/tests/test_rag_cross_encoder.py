"""byte_rag.cross_encoder unit tests — graceful degradation + pure-Python helpers.

These run with NO model present and without onnxruntime: the cross-encoder is the
optional R4 re-scoring phase of the Byte reranker, so the contract under test is that
it returns None / False (never raises) when ``BYTE_RAG_CROSS_ENCODER_PATH`` is unset or
points at nothing loadable, that importing the module is free (no onnxruntime), and that
the dependency-free pair-encoding / score-reduction helpers are deterministic and correct.
We clear the env var explicitly so an ambient setting on the dev box can't change results.
"""

from __future__ import annotations

import sys
from itertools import pairwise

import pytest
from byte_rag import cross_encoder
from byte_rag.cross_encoder import available, score_pairs, sigmoid


@pytest.fixture(autouse=True)
def _no_local_model(monkeypatch: pytest.MonkeyPatch) -> None:
    # Guarantee no model is configured regardless of the host environment, and drop any
    # session cached by an earlier configured run.
    monkeypatch.delenv("BYTE_RAG_CROSS_ENCODER_PATH", raising=False)
    cross_encoder.reset_cross_encoder_cache()


# --- graceful degradation: no model present -------------------------------------


def test_score_pairs_returns_none_when_path_unset() -> None:
    assert score_pairs("q", ["a", "b"]) is None


def test_score_pairs_returns_none_with_model_ref_but_no_path() -> None:
    # Passing a logical model name must not conjure a cross-encoder out of thin air.
    assert score_pairs("q", ["a"], model_ref="byte-rerank-ce") is None


def test_score_pairs_empty_list_returns_none_when_unavailable() -> None:
    # No cross-encoder configured ⇒ None even for empty input (caller falls back).
    assert score_pairs("q", []) is None


def test_available_is_false_when_path_unset() -> None:
    assert available() is False


def test_blank_path_is_treated_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BYTE_RAG_CROSS_ENCODER_PATH", "   ")
    cross_encoder.reset_cross_encoder_cache()
    assert available() is False
    assert score_pairs("q", ["x"]) is None


def test_nonexistent_model_path_degrades(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    # A configured-but-missing file must degrade to unavailable, never raise.
    missing = tmp_path / "no-such-cross-encoder.onnx"
    monkeypatch.setenv("BYTE_RAG_CROSS_ENCODER_PATH", str(missing))
    cross_encoder.reset_cross_encoder_cache()
    assert available() is False
    assert score_pairs("q", ["a", "b"]) is None


def test_resolve_model_path_none_when_unset() -> None:
    assert cross_encoder._resolve_model_path() is None


def test_resolve_model_path_strips_and_reads_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BYTE_RAG_CROSS_ENCODER_PATH", "  /models/ce.onnx  ")
    assert cross_encoder._resolve_model_path() == "/models/ce.onnx"


# --- import is free: never costs onnxruntime ------------------------------------


def test_import_does_not_load_onnxruntime() -> None:
    # Importing the module (done at the top of this file) must not import onnxruntime —
    # the dependency is lazy so a model-less box pays nothing. Calling the degraded paths
    # must not import it either.
    # Other suite tests may have already loaded onnxruntime, so assert the degraded paths don't
    # *newly* import it (a global absence would be contaminated by unrelated tests).
    had_ort = "onnxruntime" in sys.modules
    available()
    score_pairs("q", ["a", "b"])
    if not had_ort:
        assert "onnxruntime" not in sys.modules


# --- _model_key: stable, diagnostic-only ----------------------------------------


def test_model_key_prefers_explicit_ref() -> None:
    assert cross_encoder._model_key("byte-rerank-ce", "/some/path.onnx") == "byte-rerank-ce"


def test_model_key_falls_back_to_path_hash() -> None:
    key_a = cross_encoder._model_key("", "/models/a.onnx")
    key_b = cross_encoder._model_key("", "/models/b.onnx")
    assert key_a.startswith("byte-rag-cross-encoder:")
    assert key_a != key_b
    # Stable for the same path.
    assert key_a == cross_encoder._model_key("", "/models/a.onnx")


# --- _token_ids: deterministic, dependency-free ---------------------------------


def test_token_ids_are_above_reserved_structural_ids() -> None:
    ids = cross_encoder._token_ids("the quick brown fox")
    assert len(ids) == 4
    assert all(isinstance(i, int) and i >= cross_encoder._FIRST_CONTENT_ID for i in ids)


def test_token_ids_empty_text_is_empty_list() -> None:
    assert cross_encoder._token_ids("") == []
    assert cross_encoder._token_ids("   ") == []


def test_token_ids_is_deterministic() -> None:
    assert cross_encoder._token_ids("hello world") == cross_encoder._token_ids("hello world")


# --- _encode_pair: fixed-length [CLS] query [SEP] text [SEP] --------------------


def test_encode_pair_is_fixed_length_with_aligned_types() -> None:
    query_ids = cross_encoder._token_ids("what is byte")
    ids, types = cross_encoder._encode_pair(query_ids, "byte is a gateway")
    assert len(ids) == cross_encoder._MAX_TOKENS
    assert len(types) == cross_encoder._MAX_TOKENS
    # Leading classifier token, then the query in segment 0.
    assert ids[0] == cross_encoder._CLS_ID
    assert types[0] == 0
    # The query segment is closed by a [SEP]; everything after it is segment 1.
    assert cross_encoder._SEP_ID in ids


def test_encode_pair_marks_two_segments() -> None:
    query_ids = cross_encoder._token_ids("alpha")
    ids, types = cross_encoder._encode_pair(query_ids, "beta gamma")
    # [CLS] alpha [SEP] -> 3 leading segment-0 positions.
    assert types[:3] == [0, 0, 0]
    assert ids[1] == query_ids[0]
    assert ids[2] == cross_encoder._SEP_ID
    # The remainder is the text segment (type 1), and both segments are present.
    assert set(types) == {0, 1}


def test_encode_pair_empty_text_still_valid() -> None:
    query_ids = cross_encoder._token_ids("alpha beta")
    ids, types = cross_encoder._encode_pair(query_ids, "")
    assert len(ids) == cross_encoder._MAX_TOKENS
    assert len(types) == cross_encoder._MAX_TOKENS
    # Pure padding fills out the text segment; the final non-pad token is a [SEP].
    assert ids[0] == cross_encoder._CLS_ID
    non_pad = [i for i in ids if i != cross_encoder._PAD_ID]
    assert non_pad[-1] == cross_encoder._SEP_ID


def test_encode_pair_truncates_long_text_to_budget() -> None:
    query_ids = cross_encoder._token_ids("q")
    long_text = " ".join(f"tok{i}" for i in range(5000))
    ids, types = cross_encoder._encode_pair(query_ids, long_text)
    assert len(ids) == cross_encoder._MAX_TOKENS
    assert len(types) == cross_encoder._MAX_TOKENS
    # Truncated text segments are still closed by a trailing [SEP] (no dangling content).
    assert ids[-1] == cross_encoder._SEP_ID


def test_encode_pair_truncates_overlong_query_to_budget() -> None:
    # Query alone overflows the budget: head is kept and a trailing [SEP] is forced.
    query_ids = cross_encoder._token_ids(" ".join(f"q{i}" for i in range(5000)))
    ids, types = cross_encoder._encode_pair(query_ids, "ignored because no room")
    assert len(ids) == cross_encoder._MAX_TOKENS
    assert len(types) == cross_encoder._MAX_TOKENS
    assert ids[0] == cross_encoder._CLS_ID
    assert ids[-1] == cross_encoder._SEP_ID


# --- _reduce_scores: shape handling without numpy-the-runtime -------------------
# These use a tiny fake ndarray so the reduction logic is exercised without importing
# the real numpy/onnxruntime: the module only relies on .ndim, .shape, slicing, and
# .reshape on the array it is handed.


class _FakeArray:
    """Minimal stand-in for the slice of the numpy API _reduce_scores touches."""

    def __init__(self, rows: list) -> None:
        self._rows = rows

    @property
    def ndim(self) -> int:
        first = self._rows[0] if self._rows else None
        return 2 if isinstance(first, list) else 1

    @property
    def shape(self) -> tuple[int, ...]:
        if self.ndim == 1:
            return (len(self._rows),)
        return (len(self._rows), len(self._rows[0]) if self._rows else 0)

    def __getitem__(self, key):
        # Supports arr[:, col] and arr[:, -1] column selection used by the reducer.
        if isinstance(key, tuple):
            _, col = key
            return _FakeArray([row[col] for row in self._rows])
        raise KeyError(key)

    def __sub__(self, other: _FakeArray) -> _FakeArray:
        # Element-wise column subtraction (real numpy supports it); used by the
        # two-class relevant-minus-irrelevant reduction.
        return _FakeArray([a - b for a, b in zip(self._rows, other._rows, strict=False)])

    def reshape(self, n: int, _cols: int) -> _FakeArray:
        # Only the (batch, -1) collapse is used; rows are already row-shaped here.
        return self

    def __iter__(self):
        return iter(self._rows)


class _FakeNp:
    pass


def test_reduce_scores_1d_logits_used_as_is() -> None:
    arr = _FakeArray([0.9, -0.2, 1.4])
    out = cross_encoder._reduce_scores(arr, 3, _FakeNp())
    assert out == [pytest.approx(0.9), pytest.approx(-0.2), pytest.approx(1.4)]


def test_reduce_scores_2d_single_column_is_squeezed() -> None:
    arr = _FakeArray([[0.5], [1.5]])
    out = cross_encoder._reduce_scores(arr, 2, _FakeNp())
    assert out == [pytest.approx(0.5), pytest.approx(1.5)]


def test_reduce_scores_2d_two_class_is_relevant_minus_irrelevant() -> None:
    # [irrelevant_logit, relevant_logit] -> relevant - irrelevant (higher = more relevant).
    arr = _FakeArray([[0.2, 0.9], [0.8, 0.1]])
    out = cross_encoder._reduce_scores(arr, 2, _FakeNp())
    assert out[0] == pytest.approx(0.7)
    assert out[1] == pytest.approx(-0.7)
    # Ordering: the first pair (positive margin) outranks the second (negative margin).
    assert out[0] > out[1]


def test_reduce_scores_wide_head_falls_back_to_last_column() -> None:
    arr = _FakeArray([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    out = cross_encoder._reduce_scores(arr, 2, _FakeNp())
    assert out == [pytest.approx(0.3), pytest.approx(0.6)]


def test_reduce_scores_batch_mismatch_returns_none() -> None:
    # A batch dimension that doesn't match the input count must yield None, never a
    # mis-aligned score list.
    arr = _FakeArray([0.9, -0.2])
    assert cross_encoder._reduce_scores(arr, 3, _FakeNp()) is None


# --- sigmoid: numerically stable, monotone --------------------------------------


def test_sigmoid_zero_is_half() -> None:
    assert sigmoid(0.0) == pytest.approx(0.5)


def test_sigmoid_is_bounded_in_open_unit_interval() -> None:
    # For moderate logits the result is strictly inside (0, 1). At extreme magnitudes
    # float64 legitimately saturates to exactly 0.0/1.0 — that is covered separately by
    # test_sigmoid_large_magnitudes_do_not_overflow.
    for z in (-15.0, -3.0, -0.5, 0.0, 0.5, 3.0, 15.0):
        v = sigmoid(z)
        assert 0.0 < v < 1.0


def test_sigmoid_is_monotone_increasing() -> None:
    zs = [-5.0, -1.0, 0.0, 1.0, 5.0]
    vals = [sigmoid(z) for z in zs]
    assert vals == sorted(vals)
    assert all(a < b for a, b in pairwise(vals))


def test_sigmoid_large_magnitudes_do_not_overflow() -> None:
    # The branch on the sign of the input keeps math.exp from overflowing either way.
    assert sigmoid(1000.0) == pytest.approx(1.0)
    assert sigmoid(-1000.0) == pytest.approx(0.0)


# --- reset hook ------------------------------------------------------------------


def test_reset_cross_encoder_cache_clears_failed_paths(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    # Point at a missing file so the path gets memoized as failed, then confirm the reset
    # hook clears that memo (the path can be retried after the cache is dropped).
    missing = tmp_path / "ce.onnx"
    monkeypatch.setenv("BYTE_RAG_CROSS_ENCODER_PATH", str(missing))
    cross_encoder.reset_cross_encoder_cache()
    assert available() is False
    assert str(missing) in cross_encoder._FAILED
    cross_encoder.reset_cross_encoder_cache()
    assert not cross_encoder._FAILED
    assert not cross_encoder._SESSIONS


# --- _reduce_scores: the ndim > 2 fallback with a real numpy array ---------------
# The _FakeArray cases above cover 1-D / (b,1) / (b,2) / wide; the >2-D collapse path
# uses .reshape, which is cleanest to exercise with a real ndarray (numpy ships).


def test_reduce_scores_three_dim_collapses_to_last_column() -> None:
    np = pytest.importorskip("numpy")
    # (batch=2, 2, 2): the reducer reshapes to (batch, -1) and takes the last column.
    arr = np.asarray([[[0.0, 1.0], [0.0, 2.0]], [[0.0, 3.0], [0.0, 4.0]]], dtype=np.float32)
    out = cross_encoder._reduce_scores(arr, 2, np)
    assert out == [pytest.approx(2.0), pytest.approx(4.0)]


def test_reduce_scores_three_dim_batch_mismatch_returns_none() -> None:
    np = pytest.importorskip("numpy")
    arr = np.zeros((2, 2, 2), dtype=np.float32)
    # Wrong expected count -> None even via the >2-D path (never mis-aligned scores).
    assert cross_encoder._reduce_scores(arr, 5, np) is None


# --- end-to-end inference via a deterministic fake ONNX cross-encoder session ----
# A fake onnxruntime module (sys.modules) whose InferenceSession returns plausible
# relevance logits as a real numpy ndarray, so _build_session -> _get_session ->
# score_pairs -> _run_session -> _reduce_scores execute without a real model/runtime.


class _FakeCeSession:
    """Stand-in for onnxruntime.InferenceSession used by byte_rag.cross_encoder.

    ``run`` returns one ndarray of relevance logits shaped by ``mode`` so every branch
    of _reduce_scores is reachable. ``scores`` seeds a deterministic relevance per text
    so ordering assertions are stable.
    """

    def __init__(self, input_names, *, mode: str = "logit1d", scores=None) -> None:
        self._input_names = list(input_names)
        self._mode = mode
        self._scores = scores

    def get_inputs(self):
        return [type("I", (), {"name": n})() for n in self._input_names]

    def get_outputs(self):
        return [type("O", (), {"name": "logits"})()]

    def run(self, output_names, feed):
        import numpy as np

        n = int(np.asarray(feed["input_ids"]).shape[0])
        vals = list(self._scores) if self._scores is not None else [float(i) for i in range(n)]
        vals = (vals + [0.0] * n)[:n]
        if self._mode == "logit1d":
            return [np.asarray(vals, dtype=np.float32)]
        if self._mode == "reg2d":
            return [np.asarray([[v] for v in vals], dtype=np.float32)]
        if self._mode == "twoclass":
            # [irrelevant, relevant] so relevant - irrelevant == the seeded score.
            return [np.asarray([[0.0, v] for v in vals], dtype=np.float32)]
        if self._mode == "wide":
            return [np.asarray([[0.0, 0.0, v] for v in vals], dtype=np.float32)]
        if self._mode == "mismatch":
            # One extra row so the batch dim won't line up with the input count.
            return [np.asarray([*vals, 0.0], dtype=np.float32)]
        if self._mode == "raise":
            raise RuntimeError("synthetic inference failure")
        raise AssertionError(f"unknown fake mode {self._mode}")


class _FakeCeOrtModule:
    """Minimal fake of the onnxruntime module surface _build_session touches."""

    class GraphOptimizationLevel:
        ORT_ENABLE_ALL = 99

    class SessionOptions:
        def __init__(self) -> None:
            self.intra_op_num_threads = 0
            self.inter_op_num_threads = 0
            self.graph_optimization_level = 0

    def __init__(self, *, session_factory, raise_on_load: bool = False, input_names=None) -> None:
        self._session_factory = session_factory
        self._raise_on_load = raise_on_load
        self._input_names = list(input_names) if input_names is not None else ["input_ids", "attention_mask", "token_type_ids"]

    def InferenceSession(self, path, *, sess_options=None, providers=None):
        if self._raise_on_load:
            raise RuntimeError("synthetic load failure")
        return self._session_factory(self._input_names)


def _install_fake_ort(monkeypatch, *, mode="logit1d", scores=None, raise_on_load=False, input_names=None):
    """Point byte_rag.cross_encoder's lazy ``import onnxruntime`` at a fake module."""

    def factory(names):
        return _FakeCeSession(names, mode=mode, scores=scores)

    fake = _FakeCeOrtModule(session_factory=factory, raise_on_load=raise_on_load, input_names=input_names)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)
    return fake


def _configure_model(monkeypatch, tmp_path, name="cross-encoder.onnx"):
    model = tmp_path / name
    model.write_bytes(b"\x00fake-onnx\x00")
    monkeypatch.setenv("BYTE_RAG_CROSS_ENCODER_PATH", str(model))
    cross_encoder.reset_cross_encoder_cache()
    return model


def test_available_true_with_fake_session(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _configure_model(monkeypatch, tmp_path)
    _install_fake_ort(monkeypatch, mode="logit1d")
    assert available() is True
    # Second call hits the cached-session short-circuit in _get_session.
    assert available() is True


def test_score_pairs_one_score_per_text_1d_head(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _configure_model(monkeypatch, tmp_path)
    _install_fake_ort(monkeypatch, mode="logit1d", scores=[2.0, 0.5, -1.0])
    out = score_pairs("the query", ["a", "b", "c"])
    assert out is not None
    assert len(out) == 3
    assert out == [pytest.approx(2.0), pytest.approx(0.5), pytest.approx(-1.0)]
    # Higher logit == more relevant, so ordering is preserved.
    assert out[0] > out[1] > out[2]


def test_score_pairs_regression_head_squeezed(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _configure_model(monkeypatch, tmp_path)
    _install_fake_ort(monkeypatch, mode="reg2d", scores=[1.0, 3.0])
    out = score_pairs("q", ["x", "y"])
    assert out == [pytest.approx(1.0), pytest.approx(3.0)]


def test_score_pairs_two_class_head_is_relevant_minus_irrelevant(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _configure_model(monkeypatch, tmp_path)
    _install_fake_ort(monkeypatch, mode="twoclass", scores=[0.9, -0.4])
    out = score_pairs("q", ["x", "y"])
    assert out == [pytest.approx(0.9), pytest.approx(-0.4)]


def test_score_pairs_wide_head_uses_last_column(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _configure_model(monkeypatch, tmp_path)
    _install_fake_ort(monkeypatch, mode="wide", scores=[0.3, 0.6, 0.9])
    out = score_pairs("q", ["x", "y", "z"])
    assert out == [pytest.approx(0.3), pytest.approx(0.6), pytest.approx(0.9)]


def test_score_pairs_empty_texts_returns_empty_when_available(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _configure_model(monkeypatch, tmp_path)
    _install_fake_ort(monkeypatch, mode="logit1d")
    # A loadable cross-encoder is usable; there is just nothing to score -> [].
    assert score_pairs("q", []) == []


def test_score_pairs_coerces_non_string_texts(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _configure_model(monkeypatch, tmp_path)
    _install_fake_ort(monkeypatch, mode="logit1d", scores=[1.0, 2.0, 3.0])
    # None / non-str entries are coerced to strings before encoding; one score per input.
    out = score_pairs("q", ["real", None, 123])
    assert out is not None
    assert len(out) == 3


def test_score_pairs_with_model_ref_runs_end_to_end(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _configure_model(monkeypatch, tmp_path)
    _install_fake_ort(monkeypatch, mode="logit1d", scores=[0.1, 0.2])
    # The model_ref is threaded through _model_key for log correlation; scores still flow.
    out = score_pairs("q", ["a", "b"], model_ref="byte-rerank-ce")
    assert out == [pytest.approx(0.1), pytest.approx(0.2)]


def test_score_pairs_feeds_unknown_extra_input_as_zeros(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _configure_model(monkeypatch, tmp_path)
    # A graph declaring an unrecognized input: _run_session feeds it zeros shaped like
    # input_ids rather than choke, so inference still runs.
    _install_fake_ort(
        monkeypatch,
        mode="logit1d",
        scores=[1.0, 2.0],
        input_names=["input_ids", "attention_mask", "token_type_ids", "position_ids"],
    )
    out = score_pairs("q", ["a", "b"])
    assert out == [pytest.approx(1.0), pytest.approx(2.0)]


def test_score_pairs_batch_mismatch_degrades_to_none(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _configure_model(monkeypatch, tmp_path)
    # The head emits one more row than texts; _reduce_scores returns None and the call
    # degrades to None rather than mis-aligning scores to chunks.
    _install_fake_ort(monkeypatch, mode="mismatch", scores=[1.0, 2.0])
    assert available() is True
    assert score_pairs("q", ["a", "b"]) is None


def test_score_pairs_returns_none_when_inference_raises(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _configure_model(monkeypatch, tmp_path)
    # .run() raises; _run_session's broad except swallows it and returns None.
    _install_fake_ort(monkeypatch, mode="raise")
    assert available() is True
    assert score_pairs("q", ["a", "b"]) is None


def test_build_session_graph_with_no_io_degrades(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _configure_model(monkeypatch, tmp_path)

    class _NoIoSession:
        def get_inputs(self):
            return []

        def get_outputs(self):
            return []

    fake = _FakeCeOrtModule(session_factory=lambda _names: _NoIoSession())
    monkeypatch.setattr(fake, "InferenceSession", lambda *a, **k: _NoIoSession())
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)
    assert available() is False
    assert score_pairs("q", ["a"]) is None


def test_build_session_load_exception_degrades(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _configure_model(monkeypatch, tmp_path)
    _install_fake_ort(monkeypatch, mode="logit1d", raise_on_load=True)
    assert available() is False
    assert score_pairs("q", ["a"]) is None


def test_onnxruntime_import_failure_degrades(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _configure_model(monkeypatch, tmp_path)
    # A None entry makes `import onnxruntime` raise ImportError -> import-failed branch.
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    assert available() is False
    assert score_pairs("q", ["a"]) is None


def test_numpy_import_failure_degrades(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _configure_model(monkeypatch, tmp_path)
    _install_fake_ort(monkeypatch, mode="logit1d")
    # numpy import fails AFTER onnxruntime imports OK -> numpy-import-failed branch.
    monkeypatch.setitem(sys.modules, "numpy", None)
    assert available() is False
    assert score_pairs("q", ["a"]) is None


def test_get_session_reuses_existing_after_concurrent_build(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    model = _configure_model(monkeypatch, tmp_path)
    _install_fake_ort(monkeypatch, mode="logit1d")
    # Simulate another thread caching a session between our build and the re-lock: the
    # pre-existing instance must win over the freshly built one.
    sentinel = cross_encoder._Session(session=object(), input_names=["input_ids"], output_name="logits")
    real_build = cross_encoder._build_session

    def build_then_inject(path):
        built = real_build(path)
        with cross_encoder._LOCK:
            cross_encoder._SESSIONS[path] = sentinel
        return built

    monkeypatch.setattr(cross_encoder, "_build_session", build_then_inject)
    got = cross_encoder._get_session(str(model))
    assert got is sentinel


# --- real WordPiece tokenizer path: vocab baked next to the model --------------------


def test_cross_encoder_builds_real_tokenizer_and_scores(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    # A <model>.vocab.txt beside the ONNX makes _build_session load a real tokenizer, so the pair is
    # encoded with the model's actual [CLS]/[SEP]/[PAD] + content ids (meaningful) rather than hashes.
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "alpha", "beta", "gamma", "query"]
    model = tmp_path / "cross-encoder.onnx"
    model.write_bytes(b"\x00fake-onnx\x00")
    (tmp_path / "cross-encoder.vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    monkeypatch.setenv("BYTE_RAG_CROSS_ENCODER_PATH", str(model))
    cross_encoder.reset_cross_encoder_cache()
    _install_fake_ort(monkeypatch, mode="logit1d", scores=[2.0, -1.0])

    sess = cross_encoder._get_session(str(model))
    assert sess is not None and sess.tokenizer is not None
    assert (sess.tokenizer.cls_id, sess.tokenizer.sep_id, sess.tokenizer.pad_id) == (2, 3, 0)
    out = cross_encoder.score_pairs("query alpha", ["alpha beta", "gamma"])
    assert out == [2.0, -1.0]  # one score per text; the real-tokenizer encode path executed
