"""byte_compressor.local unit tests — graceful degradation + dependency-free helpers.

These run with NO model present and WITHOUT onnxruntime: the C4 token pruner is an
optional local phase, so the contract under test is that every entry point returns
``None`` / ``False`` (never raises) when ``BYTE_COMPRESSOR_PRUNER_PATH`` is unset or
points at nothing loadable, that importing the module never costs onnxruntime, and that
the pure-Python tokenize / select / rebuild helpers are correct and deterministic. We
clear the env var explicitly so an ambient setting on the dev box can't change results.
"""

from __future__ import annotations

import sys

import pytest
from byte_compressor import local
from byte_compressor.local import available, prune


@pytest.fixture(autouse=True)
def _no_local_model(monkeypatch: pytest.MonkeyPatch) -> None:
    # Guarantee no model is configured regardless of the host environment, and drop any
    # session cached by an earlier configured run.
    monkeypatch.delenv("BYTE_COMPRESSOR_PRUNER_PATH", raising=False)
    local.reset_pruner_cache()


# --- import cost: lazy, never pulls onnxruntime ----------------------------------


def test_import_does_not_load_onnxruntime() -> None:
    # Importing the module (done at file load) must not import onnxruntime/numpy via
    # this module. They are heavy and may be absent; the contract is lazy import only.
    # If some *other* already-imported module pulled them in, that's not our doing — so
    # we re-import fresh and assert the act of importing local didn't add them.
    sys.modules.pop("byte_compressor.local", None)
    had_ort = "onnxruntime" in sys.modules
    importlib_reimport = __import__("byte_compressor.local", fromlist=["local"])
    assert importlib_reimport is not None
    if not had_ort:
        assert "onnxruntime" not in sys.modules


# --- graceful degradation: no model present --------------------------------------


def test_prune_returns_none_when_path_unset() -> None:
    assert prune("some text here", target_keep=0.5) is None


def test_prune_returns_none_with_model_ref_but_no_path() -> None:
    # Passing a logical model name must not conjure a pruner out of thin air.
    assert prune("some text here", target_keep=0.5, model_ref="byte-pruner-v1") is None


def test_prune_empty_text_returns_none_when_unavailable() -> None:
    # No pruner configured ⇒ None even for empty input (caller falls back to C1).
    assert prune("", target_keep=0.5) is None


def test_available_is_false_when_path_unset() -> None:
    assert available() is False


def test_blank_path_is_treated_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BYTE_COMPRESSOR_PRUNER_PATH", "   ")
    local.reset_pruner_cache()
    assert available() is False
    assert prune("hello world", target_keep=0.5) is None


def test_nonexistent_model_path_degrades(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    # A configured-but-missing file must degrade to unavailable, never raise.
    missing = tmp_path / "no-such-pruner.onnx"
    monkeypatch.setenv("BYTE_COMPRESSOR_PRUNER_PATH", str(missing))
    local.reset_pruner_cache()
    assert available() is False
    assert prune("alpha beta gamma", target_keep=0.5) is None


def test_directory_as_model_path_degrades(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    # A path that exists but is not a file (a directory) is not loadable ⇒ unavailable.
    monkeypatch.setenv("BYTE_COMPRESSOR_PRUNER_PATH", str(tmp_path))
    local.reset_pruner_cache()
    assert available() is False
    assert prune("alpha beta gamma", target_keep=0.5) is None


def test_garbage_model_file_degrades(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    # A file that exists but is not a valid ONNX graph must degrade, not raise — and a
    # second call must reuse the remembered-bad-path memo (still None, still no raise).
    bad = tmp_path / "not-really.onnx"
    bad.write_bytes(b"this is not an onnx model")
    monkeypatch.setenv("BYTE_COMPRESSOR_PRUNER_PATH", str(bad))
    local.reset_pruner_cache()
    assert available() is False
    assert prune("alpha beta gamma delta", target_keep=0.5) is None
    # Second call: known-bad path short-circuits, still unavailable.
    assert available() is False


def test_resolve_model_path_none_when_unset() -> None:
    assert local._resolve_model_path() is None


# --- _model_key: stable, ref-preferring, path-disambiguating ---------------------


def test_model_key_prefers_explicit_ref() -> None:
    assert local._model_key("byte-pruner-v1", "/some/path.onnx") == "byte-pruner-v1"


def test_model_key_falls_back_to_path_hash() -> None:
    key_a = local._model_key("", "/models/a.onnx")
    key_b = local._model_key("", "/models/b.onnx")
    assert key_a.startswith("byte-compressor-pruner:")
    assert key_a != key_b
    # Stable for the same path.
    assert key_a == local._model_key("", "/models/a.onnx")


# --- _tokenize_keep_gaps: exact, reversible partition ----------------------------


def test_tokenize_keep_gaps_roundtrips_simple() -> None:
    text = "the quick brown fox"
    tokens, gaps = local._tokenize_keep_gaps(text)
    assert tokens == ["the", "quick", "brown", "fox"]
    rebuilt = local._rebuild(tokens, gaps, set(range(len(tokens))))
    assert rebuilt == text


def test_tokenize_keep_gaps_roundtrips_with_leading_and_trailing_ws() -> None:
    text = "  hello\tworld \n"
    tokens, gaps = local._tokenize_keep_gaps(text)
    assert tokens == ["hello", "world"]
    rebuilt = local._rebuild(tokens, gaps, set(range(len(tokens))))
    assert rebuilt == text


def test_tokenize_keep_gaps_roundtrips_with_newlines() -> None:
    text = "alpha\n\nbeta gamma\n"
    tokens, gaps = local._tokenize_keep_gaps(text)
    assert tokens == ["alpha", "beta", "gamma"]
    rebuilt = local._rebuild(tokens, gaps, set(range(len(tokens))))
    assert rebuilt == text


def test_tokenize_keep_gaps_empty() -> None:
    tokens, gaps = local._tokenize_keep_gaps("")
    assert tokens == []
    # Rebuilding with no kept tokens yields the empty string.
    assert local._rebuild(tokens, gaps, set()) == ""


def test_tokenize_keep_gaps_whitespace_only() -> None:
    tokens, _gaps = local._tokenize_keep_gaps("   \n\t ")
    assert tokens == []


# --- _token_to_id: deterministic, non-negative, pad-avoiding ---------------------


def test_token_to_id_is_deterministic_and_positive() -> None:
    a = local._token_to_id("hello")
    b = local._token_to_id("hello")
    assert a == b
    assert isinstance(a, int) and a >= 1  # never the 0 pad id


def test_token_to_id_distinguishes_tokens() -> None:
    assert local._token_to_id("hello") != local._token_to_id("world")


# --- _select_kept: keeps the top fraction, deterministic -------------------------


def test_select_kept_keeps_top_fraction() -> None:
    scores = [0.1, 0.9, 0.2, 0.8]  # ranked: idx1, idx3, idx2, idx0
    kept = local._select_kept(scores, 0.5)
    assert kept == {1, 3}


def test_select_kept_keeps_at_least_one() -> None:
    scores = [0.1, 0.2, 0.3]
    kept = local._select_kept(scores, 0.0)
    assert len(kept) == 1
    # The single survivor is the highest-scoring token.
    assert kept == {2}


def test_select_kept_full_keep_keeps_all() -> None:
    scores = [0.4, 0.6, 0.5]
    assert local._select_kept(scores, 1.0) == {0, 1, 2}
    # Anything >= 1.0 keeps everything too.
    assert local._select_kept(scores, 1.5) == {0, 1, 2}


def test_select_kept_empty_scores() -> None:
    assert local._select_kept([], 0.5) == set()


def test_select_kept_ties_favor_earlier_index() -> None:
    # All equal ⇒ keep_count = round(4 * 0.5) = 2, and ties resolve to earliest indices.
    scores = [0.5, 0.5, 0.5, 0.5]
    assert local._select_kept(scores, 0.5) == {0, 1}


def test_select_kept_rounds_count() -> None:
    # 5 tokens at 0.5 ⇒ round(2.5) == 2 (banker's rounding to even), so two kept.
    scores = [0.9, 0.8, 0.7, 0.6, 0.5]
    kept = local._select_kept(scores, 0.5)
    assert len(kept) == 2
    assert kept == {0, 1}


# --- _rebuild: order-preserving, layout-aware ------------------------------------


def test_rebuild_drops_unkept_tokens_in_order() -> None:
    tokens, gaps = local._tokenize_keep_gaps("one two three four")
    # Keep only "one" and "three".
    rebuilt = local._rebuild(tokens, gaps, {0, 2})
    assert rebuilt == "one three"


def test_rebuild_no_leading_gap_when_first_token_dropped() -> None:
    tokens, gaps = local._tokenize_keep_gaps("  lead body tail")
    # Drop the first token ("lead"); the original leading whitespace must not resurface.
    rebuilt = local._rebuild(tokens, gaps, {1, 2})
    assert rebuilt == "body tail"
    assert not rebuilt.startswith(" ")


def test_rebuild_keeps_leading_gap_when_first_token_kept() -> None:
    tokens, gaps = local._tokenize_keep_gaps("  lead body")
    rebuilt = local._rebuild(tokens, gaps, {0, 1})
    assert rebuilt == "  lead body"


def test_rebuild_empty_keep_set_is_empty() -> None:
    tokens, gaps = local._tokenize_keep_gaps("anything at all")
    assert local._rebuild(tokens, gaps, set()) == ""


# --- _keep_from_logits: the three real output shapes + the degrade rank ----------
# These feed real numpy arrays straight into the reducer so the softmax/sigmoid math
# runs end-to-end without any session. numpy ships in prod via rapidocr-onnxruntime.


def test_keep_from_logits_binary_head_softmax_keep_class() -> None:
    np = pytest.importorskip("numpy")
    # (batch=1, seq=2, classes=2). Class index 1 is "keep": token 0 leans keep, token 1
    # leans drop, so token 0's keep-prob must exceed token 1's.
    raw = np.asarray([[[0.1, 2.0], [2.0, 0.1]]], dtype=np.float32)
    scores = local._keep_from_logits(raw, np)
    assert scores is not None
    vals = [float(s) for s in scores]
    assert len(vals) == 2
    assert all(0.0 <= v <= 1.0 for v in vals)
    assert vals[0] > vals[1]


def test_keep_from_logits_multiclass_head_uses_last_class() -> None:
    np = pytest.importorskip("numpy")
    # (batch=1, seq=2, classes=3): no universal keep index, so the LAST class is the
    # keep score. Token 0's last-class logit dominates, token 1's does not.
    raw = np.asarray([[[0.1, 0.2, 3.0], [3.0, 0.2, 0.1]]], dtype=np.float32)
    scores = local._keep_from_logits(raw, np)
    assert scores is not None
    vals = [float(s) for s in scores]
    assert len(vals) == 2
    assert vals[0] > vals[1]


def test_keep_from_logits_2d_is_sigmoid_per_token() -> None:
    np = pytest.importorskip("numpy")
    # (batch=1, seq=3): per-token score path -> sigmoid. 0.0 -> 0.5, large +/- saturate.
    raw = np.asarray([[0.0, 10.0, -10.0]], dtype=np.float32)
    scores = local._keep_from_logits(raw, np)
    assert scores is not None
    vals = [float(s) for s in scores]
    assert vals[0] == pytest.approx(0.5, abs=1e-6)
    assert vals[1] > 0.99
    assert vals[2] < 0.01


def test_keep_from_logits_unhandled_rank_returns_none() -> None:
    np = pytest.importorskip("numpy")
    # 4-D output has no defined keep reduction -> None (caller then degrades to None).
    raw = np.zeros((1, 2, 2, 2), dtype=np.float32)
    assert local._keep_from_logits(raw, np) is None


# --- _select_kept: the keep_count >= n clamp branch ------------------------------


def test_select_kept_high_fraction_clamps_to_all() -> None:
    # 3 tokens at 0.99 -> round(2.97) == 3 == n, so the keep_count>=n branch keeps all.
    scores = [0.1, 0.2, 0.3]
    assert local._select_kept(scores, 0.99) == {0, 1, 2}


# --- end-to-end inference via a deterministic fake ONNX session ------------------
# Strategy: stand up a fake onnxruntime module (sys.modules) whose InferenceSession
# returns plausible per-token logits as a real numpy ndarray, so _build_session ->
# _get_session -> prune -> _keep_scores -> _keep_from_logits -> _select_kept ->
# _rebuild all execute. No real model or real onnxruntime graph is required.


class _FakeOnnxSession:
    """Stand-in for onnxruntime.InferenceSession used by byte_compressor.local.

    ``input_names``/``outputs`` mimic what _build_session inspects; ``run`` returns a
    list with one ndarray of logits whose shape is driven by ``mode`` so each branch of
    _keep_from_logits is reachable. ``per_token_keep`` lets a test bias specific tokens
    toward keep so the rebuild result is predictable.
    """

    def __init__(self, input_names, *, mode: str = "binary", per_token_keep=None) -> None:
        self._input_names = list(input_names)
        self._mode = mode
        self._per_token_keep = per_token_keep

    def get_inputs(self):
        return [type("I", (), {"name": n})() for n in self._input_names]

    def get_outputs(self):
        return [type("O", (), {"name": "logits"})()]

    def run(self, output_names, feed):
        import numpy as np

        # Recover the real token count from the fed input_ids (shape (1, seq)).
        input_ids = feed["input_ids"]
        seq = int(np.asarray(input_ids).shape[1])
        keep = self._per_token_keep if self._per_token_keep is not None else [1.0] * seq
        keep = (list(keep) + [0.0] * seq)[:seq]
        if self._mode == "binary":
            rows = [[1.0 - k, k] for k in keep]  # class 1 == keep
            return [np.asarray([rows], dtype=np.float32)]
        if self._mode == "multiclass":
            rows = [[0.0, 0.5, k] for k in keep]  # last class == keep
            return [np.asarray([rows], dtype=np.float32)]
        if self._mode == "sigmoid":
            # (batch, seq): large +/- per-token logits -> sigmoid keep score.
            row = [6.0 if k >= 0.5 else -6.0 for k in keep]
            return [np.asarray([row], dtype=np.float32)]
        if self._mode == "badshape":
            # Wrong batch length so _keep_from_logits's len check trips -> None.
            return [np.asarray([[1.0, 0.0]], dtype=np.float32)]
        if self._mode == "raise":
            # Inference itself blows up; _keep_scores' broad except must swallow it.
            raise RuntimeError("synthetic inference failure")
        raise AssertionError(f"unknown fake mode {self._mode}")


class _FakeOrtModule:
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
        # The graph declares its input set; the factory builds the session over it.
        return self._session_factory(self._input_names)


def _install_fake_ort(monkeypatch, *, mode="binary", per_token_keep=None, raise_on_load=False, input_names=None):
    """Point byte_compressor.local's lazy ``import onnxruntime`` at a fake module."""

    def factory(names):
        return _FakeOnnxSession(names, mode=mode, per_token_keep=per_token_keep)

    fake = _FakeOrtModule(session_factory=factory, raise_on_load=raise_on_load, input_names=input_names)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)
    return fake


def _configure_model(monkeypatch, tmp_path, name="pruner.onnx"):
    model = tmp_path / name
    model.write_bytes(b"\x00fake-onnx\x00")
    monkeypatch.setenv("BYTE_COMPRESSOR_PRUNER_PATH", str(model))
    local.reset_pruner_cache()
    return model


def test_available_true_with_fake_session(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _configure_model(monkeypatch, tmp_path)
    _install_fake_ort(monkeypatch, mode="binary")
    assert local.available() is True
    # Second call hits the cached-session short-circuit in _get_session.
    assert local.available() is True


def test_prune_binary_head_keeps_high_scoring_tokens(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _configure_model(monkeypatch, tmp_path)
    # Keep tokens 0 and 2, drop token 1, via the binary "keep" class probabilities.
    _install_fake_ort(monkeypatch, mode="binary", per_token_keep=[1.0, 0.0, 1.0])
    out = local.prune("alpha beta gamma", target_keep=0.7)
    assert out is not None
    # 3 tokens at 0.7 -> round(2.1) == 2 kept; the two strongest are kept in order.
    assert out == "alpha gamma"
    # Pruned output is no longer than the input and order is preserved.
    assert len(out) <= len("alpha beta gamma")


def test_prune_multiclass_head_runs_end_to_end(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _configure_model(monkeypatch, tmp_path)
    _install_fake_ort(monkeypatch, mode="multiclass", per_token_keep=[1.0, 0.0, 0.0, 1.0])
    out = local.prune("one two three four", target_keep=0.5)
    assert out is not None
    # 4 tokens at 0.5 -> 2 kept (the two strongest), original relative order preserved.
    assert out == "one four"


def test_prune_sigmoid_head_runs_end_to_end(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _configure_model(monkeypatch, tmp_path)
    _install_fake_ort(monkeypatch, mode="sigmoid", per_token_keep=[1.0, 0.0, 1.0, 0.0])
    out = local.prune("aa bb cc dd", target_keep=0.5)
    assert out is not None
    tokens = out.split()
    # >= 1 token kept, no more tokens than the input, order preserved among survivors.
    assert 1 <= len(tokens) <= 4
    assert tokens == [t for t in ["aa", "bb", "cc", "dd"] if t in tokens]


def test_prune_keep_all_returns_full_text(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _configure_model(monkeypatch, tmp_path)
    _install_fake_ort(monkeypatch, mode="binary", per_token_keep=[1.0, 1.0, 1.0])
    text = "alpha beta gamma"
    # target_keep >= 1 keeps every token, so the reconstruction equals the input exactly.
    assert local.prune(text, target_keep=1.0) == text


def test_prune_tail_beyond_window_is_appended_verbatim(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _configure_model(monkeypatch, tmp_path)
    # Shrink the scoring window so the "tail kept verbatim" branch is reachable cheaply.
    monkeypatch.setattr(local, "_MAX_TOKENS", 3)
    # Within the 3-token window, drop token 1; the tail (tokens 3..) is kept verbatim.
    _install_fake_ort(monkeypatch, mode="binary", per_token_keep=[1.0, 0.0, 1.0])
    out = local.prune("a b c d e", target_keep=0.5)
    assert out is not None
    kept = out.split()
    # Everything past the window survives verbatim.
    assert "d" in kept and "e" in kept
    # The window's strongest survivor stays; the dropped middle token is gone.
    assert "a" in kept and "c" in kept
    assert "b" not in kept
    # Order is preserved overall.
    assert kept == [t for t in ["a", "b", "c", "d", "e"] if t in kept]


def test_prune_empty_text_returns_unchanged_when_available(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _configure_model(monkeypatch, tmp_path)
    _install_fake_ort(monkeypatch, mode="binary")
    # A loadable pruner returns empty/whitespace input unchanged (nothing to prune).
    assert local.prune("", target_keep=0.5) == ""
    assert local.prune("   \n\t ", target_keep=0.5) == "   \n\t "


def test_prune_returns_none_when_inference_yields_bad_shape(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _configure_model(monkeypatch, tmp_path)
    # The session loads, but its output length never matches the token count, so
    # _keep_scores returns None and prune degrades to None (no raise).
    _install_fake_ort(monkeypatch, mode="badshape")
    assert local.available() is True
    assert local.prune("alpha beta gamma", target_keep=0.5) is None


def test_prune_feeds_unknown_extra_input_as_zeros(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _configure_model(monkeypatch, tmp_path)
    # A graph that also declares an unrecognized input: _keep_scores must feed it zeros
    # shaped like input_ids rather than choke, so inference still runs end-to-end.
    _install_fake_ort(
        monkeypatch,
        mode="binary",
        per_token_keep=[1.0, 0.0, 1.0],
        input_names=["input_ids", "attention_mask", "token_type_ids", "position_ids"],
    )
    out = local.prune("alpha beta gamma", target_keep=0.7)
    assert out == "alpha gamma"


def test_prune_returns_none_when_inference_raises(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _configure_model(monkeypatch, tmp_path)
    # The session loads fine but .run() raises; _keep_scores swallows it and returns
    # None, so prune degrades to None without raising.
    _install_fake_ort(monkeypatch, mode="raise")
    assert local.available() is True
    assert local.prune("alpha beta gamma", target_keep=0.5) is None


def test_build_session_graph_with_no_io_degrades(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _configure_model(monkeypatch, tmp_path)

    class _NoIoSession:
        def get_inputs(self):
            return []

        def get_outputs(self):
            return []

    fake = _FakeOrtModule(session_factory=lambda _names: _NoIoSession())
    # Override InferenceSession to hand back a graph that declares no inputs/outputs.
    monkeypatch.setattr(fake, "InferenceSession", lambda *a, **k: _NoIoSession())
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)
    assert local.available() is False
    assert local.prune("alpha beta", target_keep=0.5) is None


def test_build_session_load_exception_degrades(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _configure_model(monkeypatch, tmp_path)
    # InferenceSession raises -> the broad except in _build_session swallows it -> None.
    _install_fake_ort(monkeypatch, mode="binary", raise_on_load=True)
    assert local.available() is False
    assert local.prune("alpha beta", target_keep=0.5) is None


def test_onnxruntime_import_failure_degrades(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _configure_model(monkeypatch, tmp_path)
    # A None entry in sys.modules makes `import onnxruntime` raise ImportError, hitting
    # the onnxruntime-import-failed branch of _build_session.
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    assert local.available() is False
    assert local.prune("alpha beta", target_keep=0.5) is None


def test_numpy_import_failure_degrades(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _configure_model(monkeypatch, tmp_path)
    _install_fake_ort(monkeypatch, mode="binary")
    # numpy import fails AFTER onnxruntime imports OK -> numpy-import-failed branch.
    monkeypatch.setitem(sys.modules, "numpy", None)
    assert local.available() is False
    assert local.prune("alpha beta", target_keep=0.5) is None


def test_get_session_reuses_existing_after_concurrent_build(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    model = _configure_model(monkeypatch, tmp_path)
    _install_fake_ort(monkeypatch, mode="binary")
    # Simulate another thread having cached a session between our build and re-lock:
    # pre-seed _SESSIONS so _get_session returns the pre-existing instance, not the
    # freshly built one (the race-resolution branch).
    sentinel = local._Session(session=object(), input_names=["input_ids"], output_name="logits")

    real_build = local._build_session

    def build_then_inject(path):
        built = real_build(path)
        # Mimic a concurrent winner populating the cache before we re-acquire the lock.
        with local._LOCK:
            local._SESSIONS[path] = sentinel
        return built

    monkeypatch.setattr(local, "_build_session", build_then_inject)
    got = local._get_session(str(model))
    assert got is sentinel


# --- real WordPiece tokenizer path: vocab baked next to the model --------------------
# When a <model>.vocab.txt sits beside the ONNX, _build_session loads a real tokenizer so the
# fed input_ids are the model's actual vocab ids (meaningful), and per-subword keep scores are
# aggregated back to a per-WORD keep/drop decision.


def _configure_model_with_vocab(monkeypatch, tmp_path, vocab_tokens, name="pruner.onnx"):
    model = tmp_path / name
    model.write_bytes(b"\x00fake-onnx\x00")
    (tmp_path / "pruner.vocab.txt").write_text("\n".join(vocab_tokens), encoding="utf-8")
    monkeypatch.setenv("BYTE_COMPRESSOR_PRUNER_PATH", str(model))
    local.reset_pruner_cache()
    return model


def test_session_builds_real_tokenizer_from_sibling_vocab(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "alpha", "beta", "gamma"]
    model = _configure_model_with_vocab(monkeypatch, tmp_path, vocab)
    _install_fake_ort(monkeypatch, mode="binary")
    sess = local._get_session(str(model))
    assert sess is not None and sess.tokenizer is not None  # real tokenizer loaded, not hash fallback
    assert sess.tokenizer.encode("alpha gamma") == [4, 6]   # real in-vocab ids


def test_prune_with_real_tokenizer_single_subword_words(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "alpha", "beta", "gamma"]
    _configure_model_with_vocab(monkeypatch, tmp_path, vocab)
    # Each word is one in-vocab subword; keep words 0 and 2 via the binary keep class.
    _install_fake_ort(monkeypatch, mode="binary", per_token_keep=[1.0, 0.0, 1.0])
    out = local.prune("alpha beta gamma", target_keep=0.7)
    assert out == "alpha gamma"


def test_prune_with_real_tokenizer_aggregates_multi_subword_word(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "run", "##ning", "slow"]
    _configure_model_with_vocab(monkeypatch, tmp_path, vocab)
    # "running" -> [run, ##ning] (both keep), "slow" -> [slow] (drop). The word "running" mean-keep
    # (1.0) beats "slow" (0.0), so the single survivor at keep=0.5 is "running".
    _install_fake_ort(monkeypatch, mode="binary", per_token_keep=[1.0, 1.0, 0.0])
    out = local.prune("running slow", target_keep=0.5)
    assert out == "running"
