"""byte_rag.embedder unit tests — graceful degradation + pure-Python cosine.

These run with NO model present and without onnxruntime: the embedder is an
optional local dense phase, so the contract under test is that it returns
None / False (never raises) when ``BYTE_RAG_EMBEDDER_PATH`` is unset or points
at nothing loadable, and that ``cosine`` is mathematically correct. We clear the
env var explicitly so an ambient setting on the dev box can't change the result.
"""

from __future__ import annotations

import math

import pytest
from byte_rag import embedder
from byte_rag.embedder import available, cosine, embed_texts


@pytest.fixture(autouse=True)
def _no_local_model(monkeypatch: pytest.MonkeyPatch) -> None:
    # Guarantee no model is configured regardless of the host environment, and drop
    # any session cached by an earlier configured run.
    monkeypatch.delenv("BYTE_RAG_EMBEDDER_PATH", raising=False)
    embedder.reset_embedder_cache()


# --- graceful degradation: no model present -------------------------------------


def test_embed_texts_returns_none_when_path_unset() -> None:
    assert embed_texts(["hello", "world"]) is None


def test_embed_texts_returns_none_with_model_ref_but_no_path() -> None:
    # Passing a logical model name must not conjure an embedder out of thin air.
    assert embed_texts(["hello"], model_ref="bge-small") is None


def test_embed_texts_empty_list_returns_none_when_unavailable() -> None:
    # No embedder configured ⇒ None even for empty input (caller falls back).
    assert embed_texts([]) is None


def test_available_is_false_when_path_unset() -> None:
    assert available() is False


def test_blank_path_is_treated_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BYTE_RAG_EMBEDDER_PATH", "   ")
    embedder.reset_embedder_cache()
    assert available() is False
    assert embed_texts(["x"]) is None


def test_nonexistent_model_path_degrades(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    # A configured-but-missing file must degrade to unavailable, never raise.
    missing = tmp_path / "no-such-model.onnx"
    monkeypatch.setenv("BYTE_RAG_EMBEDDER_PATH", str(missing))
    embedder.reset_embedder_cache()
    assert available() is False
    assert embed_texts(["a", "b"]) is None


def test_resolve_model_path_none_when_unset() -> None:
    assert embedder._resolve_model_path() is None


# --- cosine: pure-Python correctness ---------------------------------------------


def test_cosine_identical_vectors_is_one() -> None:
    v = [1.0, 2.0, 3.0]
    assert cosine(v, v) == pytest.approx(1.0)


def test_cosine_parallel_vectors_is_one() -> None:
    # Same direction, different magnitude ⇒ still 1.0.
    assert cosine([1.0, 0.0], [5.0, 0.0]) == pytest.approx(1.0)


def test_cosine_orthogonal_vectors_is_zero() -> None:
    assert cosine([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)


def test_cosine_opposite_vectors_is_minus_one() -> None:
    assert cosine([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(-1.0)


def test_cosine_empty_left_is_zero() -> None:
    assert cosine([], [1.0, 2.0]) == 0.0


def test_cosine_empty_right_is_zero() -> None:
    assert cosine([1.0, 2.0], []) == 0.0


def test_cosine_both_empty_is_zero() -> None:
    assert cosine([], []) == 0.0


def test_cosine_zero_norm_is_zero() -> None:
    assert cosine([0.0, 0.0, 0.0], [1.0, 2.0, 3.0]) == 0.0
    assert cosine([1.0, 2.0, 3.0], [0.0, 0.0, 0.0]) == 0.0


def test_cosine_length_mismatch_is_zero() -> None:
    assert cosine([1.0, 2.0, 3.0], [1.0, 2.0]) == 0.0


def test_cosine_is_symmetric() -> None:
    a = [0.2, -0.9, 0.4, 1.3]
    b = [1.1, 0.3, -0.7, 0.5]
    assert cosine(a, b) == pytest.approx(cosine(b, a))


def test_cosine_known_value() -> None:
    # angle between [1,1] and [1,0] is 45° ⇒ cos = 1/sqrt(2).
    assert cosine([1.0, 1.0], [1.0, 0.0]) == pytest.approx(1.0 / math.sqrt(2.0))


def test_cosine_in_unit_range() -> None:
    a = [3.0, 1.0, -2.0]
    b = [-1.0, 4.0, 0.5]
    val = cosine(a, b)
    assert -1.0 <= val <= 1.0


# --- pure helpers: deterministic, dependency-free --------------------------------


def test_tokenize_to_ids_is_fixed_length_and_nonnegative() -> None:
    ids = embedder._tokenize_to_ids("the quick brown fox")
    assert len(ids) == embedder._MAX_TOKENS
    assert all(isinstance(i, int) and i >= 0 for i in ids)


def test_tokenize_to_ids_empty_text_still_valid() -> None:
    ids = embedder._tokenize_to_ids("")
    assert len(ids) == embedder._MAX_TOKENS
    # Padded with the 0 pad id; the single real token is non-zero.
    assert ids[0] != 0


def test_tokenize_to_ids_is_deterministic() -> None:
    assert embedder._tokenize_to_ids("hello world") == embedder._tokenize_to_ids("hello world")


def test_model_key_prefers_explicit_ref() -> None:
    assert embedder._model_key("bge-small", "/some/path.onnx") == "bge-small"


def test_model_key_falls_back_to_path_hash() -> None:
    key_a = embedder._model_key("", "/models/a.onnx")
    key_b = embedder._model_key("", "/models/b.onnx")
    assert key_a.startswith("byte-rag-embedder:")
    assert key_a != key_b
    # Stable for the same path.
    assert key_a == embedder._model_key("", "/models/a.onnx")


# ---------------------------------------------------------------------------
# B13: the cache key is versioned by the on-disk file (size + mtime), so a
# same-path model swap can never serve the old model's vectors as cache hits.
# ---------------------------------------------------------------------------

def test_model_key_changes_when_same_path_file_is_swapped(tmp_path) -> None:
    target = tmp_path / "encoder.onnx"
    target.write_bytes(b"generation-one-weights")
    key_one = embedder._model_key("", str(target))
    assert key_one.startswith("byte-rag-embedder:")
    # Same file untouched -> stable key.
    assert embedder._model_key("", str(target)) == key_one
    # Swap a different file in at the SAME path (different size guarantees a new version stamp).
    target.write_bytes(b"generation-two-weights-with-a-longer-body")
    key_two = embedder._model_key("", str(target))
    assert key_two != key_one


def test_model_key_explicit_ref_is_versioned_for_real_files(tmp_path) -> None:
    # A pinned logical name still carries the file-version suffix, so the swap invalidates the
    # vectors recorded under that name too.
    target = tmp_path / "encoder.onnx"
    target.write_bytes(b"v1")
    key_one = embedder._model_key("pinned-name", str(target))
    assert key_one.startswith("pinned-name@")
    target.write_bytes(b"v2-different-size")
    key_two = embedder._model_key("pinned-name", str(target))
    assert key_two.startswith("pinned-name@")
    assert key_two != key_one
    # A path that cannot be stat'ed keeps the bare ref (degraded, matches the no-file shape).
    assert embedder._model_key("pinned-name", str(tmp_path / "missing.onnx")) == "pinned-name"
