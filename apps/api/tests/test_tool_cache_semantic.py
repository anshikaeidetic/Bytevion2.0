"""Unit tests for the SEMANTIC layer of the Byte Tool Result Cache.

These cover the four pure, importable helpers the parent calls on an exact MISS to
let a paraphrased-but-equivalent arg set on a read-only tool reuse a cached result:

  * ``embed_tool_args``     -- embed the canonical-args string; None on a model-less box
  * ``tool_args_cosine``    -- cosine in [0, 1]; 0.0 on mismatch/empty
  * ``rank_tool_candidates`` -- top-k by cosine, descending, pure
  * ``semantic_tool_reuse``  -- the never-worse decision (read-only + calibrator gate)

NEVER-WORSE is asserted exhaustively: an unavailable embedder, a non-read-only tool,
empty candidates, a similarity the calibrator rejects, and a missing/throwing
calibrator all return None, so the semantic layer never changes the exact-match path.
The cold-start calibrator boundary is shown to reproduce the incumbent exact-threshold
behavior. The embedder is monkeypatched so every test runs on a box with no ONNX model.
"""

from __future__ import annotations

import math

import byte_tool_cache.engine as engine
import pytest
from byte_answer_change.calibration import ReuseCalibrator, cold_start_calibrator
from byte_tool_cache.engine import (
    canonical_args,
    embed_tool_args,
    rank_tool_candidates,
    semantic_tool_reuse,
    tool_args_cosine,
)

# --- test doubles -------------------------------------------------------------------


class _FakeCalibrator:
    """A calibrator with a hard, known boundary so reuse decisions are deterministic.

    ``should_reuse`` returns True iff ``similarity >= boundary`` (and a smaller ``delta``
    raises the boundary, mirroring the real calibrator's precision-first behavior). It
    records the kwargs it was called with so tests can assert ``explore=0.0`` is passed.
    """

    def __init__(self, boundary: float = 0.9) -> None:
        self.boundary = boundary
        self.calls: list[dict] = []

    def should_reuse(self, similarity: float, *, delta: float, explore: float | None = None) -> bool:
        self.calls.append({"similarity": similarity, "delta": delta, "explore": explore})
        # Tighter (smaller) delta -> a higher effective boundary, like the real curve.
        effective = self.boundary + (0.05 - float(delta))
        return float(similarity) >= effective


class _BoomCalibrator:
    """A calibrator whose ``should_reuse`` always raises -- the layer must swallow it."""

    def should_reuse(self, *_a, **_k) -> bool:
        raise RuntimeError("calibrator backend down")


def _fake_embed(monkeypatch, table):
    """Monkeypatch ``byte_rag.embedder`` so a model-less box returns deterministic vectors.

    ``table`` maps a canonical string -> the vector ``embed_texts`` should return for it
    (wrapped as ``[vector]``); an unknown string returns an empty slot ``[[]]`` (what the
    real embedder does for an empty input), and a missing model is simulated by passing
    ``table=None`` (``embed_texts`` returns ``None``).
    """
    import byte_rag.embedder as _embedder

    def fake_embed_texts(texts, *, model_ref=""):
        if table is None:
            return None
        out = []
        for t in texts:
            out.append(list(table.get(t, [])))
        return out

    monkeypatch.setattr(_embedder, "embed_texts", fake_embed_texts)


# --- embed_tool_args ----------------------------------------------------------------


def test_embed_tool_args_none_when_embedder_unavailable(monkeypatch) -> None:
    # No model -> embed_texts returns None -> embed_tool_args returns None (exact-only).
    _fake_embed(monkeypatch, None)
    assert embed_tool_args(canonical_args({"q": "hello"})) is None


def test_embed_tool_args_returns_vector_when_available(monkeypatch) -> None:
    canon = canonical_args({"q": "hello"})
    _fake_embed(monkeypatch, {canon: [0.1, 0.2, 0.3]})
    vec = embed_tool_args(canon)
    assert vec == [0.1, 0.2, 0.3]
    assert all(isinstance(v, float) for v in vec)


def test_embed_tool_args_empty_canonical_is_none(monkeypatch) -> None:
    # A blank/empty canonical never seeds an embedding (guards before touching the model).
    _fake_embed(monkeypatch, {"": [0.1, 0.2]})
    assert embed_tool_args("") is None
    assert embed_tool_args("   ") is None


def test_embed_tool_args_empty_vector_slot_is_none(monkeypatch) -> None:
    # The embedder returns an empty slot for an out-of-table string -> treated as None.
    _fake_embed(monkeypatch, {"other": [0.1]})
    assert embed_tool_args(canonical_args({"q": "x"})) is None


def test_embed_tool_args_empty_list_result_is_none(monkeypatch) -> None:
    # embed_texts returning [] (available embedder, nothing to do) -> None, not a crash.
    import byte_rag.embedder as _embedder

    monkeypatch.setattr(_embedder, "embed_texts", lambda _t, **_k: [])
    assert embed_tool_args(canonical_args({"q": "x"})) is None


def test_embed_tool_args_never_raises_on_embedder_exception(monkeypatch) -> None:
    import byte_rag.embedder as _embedder

    def boom(_t, **_k):
        raise RuntimeError("inference exploded")

    monkeypatch.setattr(_embedder, "embed_texts", boom)
    # Guarded import path swallows the failure and degrades to exact-only.
    assert embed_tool_args(canonical_args({"q": "x"})) is None


def test_embed_tool_args_non_string_is_none() -> None:
    # Defensive: a non-string argument is rejected before any import.
    assert embed_tool_args(None) is None  # type: ignore[arg-type]
    assert embed_tool_args(123) is None  # type: ignore[arg-type]


# --- tool_args_cosine ---------------------------------------------------------------


def test_cosine_identical_is_one() -> None:
    assert tool_args_cosine([1.0, 0.0, 0.0], [1.0, 0.0, 0.0]) == pytest.approx(1.0)


def test_cosine_orthogonal_is_zero() -> None:
    assert tool_args_cosine([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)


def test_cosine_known_value() -> None:
    # 45 degrees -> cos = 1/sqrt(2).
    assert tool_args_cosine([1.0, 0.0], [1.0, 1.0]) == pytest.approx(1.0 / math.sqrt(2.0))


def test_cosine_negative_floored_to_zero() -> None:
    # Opposing vectors give -1; the [0,1] contract floors that at 0.0.
    assert tool_args_cosine([1.0, 0.0], [-1.0, 0.0]) == 0.0


def test_cosine_length_mismatch_is_zero() -> None:
    assert tool_args_cosine([1.0, 0.0, 0.0], [1.0, 0.0]) == 0.0


def test_cosine_empty_is_zero() -> None:
    assert tool_args_cosine([], [1.0]) == 0.0
    assert tool_args_cosine([1.0], []) == 0.0
    assert tool_args_cosine([], []) == 0.0


def test_cosine_zero_norm_is_zero() -> None:
    assert tool_args_cosine([0.0, 0.0], [1.0, 1.0]) == 0.0


def test_cosine_in_unit_interval() -> None:
    # A grab-bag of vectors: the result is always within [0, 1].
    for a, b in (([3.0, 4.0], [4.0, 3.0]), ([1.0, 2.0, 3.0], [3.0, 2.0, 1.0]), ([0.5, 0.5], [0.5, 0.4])):
        s = tool_args_cosine(a, b)
        assert 0.0 <= s <= 1.0


def test_cosine_symmetric() -> None:
    a, b = [0.2, 0.9, 0.1], [0.7, 0.1, 0.2]
    assert tool_args_cosine(a, b) == pytest.approx(tool_args_cosine(b, a))


def test_cosine_falls_back_when_embedder_import_blocked(monkeypatch) -> None:
    # Even if byte_rag.embedder.cosine is unavailable, the local computation is used.
    import byte_rag.embedder as _embedder

    def boom_cosine(_a, _b):
        raise RuntimeError("no embedder")

    monkeypatch.setattr(_embedder, "cosine", boom_cosine)
    assert tool_args_cosine([1.0, 0.0, 0.0], [1.0, 0.0, 0.0]) == pytest.approx(1.0)
    assert tool_args_cosine([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)


# --- rank_tool_candidates -----------------------------------------------------------


def test_rank_orders_by_cosine_descending() -> None:
    q = [1.0, 0.0]
    candidates = [
        ("orthogonal", [0.0, 1.0]),
        ("identical", [1.0, 0.0]),
        ("diagonal", [1.0, 1.0]),
    ]
    ranked = rank_tool_candidates(q, candidates)
    keys = [k for k, _ in ranked]
    assert keys == ["identical", "diagonal", "orthogonal"]
    # Scores are non-increasing.
    sims = [s for _, s in ranked]
    assert sims == sorted(sims, reverse=True)


def test_rank_respects_k() -> None:
    q = [1.0, 0.0]
    candidates = [(f"c{i}", [1.0, float(i) / 10.0]) for i in range(10)]
    ranked = rank_tool_candidates(q, candidates, k=3)
    assert len(ranked) == 3


def test_rank_empty_query_returns_empty() -> None:
    assert rank_tool_candidates(None, [("a", [1.0])]) == []
    assert rank_tool_candidates([], [("a", [1.0])]) == []


def test_rank_empty_candidates_returns_empty() -> None:
    assert rank_tool_candidates([1.0, 0.0], []) == []


def test_rank_non_positive_k_returns_empty() -> None:
    assert rank_tool_candidates([1.0, 0.0], [("a", [1.0, 0.0])], k=0) == []
    assert rank_tool_candidates([1.0, 0.0], [("a", [1.0, 0.0])], k=-1) == []


def test_rank_is_stable_on_ties() -> None:
    # Equal similarity -> input order preserved (deterministic).
    q = [1.0, 0.0]
    candidates = [("first", [1.0, 0.0]), ("second", [2.0, 0.0]), ("third", [3.0, 0.0])]
    ranked = rank_tool_candidates(q, candidates)
    # All three are colinear with q -> cosine 1.0 each; order must match input.
    assert [k for k, _ in ranked] == ["first", "second", "third"]
    assert all(s == pytest.approx(1.0) for _, s in ranked)


def test_rank_opaque_key_is_passed_through_untouched() -> None:
    # The key can be any object (row id, tuple, dict); it's returned verbatim.
    key_obj = {"row": 7, "tool": "read_file"}
    ranked = rank_tool_candidates([1.0, 0.0], [(key_obj, [1.0, 0.0])])
    assert ranked[0][0] is key_obj


# --- semantic_tool_reuse: the never-worse decision ----------------------------------


def test_reuse_hit_when_readonly_and_above_boundary() -> None:
    cal = _FakeCalibrator(boundary=0.9)
    candidates = [("low", [1.0, 1.0]), ("high", [1.0, 0.0])]  # "high" == query direction
    out = semantic_tool_reuse([1.0, 0.0], candidates, cal, delta=0.05, read_only=True)
    assert out is not None
    key, sim = out
    assert key == "high"
    assert sim == pytest.approx(1.0)
    # The decision was deterministic: explore=0.0 was forwarded to the calibrator.
    assert cal.calls[-1]["explore"] == 0.0
    assert cal.calls[-1]["delta"] == 0.05


def test_reuse_none_when_not_read_only() -> None:
    # NEVER-WORSE: a side-effecting tool can never get a semantic hit, even on a 1.0 match.
    cal = _FakeCalibrator(boundary=0.0)  # would accept anything
    out = semantic_tool_reuse([1.0, 0.0], [("k", [1.0, 0.0])], cal, delta=0.05, read_only=False)
    assert out is None
    # The calibrator is not even consulted on a non-read-only tool.
    assert cal.calls == []


def test_reuse_none_when_query_vec_missing() -> None:
    # NEVER-WORSE: no embedding (model-less box) -> exact-only path, no semantic hit.
    cal = _FakeCalibrator(boundary=0.0)
    assert semantic_tool_reuse(None, [("k", [1.0, 0.0])], cal, delta=0.05, read_only=True) is None
    assert semantic_tool_reuse([], [("k", [1.0, 0.0])], cal, delta=0.05, read_only=True) is None
    assert cal.calls == []


def test_reuse_none_when_no_candidates() -> None:
    # NEVER-WORSE: nothing cached for this (org, tool) yet -> miss.
    cal = _FakeCalibrator(boundary=0.0)
    assert semantic_tool_reuse([1.0, 0.0], [], cal, delta=0.05, read_only=True) is None
    assert cal.calls == []


def test_reuse_none_when_similarity_below_boundary() -> None:
    # NEVER-WORSE: best candidate is below the calibrated bound -> decline, fall back.
    cal = _FakeCalibrator(boundary=0.99)
    # Best similarity here is ~0.707 (45 deg), under 0.99.
    out = semantic_tool_reuse([1.0, 0.0], [("k", [1.0, 1.0])], cal, delta=0.05, read_only=True)
    assert out is None
    # It WAS consulted (a candidate existed) but rejected the similarity.
    assert len(cal.calls) == 1


def test_reuse_none_when_calibrator_missing() -> None:
    # A missing calibrator must never manufacture a hit.
    assert semantic_tool_reuse([1.0, 0.0], [("k", [1.0, 0.0])], None, delta=0.05, read_only=True) is None


def test_reuse_none_when_calibrator_raises() -> None:
    # A throwing calibrator degrades to exact/miss rather than breaking the call.
    out = semantic_tool_reuse([1.0, 0.0], [("k", [1.0, 0.0])], _BoomCalibrator(), delta=0.05, read_only=True)
    assert out is None


def test_reuse_picks_best_candidate_not_just_any() -> None:
    # Among several read-only candidates the single best (highest cosine) is returned.
    cal = _FakeCalibrator(boundary=0.5)
    candidates = [
        ("far", [0.0, 1.0]),       # cosine 0 with [1,0]
        ("mid", [1.0, 1.0]),       # cosine ~0.707
        ("near", [10.0, 1.0]),     # cosine ~0.995
    ]
    out = semantic_tool_reuse([1.0, 0.0], candidates, cal, delta=0.05, read_only=True)
    assert out is not None and out[0] == "near"


def test_reuse_tighter_delta_can_decline_what_looser_accepts() -> None:
    # The delta is forwarded so a tighter false-reuse budget raises the bound (precision).
    cal = _FakeCalibrator(boundary=0.7)
    q = [1.0, 0.0]
    candidates = [("mid", [1.0, 1.0])]  # cosine ~0.707
    # Loose delta (0.05): effective boundary == 0.7 -> 0.707 >= 0.7 -> accept.
    assert semantic_tool_reuse(q, candidates, cal, delta=0.05, read_only=True) is not None
    # Tighter delta (0.01): effective boundary 0.7 + 0.04 = 0.74 -> 0.707 < 0.74 -> decline.
    assert semantic_tool_reuse(q, candidates, cal, delta=0.01, read_only=True) is None


# --- cold-start calibrator reproduces the incumbent exact threshold -----------------


def test_cold_start_boundary_reproduces_incumbent_threshold() -> None:
    """At zero samples and the default delta, the calibrated reuse boundary lands on the
    incumbent constant 0.88, so ``should_reuse`` flips there -- byte-for-byte today's
    "reuse iff similarity clears the threshold" behavior, expressed in calibrated form.
    """
    cal = cold_start_calibrator(cold_threshold=0.88)
    assert cal.calibrated_threshold(delta=0.05) == pytest.approx(0.88, abs=1e-6)
    # Just below the incumbent threshold -> declined; just above -> reused.
    assert cal.should_reuse(0.879, delta=0.05, explore=0.0) is False
    assert cal.should_reuse(0.881, delta=0.05, explore=0.0) is True


def test_cold_start_semantic_reuse_flips_at_incumbent_threshold() -> None:
    """Drive ``semantic_tool_reuse`` with the REAL cold-start calibrator and a query whose
    best candidate cosine straddles 0.88: a candidate above 0.88 is reused, one below is
    declined. This is the never-worse floor -- the semantic layer adds hits exactly where
    the incumbent fixed threshold would have, only now on read-only tools by paraphrase.
    """
    cal = cold_start_calibrator(cold_threshold=0.88)
    q = [1.0, 0.0]

    # Construct a candidate vector with cosine ~0.90 (above 0.88) to the query.
    # cos = x / sqrt(x^2 + y^2); pick x=2, y chosen so cos ~= 0.90.
    above = [2.0, 0.9686]   # cosine ~= 0.9001
    below = [2.0, 1.5]      # cosine ~= 0.8
    assert tool_args_cosine(q, above) == pytest.approx(0.90, abs=0.01)
    assert tool_args_cosine(q, below) < 0.88

    hit = semantic_tool_reuse(q, [("above", above)], cal, delta=0.05, read_only=True)
    assert hit is not None and hit[0] == "above"

    miss = semantic_tool_reuse(q, [("below", below)], cal, delta=0.05, read_only=True)
    assert miss is None


def test_cold_start_tighter_delta_raises_boundary_above_incumbent() -> None:
    # A tighter delta makes the same cold calibrator stricter than the incumbent 0.88.
    cal = cold_start_calibrator(cold_threshold=0.88)
    # 0.90 cleared the default-delta boundary but not the much higher 0.01 boundary.
    assert cal.should_reuse(0.90, delta=0.05, explore=0.0) is True
    assert cal.should_reuse(0.90, delta=0.01, explore=0.0) is False


# --- end-to-end on a model-less box: embed -> rank -> reuse -------------------------


def test_model_less_box_degrades_to_exact_only(monkeypatch) -> None:
    """The headline never-worse property: with no embedder, embed_tool_args is None and
    semantic_tool_reuse therefore returns None, so the parent stays on the exact path."""
    _fake_embed(monkeypatch, None)  # no model
    canon = canonical_args({"path": "/etc/hosts"})
    qvec = embed_tool_args(canon)
    assert qvec is None
    cal = cold_start_calibrator(cold_threshold=0.88)
    # Even with candidates present, a None query vector yields no semantic hit.
    candidates = [("cached", [1.0, 0.0, 0.0])]
    assert semantic_tool_reuse(qvec, candidates, cal, delta=0.05, read_only=True) is None


def test_model_equipped_box_full_pipeline(monkeypatch) -> None:
    """With a (faked) embedder, a paraphrased read-only call embeds, ranks against the
    stored candidate vectors, and reuses the calibrator-approved best match."""
    stored_canon = canonical_args({"query": "how is a 401k taxed"})
    paraphrase_canon = canonical_args({"query": "401k tax rules"})
    # The fake encoder maps the two paraphrases to near-parallel vectors.
    _fake_embed(monkeypatch, {
        stored_canon: [0.9, 0.1, 0.0],
        paraphrase_canon: [0.92, 0.08, 0.0],
        canonical_args({"query": "unrelated weather today"}): [0.0, 0.0, 1.0],
    })

    stored_vec = embed_tool_args(stored_canon)
    query_vec = embed_tool_args(paraphrase_canon)
    unrelated_vec = embed_tool_args(canonical_args({"query": "unrelated weather today"}))
    assert stored_vec is not None and query_vec is not None

    candidates = [("unrelated_result", unrelated_vec), ("stored_result", stored_vec)]
    ranked = rank_tool_candidates(query_vec, candidates)
    assert ranked[0][0] == "stored_result"  # the paraphrase ranks the right cache row first

    cal = cold_start_calibrator(cold_threshold=0.88)
    hit = semantic_tool_reuse(query_vec, candidates, cal, delta=0.05, read_only=True)
    assert hit is not None and hit[0] == "stored_result"

    # And the same pipeline on a non-read-only tool yields nothing (never-worse).
    assert semantic_tool_reuse(query_vec, candidates, cal, delta=0.05, read_only=False) is None


# --- public surface -----------------------------------------------------------------


def test_public_helpers_are_exported() -> None:
    for name in ("embed_tool_args", "tool_args_cosine", "rank_tool_candidates", "semantic_tool_reuse"):
        assert name in engine.__all__
        assert hasattr(engine, name)


def test_real_reuse_calibrator_should_reuse_is_callable() -> None:
    # Sanity: the real ReuseCalibrator exposes the should_reuse(sim, delta=, explore=) shape
    # the layer relies on, so a wiring change in calibration.py would trip this test.
    cal = ReuseCalibrator(t=0.5, gamma=30.0)
    assert isinstance(cal.should_reuse(0.99, delta=0.05, explore=0.0), bool)
