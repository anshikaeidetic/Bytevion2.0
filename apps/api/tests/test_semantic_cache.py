"""Byte Semantic Cache engine unit tests.

Covers the module upgrades while pinning the never-worse contract:

* the real dense embedder is used when present, and the engine degrades **byte-
  identically** to the historical hashed-BOW path when it returns None / empty /
  raises;
* ``ByteVectorIndex`` ANN recall matches an exact scan on a seeded set, uses an
  exact scan for small buckets, and reverts a systematically-un-navigable bucket
  to exact scan (the recall self-check) — never undercutting exact correctness;
* the wall-clock TTL (``now`` / ``expires_at``) expires entries in step with the
  DB, with the monotonic relative TTL preserved as the no-args fallback;
* W-TinyLFU admission keeps a hot answer alive through a flood of one-shot prompts;
* the persist accessor surfaces the dense vector so the parent can rewarm a cold
  cache across restarts;
* the public function signatures stay back-compatible for ``byte_media_cache``.

The dense embedder is stubbed (no local model on the test box) by monkeypatching
``byte_rag.embedder.embed_texts``; the engine imports it lazily so the patch lands.
"""

from __future__ import annotations

import math
import random

import byte_semantic_cache.engine as engine
import pytest
from byte_rag import embedder as _embedder
from byte_semantic_cache.engine import (
    ByteVectorIndex,
    SemanticCacheHit,
    lookup_semantic_response,
    record_semantic_response,
    reset_semantic_cache,
)

_ORG = 4242


@pytest.fixture(autouse=True)
def _clean_cache() -> None:
    """Each test starts from an empty cache and the default bucket capacity."""
    reset_semantic_cache()
    original_cap = engine._MAX_ENTRIES_PER_BUCKET
    yield
    engine._MAX_ENTRIES_PER_BUCKET = original_cap
    reset_semantic_cache()


# ---------------------------------------------------------------------------
# Deterministic clustered dense-embedder stub
# ---------------------------------------------------------------------------

_DIM = 32


def _make_clustered_embedder(noise: float = 0.05):
    """A deterministic dense embedder: vectors cluster on the text's ``cluster|...``
    prefix, so a fresh ``clusterK|...`` query is nearest the stored ``clusterK`` items.
    Returns L2-normalized vectors, like the real encoder."""
    centers: dict[str, list[float]] = {}

    def fake_embed(texts: list[str], *, model_ref: str = "") -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            cluster = text.split("|", 1)[0]
            if cluster not in centers:
                rng = random.Random(f"center::{cluster}")
                centers[cluster] = [rng.gauss(0.0, 1.0) for _ in range(_DIM)]
            base = centers[cluster]
            jitter = random.Random(f"item::{text}")
            vec = [base[i] + jitter.gauss(0.0, noise) for i in range(_DIM)]
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out

    return fake_embed


# ---------------------------------------------------------------------------
# 1) Dense path used when embedder present; BOW fallback when None (byte-identical)
# ---------------------------------------------------------------------------


def test_embed_query_dense_when_embedder_present(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_embedder, "embed_texts", lambda texts, *, model_ref="": [[0.1, 0.2, 0.3, 0.4] for _ in texts])
    vec, norm, kind = engine._embed_query("how is a 401k taxed")
    assert kind == "dense"
    assert isinstance(vec, list)
    assert norm > 0.0


def test_embed_query_bow_when_embedder_none_is_byte_identical(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_embedder, "embed_texts", lambda texts, *, model_ref="": None)
    vec, norm, kind = engine._embed_query("how is a 401k taxed")
    legacy_vec, legacy_norm = engine._embed_bow("how is a 401k taxed")
    assert kind == "bow"
    # Byte-identical to the historical hashed bag-of-words embedding.
    assert vec == legacy_vec
    assert norm == legacy_norm


@pytest.mark.parametrize(
    "stub",
    [
        lambda texts, *, model_ref="": [[]],  # empty vector for the text
        lambda texts, *, model_ref="": [],  # empty result list
    ],
)
def test_embed_query_degrades_to_bow_on_empty(monkeypatch: pytest.MonkeyPatch, stub) -> None:
    monkeypatch.setattr(_embedder, "embed_texts", stub)
    _vec, _norm, kind = engine._embed_query("payload here please")
    assert kind == "bow"


def test_embed_query_degrades_to_bow_when_embedder_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(texts, *, model_ref=""):
        raise RuntimeError("inference exploded")

    monkeypatch.setattr(_embedder, "embed_texts", boom)
    _vec, _norm, kind = engine._embed_query("payload here please")
    assert kind == "bow"


def test_lookup_bow_fallback_matches_today(monkeypatch: pytest.MonkeyPatch) -> None:
    """With no dense embedder the full store/lookup behaves exactly as before:
    a near-duplicate prompt hits with a high BOW cosine."""
    monkeypatch.setattr(_embedder, "embed_texts", lambda texts, *, model_ref="": None)
    record_semantic_response(
        org_id=_ORG,
        alias="a1",
        prompt="how is a 401k taxed when you withdraw early",
        content="early withdrawal is taxed as income plus a penalty",
        prompt_tokens=10,
        completion_tokens=12,
    )
    hit = lookup_semantic_response(
        org_id=_ORG,
        alias="a1",
        prompt="how is a 401k taxed on an early withdrawal",
        threshold=0.6,
    )
    assert hit is not None
    assert hit.vector_kind == "bow"
    assert "penalty" in hit.content


def test_dense_and_bow_entries_never_cross_match(monkeypatch: pytest.MonkeyPatch) -> None:
    """A dense entry must never satisfy a BOW query (or vice versa): kind mismatch
    scores 0.0, so a model-less lookup can't be polluted by a stray dense entry."""
    # Store a dense entry.
    monkeypatch.setattr(_embedder, "embed_texts", lambda texts, *, model_ref="": [[1.0, 0.0, 0.0, 0.0] for _ in texts])
    record_semantic_response(org_id=_ORG, alias="mix", prompt="alpha beta gamma", content="DENSE", prompt_tokens=1, completion_tokens=1)
    # Now the embedder is gone -> the same query embeds as BOW and must miss the dense entry.
    monkeypatch.setattr(_embedder, "embed_texts", lambda texts, *, model_ref="": None)
    hit = lookup_semantic_response(org_id=_ORG, alias="mix", prompt="alpha beta gamma", threshold=0.5)
    assert hit is None


# ---------------------------------------------------------------------------
# 2) ByteVectorIndex — ANN recall vs exact, small-n exact fallback, recall self-check
# ---------------------------------------------------------------------------


def _seed_dense_bucket(monkeypatch: pytest.MonkeyPatch, *, alias: str, clusters: int, per_cluster: int) -> ByteVectorIndex:
    monkeypatch.setattr(_embedder, "embed_texts", _make_clustered_embedder())
    n = clusters * per_cluster
    for j in range(n):
        cluster = f"cluster{j % clusters}"
        record_semantic_response(
            org_id=_ORG,
            alias=alias,
            prompt=f"{cluster}|item{j}",
            content=f"answer-{j}",
            prompt_tokens=4,
            completion_tokens=4,
        )
    return engine._BUCKETS[engine._bucket_key(_ORG, alias)].index


def test_ann_recall_matches_exact_on_seeded_set(monkeypatch: pytest.MonkeyPatch) -> None:
    index = _seed_dense_bucket(monkeypatch, alias="ann", clusters=15, per_cluster=12)
    assert len(index) == 180
    # The graph is well-formed (not reverted to exact) on clusterable dense data.
    assert index.degraded is False

    # Raw ANN self-recall@1 is high (approximate, so not necessarily perfect at the
    # default beam) and rises to exact with a wider beam.
    def self_recall(ef: int) -> float:
        agree = 0
        stored = index.node_keys()
        for key in stored:
            entry = index.get(key)
            ann = index.search(entry.vector, entry.norm, entry.vector_kind, k=1, ef=ef)
            exact = index._exact_scan(entry.vector, entry.norm, entry.vector_kind, 1)
            if ann and exact and ann[0][0] == exact[0][0]:
                agree += 1
        return agree / len(stored)

    assert self_recall(engine._ANN_EF) >= 0.9
    assert self_recall(64) >= 0.99  # a wider beam recovers exact recall

    # Novel-query recall@1 against the exact top-1 (ANN is approximate but close).
    agree = total = 0
    for c in range(15):
        for r in range(5):
            qvec, qnorm, qkind = engine._embed_query(f"cluster{c}|novel{r}")
            ann = index.search(qvec, qnorm, qkind, k=1)
            exact = index._exact_scan(qvec, qnorm, qkind, 1)
            total += 1
            if ann and exact and ann[0][0] == exact[0][0]:
                agree += 1
    assert agree / total >= 0.8

    # With a wider beam the exact top-1 is in the ANN top-3 essentially always.
    in_top3 = total3 = 0
    for c in range(15):
        for r in range(5):
            qvec, qnorm, qkind = engine._embed_query(f"cluster{c}|probe{r}")
            ann3 = {k for k, _ in index.search(qvec, qnorm, qkind, k=3, ef=64)}
            exact1 = index._exact_scan(qvec, qnorm, qkind, 1)[0][0]
            total3 += 1
            if exact1 in ann3:
                in_top3 += 1
    assert in_top3 / total3 >= 0.95


def test_lookup_never_worse_than_exact_scan(monkeypatch: pytest.MonkeyPatch) -> None:
    """The lookup is provably never-worse than a linear scan: a confirming exact scan
    runs whenever ANN finds nothing above the floor, so an exact-duplicate prompt always
    hits at similarity ~1.0 even if greedy traversal didn't reach the node."""
    monkeypatch.setattr(_embedder, "embed_texts", _make_clustered_embedder())
    for j in range(180):
        cluster = f"cluster{j % 15}"
        record_semantic_response(org_id=_ORG, alias="nw", prompt=f"{cluster}|item{j}", content=f"a{j}", prompt_tokens=2, completion_tokens=2)
    for j in range(180):
        cluster = f"cluster{j % 15}"
        hit = lookup_semantic_response(org_id=_ORG, alias="nw", prompt=f"{cluster}|item{j}", threshold=0.99)
        assert hit is not None
        assert hit.similarity == pytest.approx(1.0, abs=1e-6)


def test_index_uses_exact_scan_for_small_buckets(monkeypatch: pytest.MonkeyPatch) -> None:
    # Below _ANN_MIN_NODES the graph isn't built; every search is an exact scan and
    # therefore exactly correct.
    index = _seed_dense_bucket(monkeypatch, alias="small", clusters=4, per_cluster=5)
    assert len(index) < engine._ANN_MIN_NODES
    assert not any(index._adj.values())  # no edges wired yet
    qvec, qnorm, qkind = engine._embed_query("cluster1|fresh")
    ann = index.search(qvec, qnorm, qkind, k=1)
    exact = index._exact_scan(qvec, qnorm, qkind, 1)
    assert ann == exact  # identical: search delegated to the exact scan


def test_index_search_equals_exact_when_degraded(monkeypatch: pytest.MonkeyPatch) -> None:
    index = _seed_dense_bucket(monkeypatch, alias="deg", clusters=10, per_cluster=6)
    # Force the never-worse fallback and confirm search == exact scan for every query.
    index._degraded = True
    for c in range(10):
        qvec, qnorm, qkind = engine._embed_query(f"cluster{c}|x")
        assert index.search(qvec, qnorm, qkind, k=1) == index._exact_scan(qvec, qnorm, qkind, 1)


def test_recall_self_check_degrades_on_sustained_failure() -> None:
    """The insert-time recall self-check reverts a bucket to exact scan when greedy
    recall fails *systematically* (over the sliding window), and tolerates an isolated
    miss. Driven directly through ``_record_probe`` so the trigger is deterministic."""
    idx = ByteVectorIndex()
    # One node so _greedy_search returns something; a truth list that greedy can't match.
    e0 = engine._CachedEntry(prompt="p", vector=[1.0, 0.0], norm=1.0, vector_kind="dense", content="c", prompt_tokens=1, completion_tokens=1, stored_at=0.0)
    idx._nodes["only"] = e0
    idx._adj["only"] = []
    probe = engine._CachedEntry(prompt="q", vector=[1.0, 0.0], norm=1.0, vector_kind="dense", content="c", prompt_tokens=1, completion_tokens=1, stored_at=0.0)

    # A single isolated failure must NOT degrade the bucket.
    idx._record_probe(probe, ["missing-key"])
    assert idx.degraded is False

    # A full window of failures (truth never reachable) crosses the rate -> degrade.
    for _ in range(engine._ANN_PROBE_WINDOW):
        idx._record_probe(probe, ["does-not-exist"])
    assert idx.degraded is True


def test_recall_self_check_tolerates_isolated_misses() -> None:
    """A window that is mostly successes (one failure) stays on the ANN path — the
    self-check only fires on a sustained failure rate, never one borderline insert."""
    idx = ByteVectorIndex()
    e0 = engine._CachedEntry(prompt="p", vector=[1.0, 0.0], norm=1.0, vector_kind="dense", content="c", prompt_tokens=1, completion_tokens=1, stored_at=0.0)
    idx._nodes["only"] = e0
    idx._adj["only"] = []
    probe = engine._CachedEntry(prompt="q", vector=[1.0, 0.0], norm=1.0, vector_kind="dense", content="c", prompt_tokens=1, completion_tokens=1, stored_at=0.0)
    # One failure then a window of successes (truth == the reachable node).
    idx._record_probe(probe, ["missing"])
    for _ in range(engine._ANN_PROBE_WINDOW):
        idx._record_probe(probe, ["only"])
    assert idx.degraded is False


def test_byte_vector_index_add_search_remove_roundtrip() -> None:
    """Direct ByteVectorIndex API: add a couple of entries, search returns the closer
    one, remove drops it."""
    idx = ByteVectorIndex()
    e1 = engine._CachedEntry(prompt="p1", vector=[1.0, 0.0], norm=1.0, vector_kind="dense", content="c1", prompt_tokens=1, completion_tokens=1, stored_at=0.0)
    e2 = engine._CachedEntry(prompt="p2", vector=[0.0, 1.0], norm=1.0, vector_kind="dense", content="c2", prompt_tokens=1, completion_tokens=1, stored_at=0.0)
    idx.add("k1", e1)
    idx.add("k2", e2)
    assert len(idx) == 2
    top = idx.search([0.9, 0.1], math.sqrt(0.82), "dense", k=1)
    assert top and top[0][0] == "k1"
    idx.remove("k1")
    assert idx.get("k1") is None
    assert len(idx) == 1


# ---------------------------------------------------------------------------
# 3) Wall-clock TTL
# ---------------------------------------------------------------------------


def test_wall_clock_ttl_expiry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_embedder, "embed_texts", lambda texts, *, model_ref="": None)
    prompt = "what is the capital of france please tell me"
    record_semantic_response(
        org_id=_ORG,
        alias="ttl",
        prompt=prompt,
        content="Paris",
        prompt_tokens=1,
        completion_tokens=1,
        now=1_000.0,
        expires_at=1_100.0,
    )
    # Before the wall-clock expiry: hit.
    assert lookup_semantic_response(org_id=_ORG, alias="ttl", prompt=prompt, threshold=0.9, now=1_050.0) is not None
    # At/after the wall-clock expiry: miss (and the entry is pruned).
    assert lookup_semantic_response(org_id=_ORG, alias="ttl", prompt=prompt, threshold=0.9, now=1_200.0) is None
    assert lookup_semantic_response(org_id=_ORG, alias="ttl", prompt=prompt, threshold=0.9, now=1_300.0) is None


def test_monotonic_ttl_fallback_when_no_time_passed(monkeypatch: pytest.MonkeyPatch) -> None:
    """With neither ``now`` nor ``expires_at`` the engine uses the relative monotonic
    TTL exactly as before — a just-written entry is still fresh."""
    monkeypatch.setattr(_embedder, "embed_texts", lambda texts, *, model_ref="": None)
    prompt = "explain how a hash map works in simple terms"
    record_semantic_response(org_id=_ORG, alias="mono", prompt=prompt, content="buckets and hashing", prompt_tokens=1, completion_tokens=1)
    assert lookup_semantic_response(org_id=_ORG, alias="mono", prompt=prompt, threshold=0.9) is not None
    # A tiny relative TTL expires it on the monotonic clock with no wall-clock args.
    assert lookup_semantic_response(org_id=_ORG, alias="mono", prompt=prompt, threshold=0.9, ttl_seconds=0.0) is None


def test_wall_clock_expiry_overrides_monotonic(monkeypatch: pytest.MonkeyPatch) -> None:
    """An entry carrying ``expires_at`` ignores the relative ttl_seconds and expires on
    the wall clock — the DB-coherent path."""
    monkeypatch.setattr(_embedder, "embed_texts", lambda texts, *, model_ref="": None)
    prompt = "describe the water cycle briefly for a student"
    record_semantic_response(org_id=_ORG, alias="wc", prompt=prompt, content="evaporation condensation", prompt_tokens=1, completion_tokens=1, now=500.0, expires_at=10_000.0)
    # ttl_seconds=0 would expire a monotonic entry, but expires_at is far in the future.
    assert lookup_semantic_response(org_id=_ORG, alias="wc", prompt=prompt, threshold=0.9, now=600.0, ttl_seconds=0.0) is not None


# ---------------------------------------------------------------------------
# 4) W-TinyLFU admission / eviction
# ---------------------------------------------------------------------------


def test_w_tinylfu_keeps_hot_entry_over_oneshot_flood(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_embedder, "embed_texts", lambda texts, *, model_ref="": None)
    engine._MAX_ENTRIES_PER_BUCKET = 10  # small cap so the flood forces eviction
    hot = "please summarize the quarterly revenue report for the board"
    record_semantic_response(org_id=_ORG, alias="lfu", prompt=hot, content="HOT_ANSWER", prompt_tokens=3, completion_tokens=3)
    # Make the hot prompt frequently requested.
    for _ in range(25):
        lookup_semantic_response(org_id=_ORG, alias="lfu", prompt=hot, threshold=0.99)
    # Flood the bucket with distinct one-shot prompts (each seen exactly once).
    for i in range(80):
        record_semantic_response(
            org_id=_ORG,
            alias="lfu",
            prompt=f"throwaway one shot query number {i} with filler words here",
            content=f"cold-{i}",
            prompt_tokens=2,
            completion_tokens=2,
        )
    bucket = engine._BUCKETS[engine._bucket_key(_ORG, "lfu")]
    assert len(bucket.index) <= engine._MAX_ENTRIES_PER_BUCKET
    hit = lookup_semantic_response(org_id=_ORG, alias="lfu", prompt=hot, threshold=0.95)
    assert hit is not None
    assert hit.content == "HOT_ANSWER"


def test_w_tinylfu_admits_when_capacity_available(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cold newcomer is always admitted while there's free capacity (admission only
    gates when the bucket is full)."""
    monkeypatch.setattr(_embedder, "embed_texts", lambda texts, *, model_ref="": None)
    record_semantic_response(org_id=_ORG, alias="cap", prompt="first unique prompt about apples", content="A", prompt_tokens=1, completion_tokens=1)
    record_semantic_response(org_id=_ORG, alias="cap", prompt="second unique prompt about oranges", content="B", prompt_tokens=1, completion_tokens=1)
    bucket = engine._BUCKETS[engine._bucket_key(_ORG, "cap")]
    assert len(bucket.index) == 2


def test_count_min_sketch_estimates_and_ages() -> None:
    cms = engine._CountMinSketch()
    for _ in range(5):
        cms.add("hot-key")
    cms.add("cold-key")
    assert cms.estimate("hot-key") >= cms.estimate("cold-key")
    assert cms.estimate("hot-key") >= 5
    # Aging halves the counters so popularity reflects *recent* traffic.
    cms._age()
    assert cms.estimate("hot-key") <= 3


# ---------------------------------------------------------------------------
# 5) Persist-friendly vector accessor (cross-restart rewarm)
# ---------------------------------------------------------------------------


def test_hit_surfaces_dense_vector_for_persistence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_embedder, "embed_texts", lambda texts, *, model_ref="": [[0.6, 0.8] for _ in texts])
    record_semantic_response(org_id=_ORG, alias="persist", prompt="vectorize me please", content="ans", prompt_tokens=1, completion_tokens=1)
    hit = lookup_semantic_response(org_id=_ORG, alias="persist", prompt="vectorize me please", threshold=0.5)
    assert hit is not None
    assert hit.vector_kind == "dense"
    assert hit.vector == [0.6, 0.8]  # the matched entry's dense vector, ready to store


def test_bow_hit_has_no_persistable_vector(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_embedder, "embed_texts", lambda texts, *, model_ref="": None)
    record_semantic_response(org_id=_ORG, alias="persist_bow", prompt="no dense vector here at all", content="ans", prompt_tokens=1, completion_tokens=1)
    hit = lookup_semantic_response(org_id=_ORG, alias="persist_bow", prompt="no dense vector here at all", threshold=0.5)
    assert hit is not None
    assert hit.vector_kind == "bow"
    assert hit.vector is None  # sparse BOW maps aren't persisted


def test_record_with_supplied_vector_is_stored_dense(monkeypatch: pytest.MonkeyPatch) -> None:
    """The parent can hand the engine a precomputed dense vector (e.g. one it already
    embedded for the DB rerank); it's stored verbatim and drives a dense hit without
    the engine calling the embedder at all."""
    calls = {"n": 0}

    def counting_embed(texts, *, model_ref=""):
        calls["n"] += 1
        return None

    monkeypatch.setattr(_embedder, "embed_texts", counting_embed)
    record_semantic_response(
        org_id=_ORG,
        alias="given",
        prompt="prompt with a supplied vector",
        content="ans",
        prompt_tokens=1,
        completion_tokens=1,
        vector=[0.0, 1.0, 0.0],
    )
    # The write used the supplied vector, so the embedder was NOT consulted on store.
    assert calls["n"] == 0
    bucket = engine._BUCKETS[engine._bucket_key(_ORG, "given")]
    entry = next(iter(bucket.index._nodes.values()))
    assert entry.vector_kind == "dense"
    assert entry.vector_for_persist() == [0.0, 1.0, 0.0]


# ---------------------------------------------------------------------------
# 6) Back-compatibility — byte_media_cache call shapes still work
# ---------------------------------------------------------------------------


def test_back_compat_legacy_signatures(monkeypatch: pytest.MonkeyPatch) -> None:
    """The exact keyword calls byte_media_cache makes (no new params) still work.

    The media writer now supplies a positive completion estimate (its stored payload IS the
    answer); the engine refuses zero-completion entries as unservable non-answers (D5)."""
    monkeypatch.setattr(_embedder, "embed_texts", lambda texts, *, model_ref="": None)
    qhash = "a" * 64
    record_semantic_response(org_id=_ORG, alias="fp::abc", prompt=qhash, content='{"answer":"x"}', prompt_tokens=0, completion_tokens=4)
    hit = lookup_semantic_response(org_id=_ORG, alias="fp::abc", prompt=qhash, threshold=0.99)
    assert isinstance(hit, SemanticCacheHit)
    assert hit.content == '{"answer":"x"}'
    # as_dict still emits the historical keys (plus the additive vector_kind).
    d = hit.as_dict()
    for key in ("content", "similarity", "prompt_tokens", "completion_tokens", "matched_prompt_preview"):
        assert key in d


def test_record_refuses_zero_completion_entries(monkeypatch: pytest.MonkeyPatch) -> None:
    """D5 write guard: an entry with zero completion tokens is a primer / non-answer (the old
    off-peak warmer pre-recorded the PREFIX TEXT itself this way) and must never enter the
    answer cache. The old engine stored it, so a semantically-similar later request could be
    served prompt text as a billed response."""
    monkeypatch.setattr(_embedder, "embed_texts", lambda texts, *, model_ref="": None)
    record_semantic_response(
        org_id=_ORG, alias="zc", prompt="stable system prefix text for warmup",
        content="stable system prefix text for warmup", prompt_tokens=9, completion_tokens=0,
    )
    assert engine._bucket_key(_ORG, "zc") not in engine._BUCKETS
    assert lookup_semantic_response(org_id=_ORG, alias="zc", prompt="stable system prefix text for warmup", threshold=0.5) is None


def test_lookup_refuses_zero_completion_entries(monkeypatch: pytest.MonkeyPatch) -> None:
    """D5 read guard (backstop for entries written by older processes): even when a
    zero-completion entry sits in the bucket, the lookup reports a miss instead of serving the
    non-answer. The entry is injected through the index directly because the write guard now
    refuses it at the front door."""
    import time as _time

    monkeypatch.setattr(_embedder, "embed_texts", lambda texts, *, model_ref="": None)
    prompt = "how is the deployment pipeline rolled back safely"
    vec, norm = engine._embed_bow(prompt)
    stale = engine._CachedEntry(
        prompt=prompt,
        vector=vec,
        norm=norm,
        vector_kind="bow",
        content=prompt,  # prompt == content: the poisoned shape
        prompt_tokens=9,
        completion_tokens=0,
        stored_at=_time.monotonic(),
        expires_at=None,
    )
    with engine._LOCK:
        bucket = engine._BUCKETS.setdefault(engine._bucket_key(_ORG, "zl"), engine._Bucket())
        key = engine._entry_key(prompt)
        bucket.index.add(key, stale)
        bucket.recency[key] = None
    assert lookup_semantic_response(org_id=_ORG, alias="zl", prompt=prompt, threshold=0.5) is None
    # The guard leaves the entry untouched (no serve counted on a refused entry).
    assert int(stale.hits) == 0


def test_hit_carries_per_entry_serve_counter(monkeypatch: pytest.MonkeyPatch) -> None:
    """D3: every served hit carries the entry's cumulative serve count (1 on the first serve, 2 on
    the second, ...). The in-memory lane used to carry NO counter, so the savings ledger re-booked
    the FULL avoided cost on every repeat of a hot entry; the counter lets it amortize the credit
    to the first serve only."""
    monkeypatch.setattr(_embedder, "embed_texts", lambda texts, *, model_ref="": None)
    record_semantic_response(
        org_id=_ORG,
        alias="d3",
        prompt="how is a 401k taxed when you withdraw early",
        content="early withdrawal is taxed as income plus a penalty",
        prompt_tokens=10,
        completion_tokens=12,
    )
    first = lookup_semantic_response(org_id=_ORG, alias="d3", prompt="how is a 401k taxed on an early withdrawal", threshold=0.6)
    second = lookup_semantic_response(org_id=_ORG, alias="d3", prompt="how is a 401k taxed on an early withdrawal", threshold=0.6)
    assert first is not None and second is not None
    assert first.hits == 1
    assert second.hits == 2
    # The counter is additive surface area: as_dict exposes it next to the historical keys.
    assert first.as_dict()["hits"] == 1


def test_record_ignores_empty_prompt_or_content(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_embedder, "embed_texts", lambda texts, *, model_ref="": None)
    record_semantic_response(org_id=_ORG, alias="e", prompt="   ", content="x", prompt_tokens=0, completion_tokens=0)
    record_semantic_response(org_id=_ORG, alias="e", prompt="valid", content="   ", prompt_tokens=0, completion_tokens=0)
    assert engine._bucket_key(_ORG, "e") not in engine._BUCKETS


def test_reset_clears_all_buckets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_embedder, "embed_texts", lambda texts, *, model_ref="": None)
    record_semantic_response(org_id=_ORG, alias="r", prompt="something to store here", content="y", prompt_tokens=1, completion_tokens=1)
    assert engine._BUCKETS
    reset_semantic_cache()
    assert not engine._BUCKETS


# ---------------------------------------------------------------------------
# Global bucket map: bounded multi-tenant growth (LRU bucket eviction)
# ---------------------------------------------------------------------------


def test_global_bucket_map_capped_with_lru_eviction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_embedder, "embed_texts", lambda texts, *, model_ref="": None)
    monkeypatch.setattr(engine, "_MAX_BUCKETS", 4)
    for org in range(1, 6):  # 5 distinct (org, alias) buckets against a cap of 4
        record_semantic_response(
            org_id=org, alias="cap", prompt=f"prompt about topic {org}",
            content="answer body", prompt_tokens=8, completion_tokens=8,
        )
    assert len(engine._BUCKETS) == 4
    assert engine._bucket_key(1, "cap") not in engine._BUCKETS, "LRU bucket evicted whole"
    # A lookup refreshes bucket recency, so the next overflow evicts the true LRU.
    assert lookup_semantic_response(org_id=2, alias="cap", prompt="prompt about topic 2") is not None
    record_semantic_response(
        org_id=6, alias="cap", prompt="prompt about topic 6",
        content="answer body", prompt_tokens=8, completion_tokens=8,
    )
    assert len(engine._BUCKETS) == 4
    assert engine._bucket_key(2, "cap") in engine._BUCKETS
    assert engine._bucket_key(3, "cap") not in engine._BUCKETS
