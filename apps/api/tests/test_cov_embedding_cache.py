from __future__ import annotations

import byte_embedding_cache.engine as engine
from byte_embedding_cache.engine import (
    cache_stats,
    cached_embedding,
    record_embedding,
    reset_embedding_cache,
)


def _fresh() -> None:
    reset_embedding_cache()


def test_bucket_key_format() -> None:
    assert engine._bucket_key("local", "bge-small") == "local:bge-small"


def test_text_key_deterministic_and_distinct() -> None:
    assert engine._text_key("hello") == engine._text_key("hello")
    assert engine._text_key("hello") != engine._text_key("world")
    # sha1 hexdigest is 40 chars
    assert len(engine._text_key("hello")) == 40


def test_cached_embedding_empty_text_returns_none() -> None:
    _fresh()
    assert cached_embedding("", model="m", provider="p") is None


def test_cached_embedding_missing_bucket_returns_none() -> None:
    _fresh()
    assert cached_embedding("never-stored", model="m", provider="p") is None


def test_cached_embedding_missing_text_in_existing_bucket() -> None:
    _fresh()
    record_embedding("stored", [1.0, 2.0], model="m", provider="p")
    # Same bucket exists, but this text was never recorded -> miss.
    assert cached_embedding("other", model="m", provider="p") is None


def test_record_then_cached_roundtrip_returns_copy() -> None:
    _fresh()
    record_embedding("text-a", [0.5, 0.25, 0.125], model="m", provider="p")
    got = cached_embedding("text-a", model="m", provider="p")
    assert got == [0.5, 0.25, 0.125]
    # Returned list is a copy, not the internal storage.
    got.append(99.0)
    again = cached_embedding("text-a", model="m", provider="p")
    assert again == [0.5, 0.25, 0.125]


def test_record_embedding_casts_tuple_to_float_list() -> None:
    _fresh()
    record_embedding("ints", (1, 2, 3), model="m", provider="p")
    got = cached_embedding("ints", model="m", provider="p")
    assert got == [1.0, 2.0, 3.0]
    assert all(isinstance(v, float) for v in got)


def test_record_embedding_empty_text_is_noop() -> None:
    _fresh()
    record_embedding("", [1.0], model="m", provider="p")
    assert cache_stats()["entries"] == 0


def test_record_embedding_empty_vector_is_noop() -> None:
    _fresh()
    record_embedding("has-text", [], model="m", provider="p")
    assert cache_stats()["entries"] == 0


def test_cached_embedding_move_to_end_on_hit() -> None:
    _fresh()
    record_embedding("first", [1.0], model="m", provider="p")
    record_embedding("second", [2.0], model="m", provider="p")
    # Access "first" so it becomes most-recently-used.
    assert cached_embedding("first", model="m", provider="p") == [1.0]
    bucket = engine._BUCKETS[engine._bucket_key("p", "m")]
    last_key = next(reversed(bucket))
    assert last_key == engine._text_key("first")


def test_buckets_are_separated_by_provider_model() -> None:
    _fresh()
    record_embedding("shared", [1.0], model="m1", provider="p")
    record_embedding("shared", [2.0], model="m2", provider="p")
    assert cached_embedding("shared", model="m1", provider="p") == [1.0]
    assert cached_embedding("shared", model="m2", provider="p") == [2.0]
    assert cache_stats()["buckets"] == 2


def test_eviction_respects_max_per_bucket(monkeypatch) -> None:
    _fresh()
    monkeypatch.setattr(engine, "_MAX_PER_BUCKET", 3)
    for i in range(5):
        record_embedding(f"k{i}", [float(i)], model="m", provider="p")
    bucket = engine._BUCKETS[engine._bucket_key("p", "m")]
    assert len(bucket) == 3
    # Oldest two (k0, k1) evicted; newest three remain.
    assert cached_embedding("k0", model="m", provider="p") is None
    assert cached_embedding("k1", model="m", provider="p") is None
    assert cached_embedding("k4", model="m", provider="p") == [4.0]


def test_reset_clears_all_buckets() -> None:
    _fresh()
    record_embedding("x", [1.0], model="m", provider="p")
    assert cache_stats()["entries"] == 1
    reset_embedding_cache()
    stats = cache_stats()
    assert stats["buckets"] == 0
    assert stats["entries"] == 0


def test_cache_stats_shape() -> None:
    _fresh()
    record_embedding("a", [1.0], model="m", provider="p")
    record_embedding("b", [2.0], model="m", provider="p")
    stats = cache_stats()
    assert stats["buckets"] == 1
    assert stats["entries"] == 2
    assert stats["max_per_bucket"] == engine._MAX_PER_BUCKET
