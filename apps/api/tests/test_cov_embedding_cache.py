from __future__ import annotations

import byte_embedding_cache.engine as engine
import pytest
from byte_embedding_cache.engine import (
    cache_stats,
    cached_embedding,
    clear_persistent_store,
    get_persistent_store,
    record_embedding,
    reset_embedding_cache,
    set_persistent_store,
    warm_from,
    warm_start_from,
)


def _fresh() -> None:
    clear_persistent_store()
    reset_embedding_cache()


@pytest.fixture(autouse=True)
def _isolate_store():
    """Every test starts and ends with a clean L1 and no bound L2 store.

    A bound store is module-global, so without teardown a persistence test
    would leak its fake into the never-worse pure-L1 tests.
    """
    _fresh()
    yield
    clear_persistent_store()
    reset_embedding_cache()


class FakeStore:
    """In-memory EmbeddingStore double keyed on (provider, model, text_hash)."""

    def __init__(self) -> None:
        self.data: dict[tuple[str, str, str], list[float]] = {}
        self.get_calls = 0
        self.put_calls = 0

    def get(self, provider: str, model: str, text_hash: str) -> list[float] | None:
        self.get_calls += 1
        vec = self.data.get((provider, model, text_hash))
        return list(vec) if vec is not None else None

    def put(self, provider: str, model: str, text_hash: str, vector: list[float]) -> None:
        self.put_calls += 1
        self.data[(provider, model, text_hash)] = list(vector)

    def warm(self, top_k: int):
        for (provider, model, text_hash), vec in list(self.data.items())[:top_k]:
            yield (provider, model, text_hash, list(vec))


class BoomStore:
    """EmbeddingStore double whose every method raises, to prove L1 survives L2 faults."""

    def get(self, provider: str, model: str, text_hash: str) -> list[float] | None:
        raise RuntimeError("l2 get down")

    def put(self, provider: str, model: str, text_hash: str, vector: list[float]) -> None:
        raise RuntimeError("l2 put down")

    def warm(self, top_k: int):
        raise RuntimeError("l2 warm down")


def test_bucket_key_format() -> None:
    assert engine._bucket_key("local", "bge-small") == "local:bge-small"


def test_text_key_deterministic_and_distinct() -> None:
    assert engine._text_key("hello") == engine._text_key("hello")
    assert engine._text_key("hello") != engine._text_key("world")
    # Content address switched to sha256: hexdigest is 64 chars.
    assert len(engine._text_key("hello")) == 64
    # Hex string, lower-case.
    assert all(c in "0123456789abcdef" for c in engine._text_key("hello"))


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


# --------------------------------------------------------------------------- #
# Persistent L2 store: read-through, write-through, warm-start, never-worse.
# --------------------------------------------------------------------------- #


def test_store_binding_set_get_clear() -> None:
    assert get_persistent_store() is None
    fake = FakeStore()
    set_persistent_store(fake)
    assert get_persistent_store() is fake
    clear_persistent_store()
    assert get_persistent_store() is None


def test_cache_stats_l2_disabled_by_default() -> None:
    stats = cache_stats()
    assert stats["l2_enabled"] is False
    assert stats["l2_gets"] == 0
    assert stats["l2_hits"] == 0
    assert stats["warm_loaded"] == 0


def test_cache_stats_l2_enabled_flag_tracks_binding() -> None:
    set_persistent_store(FakeStore())
    assert cache_stats()["l2_enabled"] is True
    clear_persistent_store()
    assert cache_stats()["l2_enabled"] is False


def test_read_through_populates_l1_from_l2() -> None:
    fake = FakeStore()
    key = engine._text_key("doc")
    fake.data[("p", "m", key)] = [9.0, 8.0]
    set_persistent_store(fake)

    # L1 is empty, so this must read through to L2.
    got = cached_embedding("doc", model="m", provider="p")
    assert got == [9.0, 8.0]
    assert fake.get_calls == 1

    stats = cache_stats()
    assert stats["l2_gets"] == 1
    assert stats["l2_hits"] == 1
    # Promoted into L1: a second lookup is served locally (no extra L2 get).
    again = cached_embedding("doc", model="m", provider="p")
    assert again == [9.0, 8.0]
    assert fake.get_calls == 1
    assert cache_stats()["l2_gets"] == 1
    assert cache_stats()["entries"] == 1


def test_read_through_miss_counts_get_not_hit() -> None:
    fake = FakeStore()
    set_persistent_store(fake)
    assert cached_embedding("absent", model="m", provider="p") is None
    stats = cache_stats()
    assert stats["l2_gets"] == 1
    assert stats["l2_hits"] == 0


def test_read_through_returns_copy_not_store_internal() -> None:
    fake = FakeStore()
    key = engine._text_key("doc")
    fake.data[("p", "m", key)] = [1.0, 2.0]
    set_persistent_store(fake)

    got = cached_embedding("doc", model="m", provider="p")
    assert got == [1.0, 2.0]
    got.append(99.0)
    # Mutating the returned list must not corrupt L1.
    again = cached_embedding("doc", model="m", provider="p")
    assert again == [1.0, 2.0]
    # ...nor the store's own row.
    assert fake.data[("p", "m", key)] == [1.0, 2.0]


def test_l1_hit_short_circuits_before_l2() -> None:
    fake = FakeStore()
    set_persistent_store(fake)
    record_embedding("local", [5.0], model="m", provider="p")
    # Already in L1, so L2.get must not be consulted.
    assert cached_embedding("local", model="m", provider="p") == [5.0]
    assert fake.get_calls == 0
    assert cache_stats()["l2_gets"] == 0


def test_write_through_persists_to_l2() -> None:
    fake = FakeStore()
    set_persistent_store(fake)
    record_embedding("text-a", [0.5, 0.25], model="m", provider="p")
    key = engine._text_key("text-a")
    assert fake.put_calls == 1
    assert fake.data[("p", "m", key)] == [0.5, 0.25]


def test_write_through_persists_independent_copy() -> None:
    fake = FakeStore()
    set_persistent_store(fake)
    vec = [1.0, 2.0]
    record_embedding("text-a", vec, model="m", provider="p")
    key = engine._text_key("text-a")
    # Caller mutating its source list afterward must not affect the stored row.
    vec.append(3.0)
    assert fake.data[("p", "m", key)] == [1.0, 2.0]


def test_write_through_keyed_by_provider_model_text() -> None:
    fake = FakeStore()
    set_persistent_store(fake)
    record_embedding("shared", [1.0], model="m1", provider="p")
    record_embedding("shared", [2.0], model="m2", provider="p")
    k = engine._text_key("shared")
    assert fake.data[("p", "m1", k)] == [1.0]
    assert fake.data[("p", "m2", k)] == [2.0]


def test_warm_start_from_preloads_l1_and_serves_without_recompute() -> None:
    fake_get = FakeStore()  # bound only to detect any unexpected read-through.
    key = engine._text_key("warm-doc")
    entries = [("p", "m", key, [3.0, 4.0])]

    n = warm_start_from(entries)
    assert n == 1
    assert cache_stats()["warm_loaded"] == 1
    assert cache_stats()["entries"] == 1

    set_persistent_store(fake_get)
    # Served straight from preloaded L1 -- no L2 get, no recompute.
    assert cached_embedding("warm-doc", model="m", provider="p") == [3.0, 4.0]
    assert fake_get.get_calls == 0
    assert cache_stats()["l2_gets"] == 0


def test_warm_from_alias_is_warm_start_from() -> None:
    assert warm_from is warm_start_from


def test_warm_start_from_store_warm_roundtrip() -> None:
    # Producer store with a couple of persisted rows.
    src = FakeStore()
    src.data[("p", "m", engine._text_key("a"))] = [1.0]
    src.data[("p", "m", engine._text_key("b"))] = [2.0]

    loaded = warm_start_from(src.warm(top_k=10))
    assert loaded == 2
    assert cached_embedding("a", model="m", provider="p") == [1.0]
    assert cached_embedding("b", model="m", provider="p") == [2.0]


def test_warm_start_from_respects_max_per_bucket(monkeypatch) -> None:
    monkeypatch.setattr(engine, "_MAX_PER_BUCKET", 2)
    entries = [("p", "m", engine._text_key(f"k{i}"), [float(i)]) for i in range(4)]
    loaded = warm_start_from(entries)
    assert loaded == 4
    bucket = engine._BUCKETS[engine._bucket_key("p", "m")]
    assert len(bucket) == 2
    # Earliest two evicted by LRU; last two retained.
    assert cached_embedding("k0", model="m", provider="p") is None
    assert cached_embedding("k3", model="m", provider="p") == [3.0]


def test_warm_start_from_skips_malformed_and_empty_rows() -> None:
    entries = [
        ("p", "m", engine._text_key("ok"), [1.0]),
        ("p", "m", "", [2.0]),            # empty hash
        ("p", "m", engine._text_key("z"), []),  # empty vector
        ("too", "few"),                  # wrong arity
        None,                            # not even a tuple
    ]
    loaded = warm_start_from(entries)
    assert loaded == 1
    assert cached_embedding("ok", model="m", provider="p") == [1.0]


def test_warm_start_from_casts_to_float() -> None:
    entries = [("p", "m", engine._text_key("ints"), [1, 2, 3])]
    warm_start_from(entries)
    got = cached_embedding("ints", model="m", provider="p")
    assert got == [1.0, 2.0, 3.0]
    assert all(isinstance(v, float) for v in got)


def test_l2_get_error_never_breaks_l1_read() -> None:
    set_persistent_store(BoomStore())
    # No L1 entry + L2.get raises -> clean miss, no exception.
    assert cached_embedding("x", model="m", provider="p") is None
    # The get attempt is still counted.
    assert cache_stats()["l2_gets"] == 1
    assert cache_stats()["l2_hits"] == 0
    # And an L1 entry is still served despite the broken L2.
    record_embedding("y", [7.0], model="m", provider="p")
    assert cached_embedding("y", model="m", provider="p") == [7.0]


def test_l2_get_malformed_payload_degrades_to_miss() -> None:
    class GarbageStore:
        def get(self, provider, model, text_hash):
            return ["not-a-number"]  # cast will fail -> clean miss

        def put(self, provider, model, text_hash, vector):
            pass

        def warm(self, top_k):
            return []

    set_persistent_store(GarbageStore())
    # Non-numeric payload must not raise and must not populate L1.
    assert cached_embedding("g", model="m", provider="p") is None
    stats = cache_stats()
    assert stats["l2_gets"] == 1
    assert stats["l2_hits"] == 0
    assert stats["entries"] == 0


def test_l2_get_empty_list_is_miss_not_hit() -> None:
    class EmptyStore:
        def get(self, provider, model, text_hash):
            return []

        def put(self, provider, model, text_hash, vector):
            pass

        def warm(self, top_k):
            return []

    set_persistent_store(EmptyStore())
    assert cached_embedding("e", model="m", provider="p") is None
    stats = cache_stats()
    assert stats["l2_gets"] == 1
    assert stats["l2_hits"] == 0


def test_l2_put_error_never_breaks_l1_write() -> None:
    set_persistent_store(BoomStore())
    # L2.put raises -> record_embedding must still populate L1.
    record_embedding("z", [1.0, 2.0], model="m", provider="p")
    assert cached_embedding("z", model="m", provider="p") == [1.0, 2.0]
    assert cache_stats()["entries"] == 1


def test_warm_start_from_swallows_faulty_iterator() -> None:
    def boom():
        yield ("p", "m", engine._text_key("a"), [1.0])
        raise RuntimeError("iterator blew up mid-drain")

    # Must not propagate; rows seen before the fault are loaded.
    loaded = warm_start_from(boom())
    assert loaded == 1
    assert cached_embedding("a", model="m", provider="p") == [1.0]


def test_disabled_l2_is_identical_to_pure_lru() -> None:
    # With no store bound, the L2 counters never move and behavior matches LRU.
    clear_persistent_store()
    assert cached_embedding("nope", model="m", provider="p") is None
    record_embedding("a", [1.0], model="m", provider="p")
    assert cached_embedding("a", model="m", provider="p") == [1.0]
    stats = cache_stats()
    assert stats["l2_enabled"] is False
    assert stats["l2_gets"] == 0
    assert stats["l2_hits"] == 0
    assert stats["warm_loaded"] == 0


def test_reset_clears_l2_counters_but_keeps_binding() -> None:
    fake = FakeStore()
    fake.data[("p", "m", engine._text_key("d"))] = [1.0]
    set_persistent_store(fake)
    cached_embedding("d", model="m", provider="p")  # bumps l2_gets/l2_hits
    warm_start_from([("p", "m", engine._text_key("w"), [2.0])])  # bumps warm_loaded
    assert cache_stats()["l2_gets"] == 1

    reset_embedding_cache()
    stats = cache_stats()
    assert stats["l2_gets"] == 0
    assert stats["l2_hits"] == 0
    assert stats["warm_loaded"] == 0
    # Binding survives a cache reset (only clear_persistent_store unbinds).
    assert stats["l2_enabled"] is True
    assert get_persistent_store() is fake


def test_store_satisfies_runtime_protocol() -> None:
    assert isinstance(FakeStore(), engine.EmbeddingStore)
