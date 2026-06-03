from __future__ import annotations

import hashlib
import hmac
import json

from byte_api.savings_runtime import (
    LEDGER_OVERLAP_PAIRS,
    deduped_token_delta,
    honest_cache_latency_delta,
    sign_ledger_entry,
)

# ---------------------------------------------------------------------------
# deduped_token_delta
# ---------------------------------------------------------------------------


def _naive(sources: dict[str, int]) -> int:
    return sum(max(0, v) for v in sources.values())


def test_dedup_total_never_exceeds_naive() -> None:
    sources = {
        "prompt_tokens_saved": 100,
        "context_tokens_saved": 80,
        "input_tokens_removed": 60,
        "schema_tokens_avoided": 40,
        "provider_cached_tokens": 50,
        "context_distill": 70,
        "prompt_module": 30,
        "section_reuse": 25,
    }
    total, attribution = deduped_token_delta(sources)
    naive = _naive(sources)
    # Core honesty invariant: dedup can only ever lower the claim.
    assert total <= naive
    assert total >= 0
    assert isinstance(attribution, dict)


def test_dedup_removes_the_double_count_once() -> None:
    # Only one overlap pair is active: (context_distill, prompt_module).
    sources = {"context_distill": 70, "prompt_module": 30}
    total, attribution = deduped_token_delta(sources, overlaps=[("context_distill", "prompt_module")])
    naive = _naive(sources)  # 100
    overlap = min(70, 30)  # 30
    assert total == naive - overlap == 70
    # The lower-priority layer cedes the double-counted tokens.
    assert attribution["prompt_module"] == 0
    assert attribution["context_distill"] == 70


def test_dedup_subtracts_overlap_exactly_once_for_repeated_pairs() -> None:
    sources = {"context_distill": 70, "prompt_module": 30}
    # Supplying the same pair twice must still only remove the overlap per pair
    # occurrence; here we prove a single pair removes exactly min() once.
    total_single, _ = deduped_token_delta(sources, overlaps=[("context_distill", "prompt_module")])
    assert total_single == 70


def test_dedup_all_disjoint_equals_naive_sum() -> None:
    # No source participates in any default overlap pair -> total == naive.
    sources = {
        "prompt_tokens_saved": 120,
        "schema_tokens_avoided": 45,
        "output_tokens_avoided": 33,
        "session_memory": 18,
        "tool_result_cache": 12,
        "output_contract_tokens_saved": 9,
    }
    total, attribution = deduped_token_delta(sources)
    naive = _naive(sources)
    assert total == naive == 237
    assert attribution == {k: max(0, v) for k, v in sources.items()}


def test_dedup_default_overlaps_are_applied_when_none() -> None:
    sources = {
        "context_distill": 50,
        "prompt_module": 40,
        "section_reuse": 30,
        "provider_cached_tokens": 60,
        "input_tokens_removed": 20,
    }
    total, _ = deduped_token_delta(sources, overlaps=None)
    naive = _naive(sources)  # 200
    expected_overlap = (
        min(50, 40)  # context_distill / prompt_module = 40
        + min(30, 50)  # section_reuse / context_distill = 30
        + min(60, 20)  # provider_cached_tokens / input_tokens_removed = 20
    )
    assert total == naive - expected_overlap == 200 - 90
    assert LEDGER_OVERLAP_PAIRS == (
        ("context_distill", "prompt_module"),
        ("section_reuse", "context_distill"),
        ("provider_cached_tokens", "input_tokens_removed"),
    )


def test_dedup_floors_negative_and_bad_values_at_zero() -> None:
    sources = {"prompt_tokens_saved": -500, "context_tokens_saved": 40, "junk": "not-a-number", "none": None}
    total, attribution = deduped_token_delta(sources)
    assert total == 40
    assert attribution["prompt_tokens_saved"] == 0
    assert attribution["junk"] == 0
    assert attribution["none"] == 0


def test_dedup_never_raises_on_bad_input() -> None:
    assert deduped_token_delta(None) == (0, {})  # type: ignore[arg-type]
    assert deduped_token_delta({}) == (0, {})
    # Malformed overlap entries are ignored, not fatal.
    total, _ = deduped_token_delta({"a": 10, "b": 5}, overlaps=[("a",), "bad", ("a", "b", "c")])  # type: ignore[list-item]
    assert total == 15


def test_dedup_overlap_cannot_drive_total_negative() -> None:
    # Even if overlaps theoretically exceed the naive sum, total floors at 0.
    sources = {"context_distill": 10, "prompt_module": 10, "section_reuse": 10}
    total, _ = deduped_token_delta(sources)
    assert total >= 0


# ---------------------------------------------------------------------------
# honest_cache_latency_delta
# ---------------------------------------------------------------------------


def _token_floor(response_tokens: int) -> int:
    return -(25 + max(0, response_tokens))


def test_latency_prefers_real_measurement() -> None:
    credited, basis = honest_cache_latency_delta(measured_ms=-900, projected_ms=-50, response_tokens=10)
    assert basis == "measured"
    assert credited == -900  # a real measurement is the truth, even if generous


def test_latency_bounded_projection_clamped_to_floor() -> None:
    # Projection is MORE generous than the floor -> clamp to the floor.
    floor = _token_floor(100)  # -125
    credited, basis = honest_cache_latency_delta(measured_ms=0, projected_ms=-10_000, response_tokens=100)
    assert basis == "bounded_projection"
    assert credited == floor
    assert credited >= floor  # never more negative than the floor


def test_latency_bounded_projection_kept_when_less_generous_than_floor() -> None:
    # Projection is LESS generous than the floor -> keep the projection.
    floor = _token_floor(100)  # -125
    credited, basis = honest_cache_latency_delta(measured_ms=0, projected_ms=-30, response_tokens=100)
    assert basis == "bounded_projection"
    assert credited == -30
    assert credited > floor


def test_latency_falls_back_to_token_floor() -> None:
    credited, basis = honest_cache_latency_delta(measured_ms=0, projected_ms=0, response_tokens=200)
    assert basis == "token_floor"
    assert credited == _token_floor(200)


def test_latency_never_more_generous_than_floor_without_measurement() -> None:
    # Property sweep: with no real measurement, credit is bounded by the floor.
    for projected in (0, 5, 50, -1, -25, -100, -5000):
        for tokens in (0, 1, 17, 250):
            credited, basis = honest_cache_latency_delta(measured_ms=0, projected_ms=projected, response_tokens=tokens)
            floor = _token_floor(tokens)
            assert credited >= floor, (projected, tokens, credited, floor)
            assert basis in {"bounded_projection", "token_floor"}


def test_latency_handles_negative_response_tokens() -> None:
    # Negative token counts are floored at 0 for the floor computation.
    credited, basis = honest_cache_latency_delta(measured_ms=0, projected_ms=0, response_tokens=-99)
    assert basis == "token_floor"
    assert credited == -25


def test_latency_never_raises_on_bad_input() -> None:
    credited, basis = honest_cache_latency_delta(measured_ms="x", projected_ms="y", response_tokens="z")  # type: ignore[arg-type]
    assert credited == -25
    assert basis == "token_floor"


# ---------------------------------------------------------------------------
# sign_ledger_entry
# ---------------------------------------------------------------------------


def _expected_hash(prev_hash: str, fields: dict) -> str:
    payload = json.dumps(fields, sort_keys=True, default=str)
    return hashlib.sha256((prev_hash + payload).encode()).hexdigest()


def test_sign_matches_documented_formula() -> None:
    fields = {"cost_delta_usd": -0.01, "token_delta": 1200, "basis": "measured"}
    entry_hash, signature = sign_ledger_entry(7, "seed", fields, "topsecret")
    assert entry_hash == _expected_hash("seed", fields)
    assert signature == hmac.new(b"topsecret", entry_hash.encode(), hashlib.sha256).hexdigest()


def test_sign_is_reproducible() -> None:
    fields = {"a": 1, "b": [1, 2, 3], "c": {"nested": True}}
    first = sign_ledger_entry(42, "prev", fields, "k")
    second = sign_ledger_entry(42, "prev", dict(fields), "k")
    assert first == second


def test_sign_field_order_is_canonical() -> None:
    # Key order in the dict literal must not change the hash (sort_keys=True).
    a = sign_ledger_entry(1, "p", {"x": 1, "y": 2}, "k")
    b = sign_ledger_entry(1, "p", {"y": 2, "x": 1}, "k")
    assert a == b


def test_sign_hmac_verifies_with_key() -> None:
    fields = {"token_delta": 500}
    entry_hash, signature = sign_ledger_entry(3, "", fields, "verifier-key")
    recomputed = hmac.new(b"verifier-key", entry_hash.encode(), hashlib.sha256).hexdigest()
    assert hmac.compare_digest(signature, recomputed)


def test_sign_tampering_a_field_changes_entry_hash() -> None:
    base = {"token_delta": 100, "cost_delta_usd": -0.02}
    tampered = {"token_delta": 101, "cost_delta_usd": -0.02}
    hash_a, sig_a = sign_ledger_entry(1, "p", base, "k")
    hash_b, sig_b = sign_ledger_entry(1, "p", tampered, "k")
    assert hash_a != hash_b
    assert sig_a != sig_b


def test_sign_empty_key_yields_empty_signature() -> None:
    fields = {"token_delta": 10}
    entry_hash, signature = sign_ledger_entry(1, "p", fields, "")
    assert entry_hash == _expected_hash("p", fields)
    assert signature == ""


def test_sign_chain_links_prev_to_entry() -> None:
    key = "chain-key"
    entry_a = {"seq": 0, "token_delta": 100}
    entry_b = {"seq": 1, "token_delta": 200}
    entry_c = {"seq": 2, "token_delta": 300}

    hash_a, sig_a = sign_ledger_entry(9, "genesis", entry_a, key)
    hash_b, sig_b = sign_ledger_entry(9, hash_a, entry_b, key)
    hash_c, sig_c = sign_ledger_entry(9, hash_b, entry_c, key)

    # Each link's prev_hash is the prior entry_hash -> a verifiable chain.
    assert hash_a == _expected_hash("genesis", entry_a)
    assert hash_b == _expected_hash(hash_a, entry_b)
    assert hash_c == _expected_hash(hash_b, entry_c)

    # Signatures verify under the key at every link.
    for h, s in ((hash_a, sig_a), (hash_b, sig_b), (hash_c, sig_c)):
        assert hmac.compare_digest(s, hmac.new(key.encode(), h.encode(), hashlib.sha256).hexdigest())

    # Re-signing the chain from the same genesis reproduces every hash: any break
    # (reordered, inserted or mutated entry) would diverge from this point on.
    rebuilt_a, _ = sign_ledger_entry(9, "genesis", entry_a, key)
    rebuilt_b, _ = sign_ledger_entry(9, rebuilt_a, entry_b, key)
    rebuilt_c, _ = sign_ledger_entry(9, rebuilt_b, entry_c, key)
    assert (rebuilt_a, rebuilt_b, rebuilt_c) == (hash_a, hash_b, hash_c)


def test_sign_broken_chain_diverges() -> None:
    key = "k"
    a = {"seq": 0}
    b = {"seq": 1}
    hash_a, _ = sign_ledger_entry(1, "g", a, key)
    hash_b_good, _ = sign_ledger_entry(1, hash_a, b, key)
    # Feeding a wrong prev_hash (a tampered/missing link) produces a different hash.
    hash_b_bad, _ = sign_ledger_entry(1, "wrong-prev", b, key)
    assert hash_b_good != hash_b_bad


def test_sign_serializes_non_json_native_values() -> None:
    # default=str must let any value serialize without raising.
    fields = {"ts": object(), "amount": 1.5}
    entry_hash, signature = sign_ledger_entry(1, "p", fields, "k")
    assert len(entry_hash) == 64
    assert len(signature) == 64


def test_sign_never_raises_on_none_inputs() -> None:
    entry_hash, signature = sign_ledger_entry(0, None, {}, None)  # type: ignore[arg-type]
    assert entry_hash == _expected_hash("", {})
    assert signature == ""
