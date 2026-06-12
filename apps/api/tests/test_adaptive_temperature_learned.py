from __future__ import annotations

from byte_adaptive_temperature.engine import _INTENT_BANDS, adaptive_temperature
from byte_adaptive_temperature.learned import (
    ByteAdaptiveTempModel,
    cold_start_temperature_model,
    deserialize,
    difficulty_interpolated_temperature,
    heuristic_temperature,
    serialize,
    temperature_training_examples,
    train_adaptive_temperature_model,
)
from byte_api.single_model_governor import (
    model_capability_profile,
    provider_temperature_max,
)
from byte_reasoning.engine import byte_reasoning_difficulty

# --- provider_temperature_max (the P0 ceiling source) ----------------------


def test_provider_temperature_max_per_family() -> None:
    anthropic = model_capability_profile("byte_messages", "claude-sonnet-4-6")
    openai = model_capability_profile("byte_compatible", "gpt-5-mini")
    gemini = model_capability_profile("byte_generative", "models/gemini-2.5-flash")
    reasoning = model_capability_profile("byte_reasoning", "o3")
    assert provider_temperature_max(anthropic) == 1.0
    assert provider_temperature_max(openai) == 2.0
    assert provider_temperature_max(gemini) == 2.0
    assert provider_temperature_max(reasoning) == 2.0
    # Unknown/empty profile defaults to the permissive 2.0 (only Anthropic is restrictive).
    assert provider_temperature_max({}) == 2.0


# --- EMISSION SAFETY: the P0 proof ----------------------------------------


def test_no_band_provider_combo_exceeds_provider_max() -> None:
    """No intent band, on any provider, can emit a temperature above that provider's
    accepted maximum — the P0 emission-safety contract (zero out-of-range)."""
    anthropic = model_capability_profile("byte_messages", "claude-3-5-sonnet")
    openai = model_capability_profile("byte_compatible", "gpt-4o")
    for capability in (anthropic, openai):
        pmax = provider_temperature_max(capability)
        for intent_class in _INTENT_BANDS:
            _floor, ceiling, _default = _INTENT_BANDS[intent_class]
            # Probe the band default, an out-of-band-high caller, and the raw ceiling itself.
            for caller in (None, ceiling, ceiling + 1.0, 2.0, 5.0):
                value, _metrics = adaptive_temperature(
                    intent_class=intent_class,
                    caller_temperature=caller,
                    provider_max=pmax,
                )
                assert value <= pmax + 1e-9, (intent_class, caller, pmax, value)
                assert value >= 0.0


def test_anthropic_creative_band_never_exceeds_one() -> None:
    """Headline P0 assertion: for Anthropic (max 1.0) the creative band — whose in-repo
    ceiling is 1.4 — can never emit above 1.0 (the live 4xx this fix removes)."""
    anthropic = model_capability_profile("byte_messages", "claude-3-opus")
    pmax = provider_temperature_max(anthropic)
    assert pmax == 1.0
    for caller in (None, 1.4, 1.3, 2.0, 99.0):
        value, _metrics = adaptive_temperature(
            intent_class="creative", caller_temperature=caller, provider_max=pmax
        )
        assert value <= 1.0
    # And via the learned cold-start surface (also routed through the clamp).
    model = cold_start_temperature_model(org_id=1)
    _score, features = byte_reasoning_difficulty(
        [{"role": "user", "content": "write a wild poem about the sea"}], "creative"
    )
    assert model.predict(features, intent_class="creative", caller_temperature=1.4, provider_max=1.0) <= 1.0


# --- caller value inside band unchanged ------------------------------------


def test_caller_value_inside_band_unchanged_under_clamp() -> None:
    # An in-band caller value is preserved exactly on every provider (clamp is one-directional).
    for pmax in (1.0, 2.0):
        value, metrics = adaptive_temperature(
            intent_class="creative", caller_temperature=0.8, provider_max=pmax
        )
        assert value == 0.8
        assert metrics["reason"] == "caller"


# --- cold-start learned == _INTENT_BANDS outputs ---------------------------


def test_cold_start_predict_is_byte_identical_to_bands() -> None:
    """The cold-start learned model's predict reproduces adaptive_temperature exactly for every
    intent band and both providers — the never-worse guarantee."""
    model = cold_start_temperature_model(org_id=7)
    for intent_class in _INTENT_BANDS:
        _score, features = byte_reasoning_difficulty(
            [{"role": "user", "content": f"a representative {intent_class} request about systems"}],
            intent_class,
        )
        for pmax in (1.0, 2.0):
            for caller in (None, 0.5, 1.4):
                expected, _m = adaptive_temperature(
                    intent_class=intent_class, caller_temperature=caller, provider_max=pmax
                )
                got = model.predict(
                    features, intent_class=intent_class, caller_temperature=caller, provider_max=pmax
                )
                assert got == expected, (intent_class, pmax, caller, got, expected)


def test_cold_start_predict_reads_intent_from_features_dict() -> None:
    # When intent_class isn't passed explicitly, predict reads it from the engine feature dict.
    model = cold_start_temperature_model(org_id=3)
    _score, features = byte_reasoning_difficulty(
        [{"role": "user", "content": "brainstorm names"}], "brainstorm"
    )
    expected = heuristic_temperature("brainstorm", provider_max=2.0)
    assert model.predict(features, provider_max=2.0) == expected


# --- difficulty interpolation is deterministic + in-band -------------------


def test_difficulty_interpolation_is_deterministic() -> None:
    a = difficulty_interpolated_temperature("analysis", 0.42, provider_max=2.0)
    b = difficulty_interpolated_temperature("analysis", 0.42, provider_max=2.0)
    assert a == b


def test_difficulty_interpolation_monotonic_and_in_band() -> None:
    # Harder prompts pull toward the floor; easier toward the ceiling; always within the band.
    floor, ceiling, _default = _INTENT_BANDS["explanation"]
    easy = difficulty_interpolated_temperature("explanation", 0.0, provider_max=2.0)
    hard = difficulty_interpolated_temperature("explanation", 1.0, provider_max=2.0)
    mid = difficulty_interpolated_temperature("explanation", 0.5, provider_max=2.0)
    assert easy == ceiling
    assert hard == floor
    assert floor <= mid <= ceiling
    assert hard <= mid <= easy


def test_difficulty_interpolation_respects_provider_max() -> None:
    # Interpolating the creative band on Anthropic still never exceeds 1.0 at any difficulty.
    for d in (0.0, 0.25, 0.5, 0.75, 1.0):
        value = difficulty_interpolated_temperature("creative", d, provider_max=1.0)
        assert value <= 1.0
        assert value >= 0.0


# --- trained-model emission safety + serialization -------------------------


def test_trained_model_clamps_to_provider_max() -> None:
    # A pathological trained model with a huge bias would saturate the sigmoid to ~1.0 fraction;
    # the emission must still be clamped to the provider ceiling.
    from byte_adaptive_temperature.learned import FEATURE_ORDER

    runaway = ByteAdaptiveTempModel(
        org_id=1, kind="byte_adaptive_temperature", version=1,
        weights=[0.0] * len(FEATURE_ORDER), bias=50.0,
        feature_means=[0.0] * len(FEATURE_ORDER), feature_scales=[1.0] * len(FEATURE_ORDER),
        n_train=10, auc=0.9, source="trained",
    )
    _score, features = byte_reasoning_difficulty(
        [{"role": "user", "content": "anything"}], "chat"
    )
    assert runaway.predict(features, intent_class="chat", provider_max=1.0) <= 1.0
    assert runaway.predict(features, intent_class="chat", provider_max=2.0) <= 2.0


def test_trained_model_honours_caller_in_band() -> None:
    from byte_adaptive_temperature.learned import FEATURE_ORDER

    trained = ByteAdaptiveTempModel(
        org_id=1, kind="byte_adaptive_temperature", version=1,
        weights=[0.0] * len(FEATURE_ORDER), bias=50.0,
        feature_means=[0.0] * len(FEATURE_ORDER), feature_scales=[1.0] * len(FEATURE_ORDER),
        n_train=10, auc=0.9, source="trained",
    )
    _score, features = byte_reasoning_difficulty(
        [{"role": "user", "content": "anything"}], "creative"
    )
    # In-band caller wins even for a trained model (caller-wins-in-band contract).
    assert trained.predict(features, intent_class="creative", caller_temperature=0.9, provider_max=2.0) == 0.9


def test_serialize_round_trip() -> None:
    model = cold_start_temperature_model(org_id=11, version=2)
    restored = deserialize(serialize(model))
    assert restored is not None
    assert restored.org_id == 11
    assert restored.source == "cold_start"
    _score, features = byte_reasoning_difficulty(
        [{"role": "user", "content": "explain caching"}], "explanation"
    )
    assert restored.predict(features, intent_class="explanation", provider_max=2.0) == model.predict(
        features, intent_class="explanation", provider_max=2.0
    )


def test_deserialize_bad_payload_returns_none() -> None:
    assert deserialize(None) is None
    assert deserialize("") is None
    assert deserialize("not-json") is None
    assert deserialize({"no_weights": True}) is None


# --- offline trainer: never-worse + promotion shape ------------------------


def test_training_examples_are_in_range_fractions() -> None:
    examples = temperature_training_examples(provider_max=2.0)
    assert len(examples) > 0
    for ex in examples:
        assert 0.0 <= ex["label"] <= 1.0
        assert "structured_json" in ex["features"]


def test_train_returns_serialized_model_and_promotion_metrics() -> None:
    payload, metrics = train_adaptive_temperature_model(provider_max=2.0)
    restored = deserialize(payload)
    assert restored is not None
    assert metrics["status"] in {"active", "shadow"}
    assert "model_mae" in metrics
    assert "heuristic_mae" in metrics
    assert "holdout_pgr" in metrics
    # Whatever the outcome, the served model can never emit out of range.
    _score, features = byte_reasoning_difficulty(
        [{"role": "user", "content": "design a consensus protocol"}], "reasoning"
    )
    assert restored.predict(features, intent_class="reasoning", provider_max=1.0) <= 1.0


def test_degenerate_in_sample_holdout_never_promotes() -> None:
    # Two distinct-label rows force the (rows, rows) split: the "holdout" IS the training set,
    # so even a perfect in-sample fit must stay shadow.
    bank = temperature_training_examples(provider_max=2.0)
    low = min(bank, key=lambda ex: float(ex["label"]))
    high = max(bank, key=lambda ex: float(ex["label"]))
    _payload, metrics = train_adaptive_temperature_model([low, high], provider_max=2.0)
    assert metrics["promoted"] is False
    assert metrics["status"] == "shadow"
