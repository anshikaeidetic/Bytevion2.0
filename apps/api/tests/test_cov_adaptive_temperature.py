from __future__ import annotations

from byte_adaptive_temperature.engine import adaptive_temperature, intent_temperature_floor_ceiling


def test_known_and_unknown_intent_bands() -> None:
    assert intent_temperature_floor_ceiling("math_problem") == (0.0, 0.3, 0.0)
    assert intent_temperature_floor_ceiling("creative") == (0.7, 1.4, 1.0)
    # Unknown intent gets the permissive default band.
    assert intent_temperature_floor_ceiling("totally-unknown") == (0.0, 1.2, 0.7)


def test_caller_none_uses_intent_default() -> None:
    value, metrics = adaptive_temperature(intent_class="chat", caller_temperature=None)
    assert value == 0.7
    assert metrics["reason"] == "intent_default"
    assert metrics["caller_value"] == -1.0
    assert metrics["applied"] == 0.7


def test_caller_value_inside_band_wins() -> None:
    value, metrics = adaptive_temperature(intent_class="chat", caller_temperature=0.6)
    assert value == 0.6
    assert metrics["reason"] == "caller"


def test_caller_value_below_floor_raised() -> None:
    value, metrics = adaptive_temperature(intent_class="creative", caller_temperature=0.1)
    assert value == 0.7
    assert metrics["reason"] == "raised_to_floor"


def test_caller_value_above_ceiling_clamped() -> None:
    value, metrics = adaptive_temperature(intent_class="math_problem", caller_temperature=1.9)
    assert value == 0.3
    assert metrics["reason"] == "clamped_to_ceiling"


def test_low_confidence_retry_lowers_temperature() -> None:
    value, metrics = adaptive_temperature(
        intent_class="reasoning", caller_temperature=0.4, cascade_confidence=0.2, is_retry=True
    )
    assert metrics["reason"] == "retry_lower_temp"
    assert value < 0.4
    assert value >= 0.0


def test_retry_with_high_confidence_is_unchanged() -> None:
    value, metrics = adaptive_temperature(
        intent_class="reasoning", caller_temperature=0.4, cascade_confidence=0.9, is_retry=True
    )
    assert value == 0.4
    assert metrics["reason"] == "caller"


def test_retry_at_floor_does_not_go_lower() -> None:
    # base already equals the floor -> retry_value == base, no further drop.
    value, metrics = adaptive_temperature(
        intent_class="math_problem", caller_temperature=0.0, cascade_confidence=0.1, is_retry=True
    )
    assert value == 0.0
    assert metrics["reason"] == "caller"


# --- P0 per-provider clamp (live 4xx fix) ---------------------------------


def test_provider_max_clamps_creative_default_for_anthropic() -> None:
    # The creative band default is 1.0 which is at Anthropic's 1.0 ceiling, but the band
    # CEILING (1.4) must be reported clamped to 1.0 so an out-of-band caller can't escape it.
    value, metrics = adaptive_temperature(
        intent_class="creative", caller_temperature=None, provider_max=1.0
    )
    assert value <= 1.0
    assert metrics["ceiling"] == 1.0
    assert metrics["provider_max"] == 1.0
    assert metrics["provider_clamped"] is True


def test_provider_max_clamps_out_of_band_caller_down_to_anthropic_ceiling() -> None:
    # Caller asks for 1.4 on a creative request to an Anthropic model: must clamp to 1.0,
    # never emit 1.4 (the live 4xx). Range-clamp DOWN only.
    value, metrics = adaptive_temperature(
        intent_class="creative", caller_temperature=1.4, provider_max=1.0
    )
    assert value == 1.0
    assert metrics["reason"] == "clamped_to_ceiling"
    assert metrics["applied"] == 1.0


def test_provider_max_openai_allows_full_band() -> None:
    # On an OpenAI-compatible provider (2.0), the creative band ceiling 1.4 is unchanged.
    value, metrics = adaptive_temperature(
        intent_class="creative", caller_temperature=1.4, provider_max=2.0
    )
    assert value == 1.4
    assert metrics["ceiling"] == 1.4
    assert metrics["provider_clamped"] is False


def test_provider_max_does_not_affect_in_band_caller() -> None:
    # Caller value already inside the (clamped) band is preserved exactly — clamp is one-way.
    value, metrics = adaptive_temperature(
        intent_class="creative", caller_temperature=0.9, provider_max=1.0
    )
    assert value == 0.9
    assert metrics["reason"] == "caller"


def test_provider_max_clamps_permissive_fallback_band() -> None:
    # The unknown-intent permissive fallback ceiling (1.2) must also respect provider_max.
    value, metrics = adaptive_temperature(
        intent_class="totally-unknown", caller_temperature=1.2, provider_max=1.0
    )
    assert value == 1.0
    assert metrics["ceiling"] == 1.0
    assert metrics["provider_clamped"] is True


def test_provider_max_none_is_unchanged_behaviour() -> None:
    # No provider_max -> identical to the pre-clamp behaviour (creative default 1.0, ceiling 1.4).
    value, metrics = adaptive_temperature(intent_class="creative", caller_temperature=None)
    assert value == 1.0
    assert metrics["ceiling"] == 1.4
    assert metrics["provider_max"] == -1.0
    assert metrics["provider_clamped"] is False
