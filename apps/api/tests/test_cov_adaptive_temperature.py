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
