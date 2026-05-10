from __future__ import annotations

from byte_api.savings_runtime import _savings_floor


def test_verified_route_savings_floor_is_25_percent_for_live_presets() -> None:
    assert _savings_floor("balanced") == 0.25
    assert _savings_floor("max_savings") == 0.25
    assert _savings_floor("lowest_latency") == 0.25
    assert _savings_floor("manual") == 1.0
