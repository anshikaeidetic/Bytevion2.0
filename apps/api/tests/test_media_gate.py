"""Phase 4 media enablement: the per-org gate honors the env kill switch, the per-org override,
and the deployment-wide opt-out bootstrap. The root conftest forces the Windows Selector loop."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import byte_api.byte_av_router as router


def _gate(override: str, *, kill_on: bool, bootstrap: bool, settings_row: Any = None, monkeypatch: Any) -> tuple[bool, str]:
    fake = SimpleNamespace(media_pipeline_enabled=kill_on, media_override_bootstrap=bootstrap)
    monkeypatch.setattr(router, "get_settings", lambda: fake)
    org = SimpleNamespace(media_pipeline_override=override)
    return asyncio.run(router.gate(None, org=org, settings_row=settings_row))


def test_gate_org_override_off_wins(monkeypatch: Any) -> None:
    enabled, reason = _gate("off", kill_on=True, bootstrap=True, monkeypatch=monkeypatch)
    assert enabled is False and reason == "org_override_off"


def test_gate_org_override_on(monkeypatch: Any) -> None:
    enabled, reason = _gate("on", kill_on=False, bootstrap=False, monkeypatch=monkeypatch)
    assert enabled is True and reason == "org_override_on"


def test_gate_kill_switch_off_blocks_even_with_bootstrap(monkeypatch: Any) -> None:
    enabled, reason = _gate("unset", kill_on=False, bootstrap=True, monkeypatch=monkeypatch)
    assert enabled is False and reason == "kill_switch_off"


def test_gate_bootstrap_default_on(monkeypatch: Any) -> None:
    enabled, reason = _gate("unset", kill_on=True, bootstrap=True, monkeypatch=monkeypatch)
    assert enabled is True and reason == "bootstrap_default_on"


def test_gate_without_bootstrap_is_flag_gated(monkeypatch: Any) -> None:
    # No bootstrap, unset override, no settings row: stays off exactly as before (never-worse).
    enabled, reason = _gate("unset", kill_on=True, bootstrap=False, settings_row=None, monkeypatch=monkeypatch)
    assert enabled is False and reason == "settings_missing"
