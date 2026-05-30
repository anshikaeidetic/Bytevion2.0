"""Focused unit coverage for byte_api.engine_runtime.

These tests drive the runtime helpers directly (no FastAPI app, no real
network, no subprocess) by swapping settings via monkeypatch and stubbing the
httpx client. They complement test_engine_runtime.py, which exercises the same
behaviour through the HTTP surface; here we hit the function bodies and the
process/error branches that the endpoint tests do not reach.
"""

from __future__ import annotations

import asyncio
import subprocess
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from byte_api import engine_runtime


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _settings(**overrides: Any) -> SimpleNamespace:
    """Build a settings stub with the fields engine_runtime reads."""
    base: dict[str, Any] = {
        "engine_host": "127.0.0.1",
        "engine_port": 30000,
        "engine_command": "",
        "engine_model_path": "",
        "engine_quant_artifact": "",
        "engine_model_name": "",
        "engine_api_key": "",
        "engine_auto_alias": "byte-default",
        "engine_probe_timeout_seconds": 2.0,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


@pytest.fixture(autouse=True)
def _reset_module_state():
    """Keep module globals deterministic across tests."""
    engine_runtime._engine_process = None
    engine_runtime._started_at = None
    engine_runtime._last_error = ""
    yield
    engine_runtime._engine_process = None
    engine_runtime._started_at = None
    engine_runtime._last_error = ""


def _patch_settings(monkeypatch, settings: SimpleNamespace) -> None:
    monkeypatch.setattr(engine_runtime, "get_settings", lambda: settings)


class _Resp:
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code


class _FakeClient:
    """Async context manager mimicking httpx.AsyncClient for probe_engine."""

    last_init_timeout: Any = None

    def __init__(self, *, results: list[Any]) -> None:
        # results is consumed per-call; each item is a status int or an Exception
        self._results = list(results)
        self.calls: list[tuple[str, dict[str, str]]] = []

    async def __aenter__(self) -> _FakeClient:
        return self

    async def __aexit__(self, *exc: object) -> bool:
        return False

    async def get(self, url: str, headers: dict[str, str] | None = None) -> _Resp:
        self.calls.append((url, headers or {}))
        outcome = self._results.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return _Resp(outcome)


def _install_client(monkeypatch, *, results: list[Any]) -> dict[str, Any]:
    """Patch httpx.AsyncClient so probe_engine uses our fake; capture state."""
    holder: dict[str, Any] = {"client": None, "timeout": None}

    def _factory(*, timeout: Any = None) -> _FakeClient:
        client = _FakeClient(results=results)
        holder["client"] = client
        holder["timeout"] = timeout
        return client

    monkeypatch.setattr(engine_runtime.httpx, "AsyncClient", _factory)
    return holder


# --------------------------------------------------------------------------- #
# pure URL / config helpers
# --------------------------------------------------------------------------- #
def test_engine_base_and_v1_url(monkeypatch) -> None:
    _patch_settings(monkeypatch, _settings(engine_host="10.0.0.5", engine_port=8123))
    assert engine_runtime.engine_base_url() == "http://10.0.0.5:8123"
    assert engine_runtime.engine_v1_url() == "http://10.0.0.5:8123/v1"


def test_engine_configured_true_each_source(monkeypatch) -> None:
    _patch_settings(monkeypatch, _settings(engine_command="serve --model x"))
    assert engine_runtime.engine_configured() is True

    _patch_settings(monkeypatch, _settings(engine_model_path="/models/byte.gguf"))
    assert engine_runtime.engine_configured() is True

    _patch_settings(monkeypatch, _settings(engine_quant_artifact="artifact://q4"))
    assert engine_runtime.engine_configured() is True


def test_engine_configured_false_when_unset(monkeypatch) -> None:
    _patch_settings(monkeypatch, _settings())
    assert engine_runtime.engine_configured() is False


@pytest.mark.parametrize("disabled", ["", "0", "false", "off", "none", "OFF", "None", "FALSE"])
def test_engine_alias_disabled_values_return_empty(monkeypatch, disabled: str) -> None:
    _patch_settings(monkeypatch, _settings(engine_auto_alias=disabled))
    assert engine_runtime.engine_alias() == ""


def test_engine_alias_enabled_value_passthrough(monkeypatch) -> None:
    _patch_settings(monkeypatch, _settings(engine_auto_alias="byte-prime"))
    assert engine_runtime.engine_alias() == "byte-prime"


def test_engine_model_ref_prefers_model_name(monkeypatch) -> None:
    _patch_settings(monkeypatch, _settings(engine_model_name="byte-xl", engine_auto_alias="byte-default"))
    assert engine_runtime.engine_model_ref() == "byte-xl"


def test_engine_model_ref_falls_back_to_alias(monkeypatch) -> None:
    _patch_settings(monkeypatch, _settings(engine_model_name="", engine_auto_alias="byte-alias"))
    assert engine_runtime.engine_model_ref() == "byte-alias"


def test_engine_model_ref_final_default(monkeypatch) -> None:
    # No model name and alias disabled -> hard default.
    _patch_settings(monkeypatch, _settings(engine_model_name="", engine_auto_alias="off"))
    assert engine_runtime.engine_model_ref() == "byte-default"


def test_auth_headers_with_key(monkeypatch) -> None:
    _patch_settings(monkeypatch, _settings(engine_api_key="byte-secret-key"))
    assert engine_runtime._auth_headers() == {"Authorization": "Bearer byte-secret-key"}


def test_auth_headers_without_key(monkeypatch) -> None:
    _patch_settings(monkeypatch, _settings(engine_api_key=""))
    assert engine_runtime._auth_headers() == {}


# --------------------------------------------------------------------------- #
# _launch_plan
# --------------------------------------------------------------------------- #
def test_launch_plan_unconfigured(monkeypatch) -> None:
    _patch_settings(monkeypatch, _settings())
    plan = engine_runtime._launch_plan()
    assert plan["status"] == "unconfigured"
    assert plan["configured"] is False
    assert plan["ready"] is False
    assert plan["plan_kind"] == "native_provider_endpoint"
    assert plan["model_state"] == "not_configured"
    assert plan["base_url_state"] == "provider"
    assert plan["params"] == {}
    assert plan["fingerprint"] == ""


def test_launch_plan_configured_with_model_and_command(monkeypatch) -> None:
    _patch_settings(
        monkeypatch,
        _settings(engine_command="serve", engine_model_name="byte-xl", engine_auto_alias="byte-default"),
    )
    plan = engine_runtime._launch_plan()
    assert plan["status"] == "ready"
    assert plan["configured"] is True
    assert plan["ready"] is True
    assert plan["alias"] == "byte-default"
    assert plan["model_state"] == "configured"
    assert plan["base_url_state"] == "configured"


# --------------------------------------------------------------------------- #
# probe_engine
# --------------------------------------------------------------------------- #
def test_probe_engine_unconfigured_short_circuits(monkeypatch) -> None:
    _patch_settings(monkeypatch, _settings())
    holder = _install_client(monkeypatch, results=[])
    assert asyncio.run(engine_runtime.probe_engine()) is False
    # No client should have been constructed.
    assert holder["client"] is None


def test_probe_engine_health_ok(monkeypatch) -> None:
    _patch_settings(monkeypatch, _settings(engine_command="serve", engine_api_key="k"))
    holder = _install_client(monkeypatch, results=[200])
    assert asyncio.run(engine_runtime.probe_engine()) is True
    client = holder["client"]
    # Only the first path (/health) is probed because it already succeeded.
    assert client.calls[0][0].endswith("/health")
    assert client.calls[0][1] == {"Authorization": "Bearer k"}
    assert holder["timeout"] == 2.0


def test_probe_engine_falls_through_to_models(monkeypatch) -> None:
    _patch_settings(monkeypatch, _settings(engine_command="serve"))
    # /health raises, /v1/models returns 200.
    holder = _install_client(monkeypatch, results=[RuntimeError("boom"), 200])
    assert asyncio.run(engine_runtime.probe_engine()) is True
    paths = [call[0] for call in holder["client"].calls]
    assert paths[0].endswith("/health")
    assert paths[1].endswith("/v1/models")


def test_probe_engine_5xx_then_exception_returns_false(monkeypatch) -> None:
    _patch_settings(monkeypatch, _settings(engine_command="serve"))
    # /health => 503 (>=500 ignored), /v1/models => exception -> overall False.
    _install_client(monkeypatch, results=[503, ValueError("nope")])
    assert asyncio.run(engine_runtime.probe_engine()) is False


def test_probe_engine_all_5xx_returns_false(monkeypatch) -> None:
    _patch_settings(monkeypatch, _settings(engine_command="serve"))
    _install_client(monkeypatch, results=[500, 502])
    assert asyncio.run(engine_runtime.probe_engine()) is False


# --------------------------------------------------------------------------- #
# start_engine / start_engine_if_configured
# --------------------------------------------------------------------------- #
def test_start_engine_unconfigured_sets_error(monkeypatch) -> None:
    _patch_settings(monkeypatch, _settings())
    _install_client(monkeypatch, results=[])  # probe never runs (unconfigured)
    result = asyncio.run(engine_runtime.start_engine())
    assert result["status"] == "unconfigured"
    assert engine_runtime._last_error == "BYTE_ENGINE_NOT_CONFIGURED"
    assert result["last_error"] == "BYTE_ENGINE_NOT_CONFIGURED"


def test_start_engine_probe_success_clears_error(monkeypatch) -> None:
    _patch_settings(monkeypatch, _settings(engine_command="serve"))
    # First probe (in start_engine) succeeds; engine_status probe also succeeds.
    _install_client(monkeypatch, results=[200, 200])
    engine_runtime._last_error = "STALE"
    result = asyncio.run(engine_runtime.start_engine())
    assert engine_runtime._last_error == ""
    assert result["status"] == "ready"
    assert result["ready"] is True


def test_start_engine_probe_failure_sets_native_required(monkeypatch) -> None:
    _patch_settings(monkeypatch, _settings(engine_command="serve"))
    # start_engine probe fails (all 5xx) then engine_status probe fails too.
    _install_client(monkeypatch, results=[500, 500, 500, 500])
    result = asyncio.run(engine_runtime.start_engine())
    assert engine_runtime._last_error == "BYTE_NATIVE_PROVIDER_REQUIRED"
    assert result["status"] == "stopped"
    assert result["ready"] is False


def test_start_engine_if_configured_unconfigured_returns_status(monkeypatch) -> None:
    _patch_settings(monkeypatch, _settings())
    _install_client(monkeypatch, results=[])
    result = asyncio.run(engine_runtime.start_engine_if_configured())
    assert result["status"] == "unconfigured"
    # start_engine_if_configured must NOT set the not-configured error itself.
    assert result["last_error"] == ""


def test_start_engine_if_configured_delegates_to_start(monkeypatch) -> None:
    _patch_settings(monkeypatch, _settings(engine_command="serve"))
    _install_client(monkeypatch, results=[200, 200])
    result = asyncio.run(engine_runtime.start_engine_if_configured())
    assert result["status"] == "ready"


# --------------------------------------------------------------------------- #
# engine_status
# --------------------------------------------------------------------------- #
def test_engine_status_unconfigured(monkeypatch) -> None:
    _patch_settings(monkeypatch, _settings())
    _install_client(monkeypatch, results=[])
    status = asyncio.run(engine_runtime.engine_status())
    assert status["status"] == "unconfigured"
    assert status["configured"] is False
    assert status["ready"] is False
    assert status["managed"] is False
    assert status["pid"] is None
    assert status["uptime_seconds"] == 0
    assert status["host"] == "127.0.0.1"
    assert status["port"] == 30000
    assert status["launch"]["status"] == "unconfigured"


def test_engine_status_ready(monkeypatch) -> None:
    _patch_settings(monkeypatch, _settings(engine_command="serve", engine_model_name="byte-xl"))
    _install_client(monkeypatch, results=[200])
    status = asyncio.run(engine_runtime.engine_status())
    assert status["status"] == "ready"
    assert status["ready"] is True
    assert status["launch"]["model_state"] == "configured"


def test_engine_status_stopped_when_configured_but_probe_fails(monkeypatch) -> None:
    _patch_settings(monkeypatch, _settings(engine_command="serve"))
    _install_client(monkeypatch, results=[500, 500])
    status = asyncio.run(engine_runtime.engine_status())
    assert status["status"] == "stopped"
    assert status["ready"] is False
    assert status["managed"] is False


def test_engine_status_starting_with_running_process(monkeypatch) -> None:
    _patch_settings(monkeypatch, _settings(engine_command="serve"))
    _install_client(monkeypatch, results=[500, 500])
    proc = MagicMock(spec=subprocess.Popen)
    proc.poll.return_value = None  # still running
    proc.pid = 4321
    engine_runtime._engine_process = proc
    engine_runtime._started_at = 1.0  # non-zero -> uptime computed
    status = asyncio.run(engine_runtime.engine_status())
    assert status["status"] == "starting"
    assert status["managed"] is True
    assert status["pid"] == 4321
    assert status["uptime_seconds"] >= 0


def test_engine_status_exited_process_reported_stopped(monkeypatch) -> None:
    _patch_settings(monkeypatch, _settings(engine_command="serve"))
    _install_client(monkeypatch, results=[500, 500])
    proc = MagicMock(spec=subprocess.Popen)
    proc.poll.return_value = 0  # process has exited
    engine_runtime._engine_process = proc
    status = asyncio.run(engine_runtime.engine_status())
    assert status["status"] == "stopped"
    assert status["managed"] is False
    assert status["pid"] is None


# --------------------------------------------------------------------------- #
# stop_engine
# --------------------------------------------------------------------------- #
def test_stop_engine_no_process(monkeypatch) -> None:
    _patch_settings(monkeypatch, _settings(engine_command="serve"))
    _install_client(monkeypatch, results=[500, 500])
    engine_runtime._last_error = "SOMETHING"
    result = asyncio.run(engine_runtime.stop_engine())
    assert engine_runtime._engine_process is None
    assert engine_runtime._started_at is None
    assert engine_runtime._last_error == ""
    assert result["managed"] is False


def test_stop_engine_terminates_running_process(monkeypatch) -> None:
    _patch_settings(monkeypatch, _settings())
    _install_client(monkeypatch, results=[])
    proc = MagicMock(spec=subprocess.Popen)
    proc.poll.return_value = None  # running -> terminate path
    proc.wait.return_value = 0
    engine_runtime._engine_process = proc
    engine_runtime._started_at = 5.0
    result = asyncio.run(engine_runtime.stop_engine())
    proc.terminate.assert_called_once()
    proc.wait.assert_called()  # graceful wait
    proc.kill.assert_not_called()
    assert engine_runtime._engine_process is None
    assert engine_runtime._started_at is None
    assert result["status"] == "unconfigured"


def test_stop_engine_kills_on_timeout(monkeypatch) -> None:
    _patch_settings(monkeypatch, _settings())
    _install_client(monkeypatch, results=[])
    proc = MagicMock(spec=subprocess.Popen)
    proc.poll.return_value = None

    calls: list[Any] = []

    def _wait(*args: Any) -> int:
        calls.append(args)
        if len(calls) == 1:
            # first (graceful, with timeout=5) raises -> triggers kill
            raise subprocess.TimeoutExpired(cmd="engine", timeout=5)
        return 0

    proc.wait.side_effect = _wait
    engine_runtime._engine_process = proc
    asyncio.run(engine_runtime.stop_engine())
    proc.terminate.assert_called_once()
    proc.kill.assert_called_once()
    assert proc.wait.call_count == 2  # graceful (raised) + post-kill
    assert engine_runtime._engine_process is None


def test_stop_engine_already_exited_process_not_terminated(monkeypatch) -> None:
    _patch_settings(monkeypatch, _settings())
    _install_client(monkeypatch, results=[])
    proc = MagicMock(spec=subprocess.Popen)
    proc.poll.return_value = 0  # already exited -> skip terminate branch
    engine_runtime._engine_process = proc
    asyncio.run(engine_runtime.stop_engine())
    proc.terminate.assert_not_called()
    proc.kill.assert_not_called()
    assert engine_runtime._engine_process is None
