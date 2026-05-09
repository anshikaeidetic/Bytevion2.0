from __future__ import annotations

import asyncio
import subprocess
import time
from typing import Any

import httpx


from .config import get_settings


_engine_process: subprocess.Popen[bytes] | None = None
_started_at: float | None = None
_last_error = ""


def engine_base_url() -> str:
    settings = get_settings()
    return f"http://{settings.engine_host}:{settings.engine_port}"


def engine_v1_url() -> str:
    return f"{engine_base_url()}/v1"


def engine_configured() -> bool:
    settings = get_settings()
    return bool(settings.engine_command or settings.engine_model_path or settings.engine_quant_artifact)


def engine_alias() -> str:
    settings = get_settings()
    value = settings.engine_auto_alias
    if value.lower() in {"", "0", "false", "off", "none"}:
        return ""
    return value


def engine_model_ref() -> str:
    settings = get_settings()
    return settings.engine_model_name or engine_alias() or "byte-default"


def _auth_headers() -> dict[str, str]:
    key = get_settings().engine_api_key
    return {"Authorization": f"Bearer {key}"} if key else {}


def _launch_plan() -> dict[str, Any]:
    settings = get_settings()
    configured = engine_configured()
    return {
        "status": "ready" if configured else "unconfigured",
        "configured": configured,
        "ready": configured,
        "plan_kind": "native_provider_endpoint",
        "alias": engine_alias(),
        "model_state": "configured" if settings.engine_model_name else "not_configured",
        "base_url_state": "configured" if settings.engine_command else "provider",
        "params": {},
        "fingerprint": "",
    }


async def probe_engine() -> bool:
    if not engine_configured():
        return False
    settings = get_settings()
    headers = _auth_headers()
    async with httpx.AsyncClient(timeout=settings.engine_probe_timeout_seconds) as client:
        for path in ("/health", "/v1/models"):
            try:
                response = await client.get(f"{engine_base_url()}{path}", headers=headers)
            except Exception:
                continue
            if response.status_code < 500:
                return True
    return False


async def start_engine_if_configured() -> dict[str, Any]:
    if not engine_configured():
        return await engine_status()
    return await start_engine()


async def start_engine() -> dict[str, Any]:
    global _last_error
    if not engine_configured():
        _last_error = "BYTE_ENGINE_NOT_CONFIGURED"
        return await engine_status()
    if await probe_engine():
        _last_error = ""
        return await engine_status()
    _last_error = "BYTE_NATIVE_PROVIDER_REQUIRED"
    return await engine_status()


async def _wait_until_ready() -> dict[str, Any]:
    global _last_error
    deadline = time.monotonic() + get_settings().engine_start_timeout_seconds
    while time.monotonic() < deadline:
        if _engine_process and _engine_process.poll() is not None:
            _last_error = "BYTE_ENGINE_EXITED"
            return await engine_status()
        if await probe_engine():
            _last_error = ""
            return await engine_status()
        await asyncio.sleep(0.5)
    _last_error = "BYTE_ENGINE_READY_TIMEOUT"
    return await engine_status()


async def stop_engine() -> dict[str, Any]:
    global _engine_process, _started_at, _last_error
    if _engine_process and _engine_process.poll() is None:
        _engine_process.terminate()
        try:
            await asyncio.to_thread(_engine_process.wait, 5)
        except subprocess.TimeoutExpired:
            _engine_process.kill()
            await asyncio.to_thread(_engine_process.wait)
    _engine_process = None
    _started_at = None
    _last_error = ""
    return await engine_status()


async def engine_status() -> dict[str, Any]:
    settings = get_settings()
    configured = engine_configured()
    process_running = bool(_engine_process and _engine_process.poll() is None)
    ready = await probe_engine() if configured else False
    if not configured:
        status = "unconfigured"
    elif ready:
        status = "ready"
    elif process_running:
        status = "starting"
    else:
        status = "stopped"
    uptime = int(time.monotonic() - _started_at) if _started_at else 0
    launch = _launch_plan()
    return {
        "status": status,
        "configured": configured,
        "ready": ready,
        "host": settings.engine_host,
        "port": settings.engine_port,
        "alias": engine_alias(),
        "uptime_seconds": uptime,
        "pid": _engine_process.pid if process_running and _engine_process else None,
        "managed": process_running,
        "last_error": _last_error,
        "launch": launch,
    }
