from __future__ import annotations

import asyncio
from typing import Any

import httpx


class ByteSandboxError(Exception):
    code = "BYTE_SANDBOX_ERROR"


class ByteSandboxUnavailable(ByteSandboxError):
    code = "BYTE_SANDBOX_UNAVAILABLE"


class ByteSandboxTimeout(ByteSandboxError):
    code = "BYTE_SANDBOX_TIMEOUT"


class ByteSandboxRemoteError(ByteSandboxError):
    code = "BYTE_SANDBOX_REMOTE_ERROR"

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


def normalize_stage(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    stdout = str(value.get("stdout") or "")
    stderr = str(value.get("stderr") or "")
    output = str(value.get("output") if value.get("output") is not None else stdout + stderr)
    return {
        "stdout": stdout,
        "stderr": stderr,
        "output": output,
        "code": value.get("code"),
        "signal": value.get("signal"),
        "message": value.get("message"),
        "status": value.get("status"),
        "cpu_time": int(value.get("cpu_time") or 0),
        "wall_time": int(value.get("wall_time") or 0),
        "memory": int(value.get("memory") or 0),
    }


def _stage_failed(stage: Any) -> bool:
    if not isinstance(stage, dict):
        return False
    if stage.get("code") not in (None, 0):
        return True
    if stage.get("signal"):
        return True
    status = str(stage.get("status") or "").lower()
    return status in {"error", "failed", "failure", "timeout", "killed", "compile_error", "runtime_error"}


class ByteSandboxClient:
    def __init__(self, base_url: str, timeout_seconds: float = 15.0, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.transport = transport

    @property
    def configured(self) -> bool:
        return bool(self.base_url)

    async def runtimes(self) -> list[dict[str, Any]]:
        if not self.configured:
            return []
        data = await self._request("GET", "/api/v2/runtimes")
        if not isinstance(data, list):
            raise ByteSandboxUnavailable("BYTE_SANDBOX_RUNTIME_SHAPE_INVALID")
        runtimes: list[dict[str, Any]] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            language = str(item.get("language") or "").strip()
            version = str(item.get("version") or "").strip()
            aliases = item.get("aliases") if isinstance(item.get("aliases"), list) else []
            if language and version:
                runtimes.append({"language": language, "version": version, "aliases": [str(alias) for alias in aliases]})
        return runtimes

    async def execute(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.configured:
            raise ByteSandboxUnavailable("BYTE_SANDBOX_UNCONFIGURED")
        data = await self._request("POST", "/api/v2/execute", json=payload)
        if not isinstance(data, dict):
            raise ByteSandboxUnavailable("BYTE_SANDBOX_EXECUTE_SHAPE_INVALID")
        result = {
            "language": str(data.get("language") or payload.get("language") or ""),
            "version": str(data.get("version") or payload.get("version") or ""),
            "run": normalize_stage(data.get("run")),
            "compile": normalize_stage(data.get("compile")),
        }
        run_stage = result["run"] or {}
        compile_stage = result["compile"] or {}
        result["status"] = "error" if _stage_failed(compile_stage) or _stage_failed(run_stage) else "ok"
        return result

    async def _request(self, method: str, path: str, json: dict[str, Any] | None = None) -> Any:
        timeout = httpx.Timeout(self.timeout_seconds)
        try:
            async with httpx.AsyncClient(timeout=timeout, transport=self.transport) as client:
                response = await client.request(method, f"{self.base_url}{path}", json=json)
        except (httpx.TimeoutException, asyncio.TimeoutError) as exc:
            raise ByteSandboxTimeout("BYTE_SANDBOX_TIMEOUT") from exc
        except httpx.HTTPError as exc:
            raise ByteSandboxUnavailable("BYTE_SANDBOX_UNAVAILABLE") from exc
        if response.status_code >= 400:
            message = "BYTE_SANDBOX_REMOTE_ERROR"
            try:
                data = response.json()
                if isinstance(data, dict) and data.get("message"):
                    message = str(data["message"])
            except ValueError:
                if response.text:
                    message = response.text[:160]
            raise ByteSandboxRemoteError(response.status_code, message)
        try:
            return response.json()
        except ValueError as exc:
            raise ByteSandboxUnavailable("BYTE_SANDBOX_RESPONSE_INVALID") from exc
