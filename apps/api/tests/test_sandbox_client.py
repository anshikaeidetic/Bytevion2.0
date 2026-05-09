from __future__ import annotations

import pytest
import httpx

from byte_sandbox import ByteSandboxClient, ByteSandboxRemoteError, ByteSandboxTimeout


@pytest.mark.asyncio
async def test_sandbox_client_normalizes_runtime_catalog_and_execution() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v2/runtimes":
            return httpx.Response(200, json=[{"language": "python", "version": "3.12.0", "aliases": ["py"]}])
        assert request.url.path == "/api/v2/execute"
        return httpx.Response(
            200,
            json={
                "language": "python",
                "version": "3.12.0",
                "run": {"stdout": "byte\n", "stderr": "", "output": "byte\n", "code": 0, "signal": None},
            },
        )

    client = ByteSandboxClient("http://byte-sandbox.local", transport=httpx.MockTransport(handler))

    runtimes = await client.runtimes()
    assert runtimes == [{"language": "python", "version": "3.12.0", "aliases": ["py"]}]

    result = await client.execute({"language": "python", "version": "3.12.0", "files": [{"content": "print('byte')"}]})
    assert result["status"] == "ok"
    assert result["run"]["stdout"] == "byte\n"


@pytest.mark.asyncio
async def test_sandbox_client_maps_timeout() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.TimeoutException("timeout", request=request)

    client = ByteSandboxClient("http://byte-sandbox.local", transport=httpx.MockTransport(handler))

    with pytest.raises(ByteSandboxTimeout):
        await client.runtimes()


@pytest.mark.asyncio
async def test_sandbox_client_maps_remote_error() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"message": "BYTE_RUNTIME_REJECTED"})

    client = ByteSandboxClient("http://byte-sandbox.local", transport=httpx.MockTransport(handler))

    with pytest.raises(ByteSandboxRemoteError) as exc:
        await client.execute({"language": "python", "version": "3.12.0", "files": [{"content": "print('byte')"}]})
    assert exc.value.status_code == 400
