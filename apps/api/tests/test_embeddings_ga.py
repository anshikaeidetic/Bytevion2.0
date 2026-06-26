"""Phase 3 embeddings GA: dimensions + encoding_format passthrough, batch cap, and the
opt-in local embedder gate. The root conftest forces the Windows Selector loop."""

from __future__ import annotations

import asyncio
import base64
import struct
from typing import Any
from uuid import uuid4

import byte_api.app as app_mod
import byte_api.native_adapters as na
from byte_api.app import _encode_embedding, _local_embed_texts, create_app
from fastapi.testclient import TestClient


def _signup(client: TestClient) -> dict[str, str]:
    suffix = uuid4().hex[:10]
    response = client.post(
        "/api/v1/auth/signup",
        json={"email": f"emb-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"Emb {suffix}"},
    )
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def _client_key(client: TestClient, headers: dict[str, str]) -> str:
    created = client.post("/api/v1/keys", headers=headers, json={"name": "emb-key"})
    assert created.status_code == 200, created.text
    return created.json()["key"]


# --------------------------------------------------------------------------- #
# encoding_format
# --------------------------------------------------------------------------- #
def test_encode_embedding_float_is_passthrough() -> None:
    vec = [0.1, 0.2, 0.3]
    assert _encode_embedding(vec, "float") == vec


def test_encode_embedding_base64_roundtrips() -> None:
    vec = [0.5, -1.25, 3.0]
    encoded = _encode_embedding(vec, "base64")
    assert isinstance(encoded, str)
    decoded = list(struct.unpack(f"<{len(vec)}f", base64.b64decode(encoded)))
    assert decoded == vec


# --------------------------------------------------------------------------- #
# dimensions passthrough at the transport
# --------------------------------------------------------------------------- #
def test_embed_forwards_dimensions(monkeypatch: Any) -> None:
    captured: dict[str, Any] = {}

    async def fake_request_json(method: str, url: str, *, headers: Any = None, payload: Any = None, timeout_seconds: float = 60.0, **_extra: Any) -> Any:
        captured["payload"] = payload
        return {"data": [{"embedding": [0.1, 0.2], "index": 0}]}

    monkeypatch.setattr(na, "_request_json", fake_request_json)
    connection = {"base_url": "https://api.openai.com/v1", "secret_key": "sk-x", "adapter_profile": "byte_compatible"}
    out = asyncio.run(na.embed(connection, "text-embedding-3-small", ["hello"], dimensions=256))
    assert out == [[0.1, 0.2]]
    assert captured["payload"]["dimensions"] == 256


def test_embed_omits_dimensions_when_absent(monkeypatch: Any) -> None:
    captured: dict[str, Any] = {}

    async def fake_request_json(method: str, url: str, *, headers: Any = None, payload: Any = None, timeout_seconds: float = 60.0, **_extra: Any) -> Any:
        captured["payload"] = payload
        return {"data": [{"embedding": [0.1], "index": 0}]}

    monkeypatch.setattr(na, "_request_json", fake_request_json)
    connection = {"base_url": "https://api.openai.com/v1", "secret_key": "sk-x", "adapter_profile": "byte_compatible"}
    asyncio.run(na.embed(connection, "m", ["hi"]))
    assert "dimensions" not in captured["payload"]


# --------------------------------------------------------------------------- #
# local embedder is opt-in (no garbage vectors without an explicit path)
# --------------------------------------------------------------------------- #
def test_local_embed_off_without_path() -> None:
    assert _local_embed_texts(["hello"], "byte-embeddings") is None


# --------------------------------------------------------------------------- #
# end-to-end handler: dimensions reach the provider, base64 comes back, batch cap
# --------------------------------------------------------------------------- #
def test_embeddings_handler_dimensions_and_base64(monkeypatch: Any) -> None:
    captured: dict[str, Any] = {}

    async def fake_resolve(session: Any, org_id: int) -> dict[str, Any]:
        return {"base_url": "https://api.openai.com/v1", "secret_key": "sk-x", "adapter_profile": "byte_compatible"}

    async def fake_embed(connection: Any, model: str, inputs: list[str], timeout_seconds: float = 60.0, *, dimensions: int | None = None) -> list[list[float]]:
        captured["dimensions"] = dimensions
        return [[0.5, -1.25, 3.0] for _ in inputs]

    monkeypatch.setattr(app_mod, "_resolve_embeddings_connection", fake_resolve)
    monkeypatch.setattr(na, "embed", fake_embed)

    with TestClient(create_app()) as client:
        headers = _signup(client)
        key = _client_key(client, headers)
        unique = uuid4().hex
        resp = client.post(
            "/v1/embeddings",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": "text-embedding-3-small", "input": [f"alpha-{unique}", f"beta-{unique}"], "dimensions": 3, "encoding_format": "base64"},
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert captured["dimensions"] == 3
        first = body["data"][0]["embedding"]
        assert isinstance(first, str)  # base64-encoded, not a float list
        assert list(struct.unpack("<3f", base64.b64decode(first))) == [0.5, -1.25, 3.0]


def test_embeddings_handler_batch_cap(monkeypatch: Any) -> None:
    monkeypatch.setenv("BYTE_EMBEDDINGS_MAX_BATCH", "2")
    import byte_api.config as config_mod

    config_mod.get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            headers = _signup(client)
            key = _client_key(client, headers)
            resp = client.post(
                "/v1/embeddings",
                headers={"Authorization": f"Bearer {key}"},
                json={"model": "byte-embeddings", "input": ["a", "b", "c"]},
            )
            assert resp.status_code == 400
            assert resp.json()["detail"] == "BYTE_EMBEDDINGS_BATCH_TOO_LARGE"
    finally:
        config_mod.get_settings.cache_clear()
