"""Embedding transport and encoding contracts."""

from __future__ import annotations

import asyncio
import base64
import struct
from typing import Any

import byte_api.native_adapters as na
from byte_api.app import _encode_embedding, _local_embed_texts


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
