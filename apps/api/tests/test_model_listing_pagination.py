"""Provider model listings follow pagination, so the org's catalog is COMPLETE.

A single un-cursored GET returned only the first page (Anthropic defaults to 20 models,
Google to 50) - connected orgs silently saw a truncated model list.
"""

from __future__ import annotations

import asyncio
from typing import Any

import byte_api.native_adapters as na
from byte_api.native_adapters import BYTE_COMPATIBLE, BYTE_GENERATIVE, BYTE_MESSAGES


def _run_list(monkeypatch: Any, pages: list[dict[str, Any]], profile: str) -> tuple[Any, list[str]]:
    urls: list[str] = []
    queue = list(pages)

    async def fake_request_json(method: str, url: str, **kwargs: Any) -> dict[str, Any]:
        urls.append(url)
        return queue.pop(0)

    monkeypatch.setattr(na, "_request_json", fake_request_json)
    result = asyncio.run(na.list_models("https://host/v1", "sk-test", profile))
    return result, urls


def test_anthropic_cursor_pagination_merges_all_pages(monkeypatch: Any) -> None:
    pages = [
        {"data": [{"id": f"claude-{i}"} for i in range(20)], "has_more": True, "last_id": "claude-19"},
        {"data": [{"id": f"claude-{i}"} for i in range(20, 33)], "has_more": False},
    ]
    result, urls = _run_list(monkeypatch, pages, BYTE_MESSAGES)
    assert len(result.payload["data"]) == 33
    assert len(urls) == 2
    assert "limit=1000" in urls[0]
    assert "after_id=claude-19" in urls[1]


def test_google_page_token_pagination(monkeypatch: Any) -> None:
    pages = [
        {"models": [{"name": f"models/gemini-{i}"} for i in range(50)], "nextPageToken": "tok-2"},
        {"models": [{"name": f"models/gemini-{i}"} for i in range(50, 61)]},
    ]
    result, urls = _run_list(monkeypatch, pages, BYTE_GENERATIVE)
    assert len(result.payload["models"]) == 61
    assert "pageSize=1000" in urls[0]
    assert "pageToken=tok-2" in urls[1]


def test_single_page_listing_makes_one_request(monkeypatch: Any) -> None:
    result, urls = _run_list(monkeypatch, [{"data": [{"id": "m1"}]}], BYTE_COMPATIBLE)
    assert result.payload == {"data": [{"id": "m1"}]}
    assert len(urls) == 1


def test_page_failure_keeps_fetched_models(monkeypatch: Any) -> None:
    calls = {"n": 0}

    async def flaky(method: str, url: str, **kwargs: Any) -> dict[str, Any]:
        calls["n"] += 1
        if calls["n"] == 1:
            return {"data": [{"id": "m1"}, {"id": "m2"}], "has_more": True, "last_id": "m2"}
        raise na.ByteNativeError("BYTE_NATIVE_REQUEST_FAILED")

    monkeypatch.setattr(na, "_request_json", flaky)
    result = asyncio.run(na.list_models("https://host/v1", "sk-test", BYTE_MESSAGES))
    assert [item["id"] for item in result.payload["data"]] == ["m1", "m2"]
