from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import httpx

from .native_adapters import (
    BYTE_COMPATIBLE,
    BYTE_MESSAGES,
    ByteNativeError,
    normalize_adapter_profile,
    provider_request_body,
)


@dataclass(slots=True)
class BatchSubmission:
    provider_batch_id: str
    provider: str
    request_count: int
    custom_ids: list[str] = field(default_factory=list)
    status: str = "submitted"
    error: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"provider_batch_id": self.provider_batch_id, "provider": self.provider, "request_count": self.request_count, "status": self.status, "error": self.error}


@dataclass(slots=True)
class BatchResult:
    custom_id: str
    content: str = ""
    usage: dict[str, Any] = field(default_factory=dict)
    finish_reason: str = ""
    error: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"custom_id": self.custom_id, "content": self.content, "usage": self.usage, "finish_reason": self.finish_reason, "error": self.error}


def _openai_headers(secret_key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {secret_key}", "Content-Type": "application/json"}


def _anthropic_headers(secret_key: str) -> dict[str, str]:
    return {"x-api-key": secret_key, "anthropic-version": "2023-06-01", "content-type": "application/json"}


def _build_openai_jsonl(requests: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for item in requests:
        custom_id = str(item.get("custom_id") or uuid.uuid4().hex[:16])
        body = provider_request_body(item)
        body["model"] = str(item.get("model_ref") or body.get("model") or "")
        lines.append(json.dumps({"custom_id": custom_id, "method": "POST", "url": "/v1/chat/completions", "body": body}, sort_keys=True))
    return "\n".join(lines)


def _build_anthropic_requests(requests: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in requests:
        custom_id = str(item.get("custom_id") or uuid.uuid4().hex[:16])
        body = provider_request_body(item)
        body["model"] = str(item.get("model_ref") or body.get("model") or "")
        out.append({"custom_id": custom_id, "params": body})
    return out


async def submit_openai_batch(base_url: str, secret_key: str, requests: list[dict[str, Any]], *, completion_window: str = "24h") -> BatchSubmission:
    custom_ids = [str(r.get("custom_id") or uuid.uuid4().hex[:16]) for r in requests]
    jsonl = _build_openai_jsonl(requests)
    root = base_url.rstrip("/")
    headers = _openai_headers(secret_key)
    timeout = httpx.Timeout(30.0, connect=10.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        upload = await client.post(f"{root}/files", headers={k: v for k, v in headers.items() if k != "Content-Type"}, files={"file": ("batch.jsonl", jsonl.encode(), "application/jsonl")}, data={"purpose": "batch"})
        if upload.status_code >= 400:
            return BatchSubmission("", "openai", len(requests), custom_ids, "failed", f"file upload {upload.status_code}")
        file_id = upload.json().get("id", "")
        batch_resp = await client.post(f"{root}/batches", headers=headers, json={"input_file_id": file_id, "endpoint": "/v1/chat/completions", "completion_window": completion_window})
        if batch_resp.status_code >= 400:
            return BatchSubmission("", "openai", len(requests), custom_ids, "failed", f"batch create {batch_resp.status_code}")
        batch_id = batch_resp.json().get("id", "")
    return BatchSubmission(batch_id, "openai", len(requests), custom_ids)


async def submit_anthropic_batch(base_url: str, secret_key: str, requests: list[dict[str, Any]]) -> BatchSubmission:
    custom_ids = [str(r.get("custom_id") or uuid.uuid4().hex[:16]) for r in requests]
    batch_requests = _build_anthropic_requests(requests)
    root = base_url.rstrip("/")
    headers = _anthropic_headers(secret_key)
    timeout = httpx.Timeout(30.0, connect=10.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(f"{root}/messages/batches", headers=headers, json={"requests": batch_requests})
        if resp.status_code >= 400:
            return BatchSubmission("", "anthropic", len(requests), custom_ids, "failed", f"batch create {resp.status_code}")
        batch_id = resp.json().get("id", "")
    return BatchSubmission(batch_id, "anthropic", len(requests), custom_ids)


async def poll_openai_batch(base_url: str, secret_key: str, batch_id: str) -> tuple[str, list[BatchResult]]:
    root = base_url.rstrip("/")
    headers = _openai_headers(secret_key)
    timeout = httpx.Timeout(30.0, connect=10.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.get(f"{root}/batches/{batch_id}", headers=headers)
        if resp.status_code >= 400:
            return "error", []
        data = resp.json()
        status = str(data.get("status") or "in_progress")
        if status not in {"completed", "failed", "expired", "cancelled"}:
            return status, []
        output_file_id = data.get("output_file_id")
        if not output_file_id:
            return status, []
        file_resp = await client.get(f"{root}/files/{output_file_id}/content", headers=headers)
        if file_resp.status_code >= 400:
            return status, []
        file_text = file_resp.text
    results: list[BatchResult] = []
    for line in file_text.strip().splitlines():
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, TypeError):
            continue
        custom_id = str(row.get("custom_id") or "")
        response_body = row.get("response", {}).get("body", {})
        choices = response_body.get("choices") or []
        content = str(choices[0].get("message", {}).get("content", "")) if choices else ""
        finish = str(choices[0].get("finish_reason", "")) if choices else ""
        usage = response_body.get("usage") or {}
        error = str(row.get("error", {}).get("message", "")) if row.get("error") else ""
        results.append(BatchResult(custom_id, content, dict(usage), finish, error))
    return status, results


async def poll_anthropic_batch(base_url: str, secret_key: str, batch_id: str) -> tuple[str, list[BatchResult]]:
    root = base_url.rstrip("/")
    headers = _anthropic_headers(secret_key)
    timeout = httpx.Timeout(30.0, connect=10.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.get(f"{root}/messages/batches/{batch_id}", headers=headers)
        if resp.status_code >= 400:
            return "error", []
        data = resp.json()
        status = str(data.get("processing_status") or "in_progress")
        if status != "ended":
            return status, []
        results_resp = await client.get(f"{root}/messages/batches/{batch_id}/results", headers=headers)
        if results_resp.status_code >= 400:
            return status, []
        results_text = results_resp.text
    results: list[BatchResult] = []
    for line in results_text.strip().splitlines():
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, TypeError):
            continue
        custom_id = str(row.get("custom_id") or "")
        result_data = row.get("result", {})
        msg = result_data.get("message", {})
        content_blocks = msg.get("content") or []
        content = "".join(str(b.get("text", "")) for b in content_blocks if isinstance(b, dict))
        finish = str(msg.get("stop_reason") or "")
        usage = msg.get("usage") or {}
        error = str(result_data.get("error", {}).get("message", "")) if result_data.get("error") else ""
        results.append(BatchResult(custom_id, content, {"input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens")}, finish, error))
    return status, results


def detect_batch_provider(adapter_profile: str) -> str:
    profile = normalize_adapter_profile(adapter_profile)
    return "anthropic" if profile == BYTE_MESSAGES else "openai"


async def submit_provider_batch(base_url: str, secret_key: str, adapter_profile: str, requests: list[dict[str, Any]], *, completion_window: str = "24h") -> BatchSubmission:
    provider = detect_batch_provider(adapter_profile)
    if provider == "anthropic":
        return await submit_anthropic_batch(base_url, secret_key, requests)
    return await submit_openai_batch(base_url, secret_key, requests, completion_window=completion_window)


async def poll_provider_batch(base_url: str, secret_key: str, adapter_profile: str, batch_id: str) -> tuple[str, list[BatchResult]]:
    provider = detect_batch_provider(adapter_profile)
    if provider == "anthropic":
        return await poll_anthropic_batch(base_url, secret_key, batch_id)
    return await poll_openai_batch(base_url, secret_key, batch_id)
