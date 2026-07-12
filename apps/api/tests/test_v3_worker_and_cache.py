from __future__ import annotations

import asyncio
import json
from typing import Any
from uuid import uuid4

import pytest
from byte_api import certification_worker, gemini_cache
from byte_api.app import create_app
from byte_api.certification_worker import (
    _certification_window,
    calibration_credential_allowed,
    calibration_credential_value,
    calibration_target_allowed,
)
from byte_api.db import SessionLocal
from byte_api.models import (
    ByteAssetReference,
    ByteCalibrationJob,
    ByteMethodCertification,
    ByteOptimizationPairedSample,
    BytePrefixSurvivalStat,
)
from byte_api.native_adapters import (
    BYTE_GENERATIVE,
    ByteNativeResult,
    _request_body,
)
from byte_api.provider_cache import (
    _reset_prefix_survival_state,
    provider_prefix_hint,
    shutdown_prefix_survival_tasks,
)
from byte_api.services import ensure_org
from fastapi.testclient import TestClient
from sqlalchemy import func, select, text


def test_prefix_survival_evidence_persists_without_prompt_content() -> None:
    with TestClient(create_app()) as client:
        async def scenario() -> None:
            async with SessionLocal() as session:
                org = await ensure_org(session)
                payload = {
                    "byte_org_id": org.id,
                    "byte_provider_account_id": org.id + 10_000,
                    "endpoint_url": "https://provider.test/v1",
                    "model_ref": "private-model-revision",
                    "native_api_surface": "chat",
                    "messages": [
                        {"role": "system", "content": "private-prefix " * 500},
                        {"role": "user", "content": "private-task"},
                    ],
                    "input_price_per_million": 1.0,
                }
                _reset_prefix_survival_state()
                provider_prefix_hint(dict(payload), cache_control="key")
                provider_prefix_hint(dict(payload), cache_control="key")
                await shutdown_prefix_survival_tasks()
                rows = list(
                    (
                        await session.execute(
                            select(BytePrefixSurvivalStat).where(
                                BytePrefixSurvivalStat.org_id == org.id,
                                BytePrefixSurvivalStat.provider_account_id
                                == org.id + 10_000,
                            )
                        )
                    ).scalars()
                )
                assert rows
                assert rows[0].observations >= 1
                assert rows[0].survivals >= 1
                raw = str(
                    (
                        await session.execute(
                            text(
                                "SELECT prefix_digest FROM byte_prefix_survival_stats WHERE id = :id"
                            ),
                            {"id": rows[0].id},
                        )
                    ).scalar_one()
                )
                assert len(raw) == 64
                assert "private-prefix" not in raw

        client.portal.call(scenario)


def _gemini_payload(org_id: int) -> dict[str, Any]:
    return {
        "byte_org_id": org_id,
        "byte_provider_account_id": "provider-account-a",
        "endpoint_url": "https://generativelanguage.googleapis.com/v1beta",
        "secret_key": "gemini-secret",
        "adapter_profile": BYTE_GENERATIVE,
        "model_ref": "gemini-2.5-pro",
        "native_api_surface": "generate",
        "messages": [
            {"role": "system", "content": "Stable Byte coding policy."},
            {"role": "user", "content": "Return 10."},
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                    },
                },
            }
        ],
        "cached_content_name": "cachedContents/byte-cache",
        "gemini_cached_system_and_tools": True,
    }


def test_gemini_cached_content_is_persisted_encrypted_and_reused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    posts: list[tuple[str, dict[str, Any]]] = []

    class Response:
        status_code = 200

        @staticmethod
        def json() -> dict[str, str]:
            return {"name": "cachedContents/byte-cache"}

    class Client:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> Client:
            return self

        async def __aexit__(self, *_args: Any) -> None:
            return None

        async def post(
            self, url: str, *, json: dict[str, Any], headers: dict[str, str]
        ) -> Response:
            _ = headers
            posts.append((url, json))
            return Response()

    monkeypatch.setattr(gemini_cache.httpx, "AsyncClient", Client)
    gemini_cache.reset_cached_content_handles()

    with TestClient(create_app()) as client:
        assert client.portal is not None

        async def scenario() -> None:
            async with SessionLocal() as session:
                org = await ensure_org(session)
                payload = _gemini_payload(org.id)
                first = await gemini_cache.ensure_cached_content(payload)
                second = await gemini_cache.ensure_cached_content(payload)
                assert first is not None and first.name == "cachedContents/byte-cache"
                assert second == first
                rows = list(
                    (
                        await session.execute(
                            select(ByteAssetReference).where(
                                ByteAssetReference.org_id == org.id,
                                ByteAssetReference.media_type
                                == gemini_cache._MEDIA_TYPE,
                            )
                        )
                    ).scalars()
                )
                assert len(rows) == 1
                assert rows[0].provider_handle_cipher == "cachedContents/byte-cache"
                raw = str(
                    (
                        await session.execute(
                            text(
                                "SELECT provider_handle_cipher FROM byte_asset_references WHERE id = :id"
                            ),
                            {"id": rows[0].id},
                        )
                    ).scalar_one()
                )
                assert "cachedContents/byte-cache" not in raw

                gemini_cache.reset_cached_content_handles()
                assert await gemini_cache.warm_cached_content_handles() == 1
                assert gemini_cache.cached_content_for_payload(payload) is not None

        client.portal.call(scenario)
    assert len(posts) == 1
    assert posts[0][0].endswith("/v1beta/cachedContents?key=gemini-secret")
    assert posts[0][1]["model"] == "models/gemini-2.5-pro"
    assert "systemInstruction" in posts[0][1]
    assert "tools" in posts[0][1]


def test_gemini_native_body_uses_cached_handle_without_repeating_cached_regions() -> None:
    body = _request_body(_gemini_payload(7))
    assert body["cachedContent"] == "cachedContents/byte-cache"
    assert "systemInstruction" not in body
    assert "tools" not in body
    assert body["contents"] == [
        {"role": "user", "parts": [{"text": "Return 10."}]}
    ]


def test_certification_credentials_and_targets_are_restricted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert calibration_credential_allowed("BYTE_CERT_OPENAI_ADMIN")
    assert not calibration_credential_allowed("OPENAI_API_KEY")
    assert not calibration_credential_allowed("BYTE_CERT_bad")
    monkeypatch.setenv(
        "BYTE_CERT_CREDENTIALS",
        json.dumps({"BYTE_CERT_OPENAI_ADMIN": "bundle-secret"}),
    )
    assert calibration_credential_value("BYTE_CERT_OPENAI_ADMIN") == "bundle-secret"
    monkeypatch.setenv("BYTE_CERT_OPENAI_ADMIN", "direct-secret")
    assert calibration_credential_value("BYTE_CERT_OPENAI_ADMIN") == "direct-secret"
    assert calibration_credential_value("OPENAI_API_KEY") == ""
    assert calibration_target_allowed("https://api.openai.com/v1")
    assert calibration_target_allowed(
        "https://us-east-1-bedrock-runtime.amazonaws.com/model"
    )
    assert not calibration_target_allowed("http://api.openai.com/v1")
    assert not calibration_target_allowed("https://127.0.0.1/v1")
    assert not calibration_target_allowed("https://attacker.example/v1")
    assert not calibration_target_allowed("https://s3.amazonaws.com/private")


def test_model_interpreted_worker_persists_two_normalized_windows_and_activates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_complete(
        payload: dict[str, Any], timeout_seconds: float
    ) -> ByteNativeResult:
        _ = timeout_seconds
        encoded = json.dumps(payload.get("messages") or [], sort_keys=True)
        transformed = "Byte exact" in encoded
        await asyncio.sleep(0.006 if not transformed else 0)
        return ByteNativeResult(
            content="10",
            usage={
                "prompt_tokens": 700 if transformed else 1_400,
                "completion_tokens": 1,
            },
            model=str(payload.get("model_ref") or "model-a"),
            finish_reason="stop",
        )

    monkeypatch.setattr(certification_worker, "native_complete", fake_complete)

    with TestClient(create_app()) as client:
        assert client.portal is not None

        async def scenario() -> None:
            async with SessionLocal() as session:
                org = await ensure_org(session)
                suffix = uuid4().hex[:8]
                job = ByteCalibrationJob(
                    id=str(uuid4()),
                    org_id=org.id,
                    state="running",
                    method_id="byte_causal_context",
                    provider_family="openai_compatible",
                    model_revision=f"model-{suffix}",
                    native_surface="chat",
                    capability_signature=f"cap-{suffix}",
                    dimensions_json="{}",
                    customer_funded=True,
                )
                session.add(job)
                await session.commit()
                dimensions = {
                    "endpoint_url": "https://api.openai.com/v1",
                    "adapter_profile": "byte_compatible",
                    "model_revision": job.model_revision,
                    "native_surface": "chat",
                    "modality": "text",
                    "context_regime": "coding:long",
                    "input_price_per_million": 10.0,
                    "output_price_per_million": 0.0,
                    "samples_per_window": 30,
                }
                await _certification_window(session, job, dimensions, "secret")
                certification = (
                    await session.execute(
                        select(ByteMethodCertification).where(
                            ByteMethodCertification.model_revision
                            == job.model_revision,
                            ByteMethodCertification.method_id
                            == "byte_causal_context",
                        )
                    )
                ).scalar_one()
                assert certification.activation_state == "observing"
                assert certification.consecutive_passing_windows == 1
                await _certification_window(session, job, dimensions, "secret")
                await session.flush()
                await session.refresh(certification)
                assert certification.activation_state == "active", (
                    certification.last_failure_reason,
                    certification.evidence_json,
                )
                assert certification.consecutive_passing_windows == 2
                assert certification.cost_reduction_lcb_pct > 0
                evidence = json.loads(certification.evidence_json)
                assert evidence["raw_content_retained"] is False
                assert "C:\\repo\\src\\state.py" not in certification.evidence_json
                sample_count = int(
                    (
                        await session.execute(
                            select(func.count())
                            .select_from(ByteOptimizationPairedSample)
                            .where(
                                ByteOptimizationPairedSample.certification_id
                                == certification.id
                            )
                        )
                    ).scalar_one()
                )
                assert sample_count == 60
                rows = list(
                    (
                        await session.execute(
                            select(ByteOptimizationPairedSample).where(
                                ByteOptimizationPairedSample.certification_id
                                == certification.id
                            )
                        )
                    ).scalars()
                )
                assert all(row.gate_cell_id is None for row in rows)
                assert all(row.measurement_basis == "paired_certified" for row in rows)
                assert {row.randomized_order for row in rows} <= {
                    "direct_first",
                    "byte_first",
                }

        client.portal.call(scenario)
