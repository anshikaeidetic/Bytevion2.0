from __future__ import annotations

import asyncio
import json
import sys
from types import SimpleNamespace
from uuid import uuid4

import byte_worker
import pytest
from byte_api import byte_recorder, certification_worker, workload_classification
from byte_api.app import create_app
from byte_api.byte_recorder import RunRecorder
from byte_api.config import get_settings
from byte_api.db import SessionLocal
from byte_api.models import (
    ByteCalibrationJob,
    ByteEndpointCompatibility,
    ByteRunBundle,
    Organization,
)
from byte_api.native_adapters import ByteNativeDelta, ByteNativeResult
from fastapi.testclient import TestClient
from sqlalchemy import select


def test_workload_classification_covers_surfaces_modalities_and_context_buckets() -> None:
    message = SimpleNamespace(role="user", content="compile code with tests", tool_calls=None)
    request = SimpleNamespace(
        messages=[message],
        metadata={},
        tools=[],
        response_format=None,
    )
    assert workload_classification.classify_workload(
        request, api_surface="chat"
    ) == ("coding", "text")
    request.messages = [SimpleNamespace(role="user", content="calculate average", tool_calls=None)]
    assert workload_classification.classify_workload(request, api_surface="chat")[0] == "numeric"
    request.messages = [SimpleNamespace(role="user", content="cite sources", tool_calls=None)]
    assert workload_classification.classify_workload(request, api_surface="chat")[0] == "rag"
    request.response_format = {"type": "json_object"}
    assert workload_classification.classify_workload(request, api_surface="chat")[0] == "rag"
    request.metadata = {}
    request.messages = [SimpleNamespace(role="user", content="plain", tool_calls=None)]
    request.response_format = {"type": "json_object"}
    assert workload_classification.classify_workload(request, api_surface="chat")[0] == "structured_output"
    request.response_format = None
    request.messages = [SimpleNamespace(role="tool", content="failed", tool_calls=None)]
    assert workload_classification.classify_workload(request, api_surface="chat")[0] == "agent_tools"
    request.messages = [
        SimpleNamespace(
            role="user",
            content="inspect",
            tool_calls=None,
            _byte_images=[{"url": "https://example.test/image.png"}],
        )
    ]
    assert workload_classification.classify_workload(request, api_surface="chat") == (
        "image_understanding",
        "image",
    )
    request.metadata = {"byte_audio": True}
    assert workload_classification.classify_workload(request, api_surface="chat")[1] == "audio"
    request.metadata = {"byte_video_frames": [1]}
    assert workload_classification.classify_workload(request, api_surface="chat")[1] == "video"
    assert workload_classification.classify_workload(request, api_surface="embeddings") == (
        "embeddings",
        "text",
    )
    assert workload_classification.has_tool_history([{"tool_calls": [{}]}])
    assert not workload_classification.has_tool_history([{"role": "user"}])

    surfaces = {
        "byte_embeddings": "embeddings",
        "byte_responses": "responses",
        "byte_messages": "messages",
        "byte_batch": "batch",
        "byte_completion": "completions",
        "byte_compatible": "chat",
    }
    assert {
        value: workload_classification.canonical_api_surface(value)
        for value in surfaces
    } == surfaces
    assert [
        workload_classification.context_size_bucket(value)
        for value in (0, 2_048, 8_192, 32_768, 131_072)
    ] == [
        "context_lt2k",
        "context_2k_8k",
        "context_8k_32k",
        "context_32k_128k",
        "context_gte128k",
    ]


def test_run_recorder_lifecycle_persistence_and_retention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = get_settings()
    monkeypatch.setattr(settings, "run_recorder_enabled", True)
    monkeypatch.setattr(settings, "run_recorder_retention_bundles", 1)

    recorder = RunRecorder(org_id=1, session_id="session-a", label="run-a")
    recorder.record_delta("ignored")
    recorder.set_turn_output(
        request_id=1,
        response_text="ignored",
        tool_calls=[],
        finish_reason="stop",
        cost_usd=0,
        latency_ms=0,
    )
    recorder.record_tool_result(name="ignored", arguments={}, result="ignored")
    recorder.begin_turn({"model": "model-a"})
    recorder.record_delta("a")
    recorder.record_delta("b")
    recorder.set_turn_output(
        request_id=10,
        response_text="ab",
        tool_calls=[{"function": {"name": "shell"}}],
        finish_reason="tool_use",
        cost_usd=0.25,
        latency_ms=12,
    )
    recorder.record_tool_result(
        name="shell",
        arguments={"command": "exit 1"},
        result="failed",
        ok=False,
    )
    recorder.begin_turn({"model": "model-a"})
    recorder.set_turn_output(
        request_id=10,
        response_text="duplicate",
        tool_calls=[],
        finish_reason="stop",
        cost_usd=1,
        latency_ms=1,
    )
    recorder.finalize()
    recorder.finalize()
    assert recorder.turn_count == 1
    assert recorder.turns[0].deltas.ordered()[0]["text"] == "a"
    recorder.begin_turn({"model": "drop"})
    recorder.abandon_turn()
    assert recorder.turn_count == 1

    async def scenario() -> None:
        async with SessionLocal() as session:
            organization = Organization(
                name=f"Recorder {uuid4().hex[:8]}",
                slug=f"recorder-{uuid4().hex[:8]}",
                raw_content_retention=True,
            )
            session.add(organization)
            await session.commit()
            await session.refresh(organization)
            assert await byte_recorder.recorder_enabled_for_org(
                session, organization.id
            )
            assert not await byte_recorder.recorder_enabled_for_org(session, 0)

            active = await byte_recorder.open_session_recorder(
                session,
                organization.id,
                session_id="active",
                label="active",
            )
            assert active is not None
            assert byte_recorder.active_recorder() is active
            assert (
                await byte_recorder.open_session_recorder(session, organization.id)
                is None
            )
            byte_recorder.close_active_recorder()
            assert byte_recorder.active_recorder() is None
            assert await byte_recorder.persist_bundle(session, active) is None

            first = RunRecorder(
                org_id=organization.id,
                session_id="first",
                label="first",
            )
            first.begin_turn({"model": "model-a"})
            first.set_turn_output(
                request_id=101,
                response_text="first",
                tool_calls=[],
                finish_reason="stop",
                cost_usd=0.1,
                latency_ms=5,
            )
            first.finalize()
            await byte_recorder.persist_bundle(session, first)

            second = RunRecorder(
                org_id=organization.id,
                session_id="second",
                label="second",
            )
            second.begin_turn({"model": "model-b"})
            second.set_turn_output(
                request_id=102,
                response_text="second",
                tool_calls=[{"function": {"name": "read_file"}}],
                finish_reason="stop",
                cost_usd=0.2,
                latency_ms=6,
            )
            second.record_tool_result(
                name="read_file",
                arguments={"path": "a"},
                result="body",
            )
            second.finalize()
            await byte_recorder.persist_bundle(session, second)

            bundles = await byte_recorder.list_bundles(session, organization.id)
            assert len(bundles) == 1
            assert bundles[0]["bundle_id"] == second.bundle_id
            assert bundles[0]["turns"][0]["has_tool_results"] is True
            assert (
                await byte_recorder.get_bundle(
                    session, organization.id, second.bundle_id
                )
            )["total_cost_usd"] == 0.2
            with pytest.raises(LookupError, match="BYTE_RUN_BUNDLE_NOT_FOUND"):
                await byte_recorder.get_bundle(session, organization.id, "missing")
            rows = list((await session.execute(select(ByteRunBundle))).scalars())
            assert len(rows) == 1

    with TestClient(create_app()) as client:
        assert client.portal is not None
        client.portal.call(scenario)
    assert byte_recorder._decrypt_json_for_summary("") == {}
    assert byte_recorder._decrypt_json_for_summary("not-json") == {}
    assert byte_recorder._decrypt_json_for_summary("[]") == {}
    assert byte_recorder._coerce_dict_list("not-json") == []
    assert byte_recorder._coerce_dict_list('{"not":"a-list"}') == []


def test_certification_helpers_lanes_and_compatibility_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert certification_worker._json("bad", {"fallback": True}) == {
        "fallback": True
    }
    assert certification_worker._usage_count(
        {"prompt_tokens": "bad", "input_tokens": 4},
        "prompt_tokens",
        "input_tokens",
    ) == 4
    assert certification_worker._cost(
        {"prompt_tokens": 10, "completion_tokens": 2, "cached_tokens": 4},
        {
            "input_price_per_million": 2,
            "output_price_per_million": 4,
            "cache_read_price_ratio": 0.5,
        },
    ) > 0
    assert certification_worker._request(
        {
            "corpus": [
                {"model": "m", "messages": [{"role": "user", "content": "x"}]}
            ]
        },
        0,
    ).model == "m"
    assert certification_worker._request(
        {"model_revision": "m"}, 0, "byte_tool_graph"
    ).tools
    assert len(
        certification_worker._request(
            {"model_revision": "m"}, 0, "byte_verbatim_rail"
        ).messages
    ) == 2

    async def fake_complete(
        payload: dict[str, object], timeout_seconds: float
    ) -> ByteNativeResult:
        _ = (payload, timeout_seconds)
        return ByteNativeResult(
            content="10",
            usage={"prompt_tokens": 10, "completion_tokens": 1},
        )

    async def fake_stream(payload: dict[str, object], timeout_seconds: float):
        _ = (payload, timeout_seconds)
        yield ByteNativeDelta(delta="1", usage={"prompt_tokens": 10})
        yield ByteNativeDelta(delta="0", usage={"completion_tokens": 1})

    monkeypatch.setattr(certification_worker, "native_complete", fake_complete)
    monkeypatch.setattr(certification_worker, "native_stream", fake_stream)

    async def scenario() -> None:
        direct = await certification_worker._run_lane({}, 1, stream=False)
        streamed = await certification_worker._run_lane({}, 1, stream=True)
        assert direct.content == streamed.content == "10"
        measurement = certification_worker._measurement(
            direct,
            streamed,
            dimensions={
                "input_price_per_million": 2,
                "output_price_per_million": 4,
                "direct_payload": {"messages": [{"role": "user", "content": "x"}]},
                "byte_payload": {"messages": [{"role": "user", "content": "x"}]},
            },
            endpoint_match=True,
            quality_passed=True,
        )
        assert measurement.endpoint_identity_match

        async with SessionLocal() as session:
            job = ByteCalibrationJob(
                id=str(uuid4()),
                org_id=None,
                method_id="byte_cache_lattice",
                provider_family="openai",
                model_revision="gpt-5.4",
                native_surface="chat",
                capability_signature="capability-a",
                state="running",
            )
            dimensions = {
                "endpoint_url": "https://api.openai.com/v1",
                "adapter_profile": "byte_compatible",
                "model_revision": "gpt-5.4",
                "native_surface": "chat",
                "endpoint_fingerprint": "endpoint-a",
                "corpus": [
                    {
                        "model": "gpt-5.4",
                        "messages": [
                            {"role": "system", "content": "stable " * 1200},
                            {"role": "user", "content": "continue"},
                        ],
                    }
                ],
            }
            await certification_worker._compatibility_probe(
                session, job, dimensions, "secret"
            )
            await session.commit()
            compatibility = (
                await session.execute(select(ByteEndpointCompatibility))
            ).scalar_one()
            assert compatibility.status == "compatible"
            assert json.loads(compatibility.probe_result_json)[
                "endpoint_identity_match"
            ]

    with TestClient(create_app()) as client:
        assert client.portal is not None
        client.portal.call(scenario)


def test_certification_job_processing_and_worker_states(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("BYTE_CERT_TEST", "worker-secret")
    calls: list[str] = []

    async def fake_probe(*args: object, **kwargs: object) -> None:
        _ = (args, kwargs)
        calls.append("probe")

    async def fake_window(*args: object, **kwargs: object) -> None:
        _ = (args, kwargs)
        calls.append("window")

    monkeypatch.setattr(certification_worker, "_compatibility_probe", fake_probe)
    monkeypatch.setattr(certification_worker, "_certification_window", fake_window)

    def job(method_id: str, *, dimensions: object | None = None) -> ByteCalibrationJob:
        return ByteCalibrationJob(
            id=str(uuid4()),
            org_id=None,
            state="queued",
            method_id=method_id,
            provider_family="openai",
            model_revision="model-a",
            native_surface="chat",
            capability_signature="cap",
            dimensions_json=json.dumps(
                dimensions
                if dimensions is not None
                else {"endpoint_url": "https://api.openai.com/v1"}
            ),
            credential_env_name="BYTE_CERT_TEST",
            max_attempts=1,
        )

    async def scenario() -> None:
        async with SessionLocal() as session:
            await certification_worker.process_calibration_job(
                session, job("byte_cache_lattice")
            )
            await certification_worker.process_calibration_job(
                session, job("byte_causal_context")
            )
            with pytest.raises(RuntimeError, match="invalid_calibration_dimensions"):
                await certification_worker.process_calibration_job(
                    session, job("byte_causal_context", dimensions=[])
                )
            bad_credential = job("byte_causal_context")
            bad_credential.credential_env_name = "PROVIDER_KEY"
            with pytest.raises(RuntimeError, match="worker_credential_name_rejected"):
                await certification_worker.process_calibration_job(
                    session, bad_credential
                )
            bad_target = job(
                "byte_causal_context",
                dimensions={"endpoint_url": "https://attacker.example/v1"},
            )
            with pytest.raises(RuntimeError, match="worker_endpoint_rejected"):
                await certification_worker.process_calibration_job(session, bad_target)

            success = job("byte_causal_context")
            session.add(success)
            await session.commit()
            assert await certification_worker.run_worker_once(session)
            await session.refresh(success)
            assert success.state == "completed"

            failed = job("byte_causal_context")
            session.add(failed)
            await session.commit()

            async def fail_process(*args: object, **kwargs: object) -> None:
                _ = (args, kwargs)
                raise RuntimeError("probe failed")

            monkeypatch.setattr(
                certification_worker, "process_calibration_job", fail_process
            )
            assert await certification_worker.run_worker_once(session)
            await session.refresh(failed)
            assert failed.state == "failed"
            assert failed.last_error == "probe failed"
            assert not await certification_worker.run_worker_once(session)

    with TestClient(create_app()) as client:
        assert client.portal is not None
        client.portal.call(scenario)
    assert calls == ["probe", "window", "window"]

    class EmptySession:
        async def __aenter__(self) -> object:
            return object()

        async def __aexit__(self, *args: object) -> None:
            _ = args

    async def never_processed(session: object) -> bool:
        _ = session
        return False

    async def stop_sleep(delay: float) -> None:
        assert delay >= 0.25
        raise asyncio.CancelledError

    monkeypatch.setattr(certification_worker, "run_worker_once", never_processed)
    monkeypatch.setattr(certification_worker.asyncio, "sleep", stop_sleep)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(
            certification_worker.run_worker_forever(
                lambda: EmptySession(), poll_seconds=0
            )
        )


def test_worker_entrypoint_once_forever_and_argument_parsing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[object] = []

    class SessionContext:
        async def __aenter__(self) -> str:
            return "session"

        async def __aexit__(self, *args: object) -> None:
            _ = args

    async def fake_once(session: object) -> bool:
        calls.append(session)
        return True

    async def fake_forever(factory: object, *, poll_seconds: float) -> None:
        calls.append((factory, poll_seconds))

    monkeypatch.setattr(byte_worker, "SessionLocal", lambda: SessionContext())
    monkeypatch.setattr(byte_worker, "run_worker_once", fake_once)
    monkeypatch.setattr(byte_worker, "run_worker_forever", fake_forever)
    asyncio.run(byte_worker._main(True, 1))
    asyncio.run(byte_worker._main(False, 0.5))
    assert calls[0] == "session"
    forever_call = calls[1]
    assert isinstance(forever_call, tuple)
    assert forever_call[1] == 0.5

    captured: list[object] = []
    sentinel = object()
    monkeypatch.setattr(byte_worker, "_main", lambda once, poll: (once, poll))
    monkeypatch.setattr(byte_worker.asyncio, "run", lambda value: captured.append(value))
    monkeypatch.setattr(
        sys,
        "argv",
        ["byte-worker", "--once", "--poll-seconds", "0.75"],
    )
    byte_worker.main()
    assert captured == [(True, 0.75)]
    assert sentinel is not captured
