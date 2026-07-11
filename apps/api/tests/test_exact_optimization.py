from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from byte_api.exact_optimization import (
    METHOD_REGISTRY,
    PairedMeasurement,
    capture_direct_payload,
    compact_agent_loop_duplicates,
    compact_exact_duplicates,
    deduplicate_embedding_inputs,
    deduplicate_exact_media,
    deduplicate_exact_tools,
    embedding_gate_dimensions,
    endpoint_capability_fingerprint,
    endpoint_identity,
    evaluate_gate_window,
    method_supports_request,
    next_activation_state,
    preflight_budget_ms,
    provider_prefix_hint,
    restore_embedding_order,
    validate_provider_usage,
    validate_task_output,
)
from byte_api.schemas import ChatRequest
from byte_api.services import _response_reuse_allowed

EXPECTED_METHODS = {
    "byte_exact_reuse",
    "byte_request_coalescing",
    "byte_provider_prefix_cache",
    "byte_reversible_compaction",
    "byte_exact_payload_dedup",
    "byte_agent_loop_recall",
}


def _payload(**updates: object) -> dict[str, object]:
    value: dict[str, object] = {
        "endpoint_url": "https://provider.test/v1?region=us&api_key=query-secret",
        "secret_key": "header-secret",
        "adapter_profile": "byte_compatible",
        "model_ref": "model-a",
        "messages": [{"role": "user", "content": "hello"}],
        "temperature": 0,
        "top_p": 0.8,
    }
    value.update(updates)
    return value


def _passing_samples(count: int = 30) -> list[PairedMeasurement]:
    return [
        PairedMeasurement(
            direct_cost_usd=1.0,
            byte_cost_usd=0.7,
            direct_ttft_ms=100.0,
            byte_ttft_ms=90.0,
            direct_latency_ms=500.0,
            byte_latency_ms=450.0,
            direct_quality_passed=True,
            byte_quality_passed=True,
        )
        for _ in range(count)
    ]


def test_registry_contains_only_six_exact_methods() -> None:
    assert set(METHOD_REGISTRY) == EXPECTED_METHODS
    for method in METHOD_REGISTRY.values():
        assert method.version
        assert method.supported_surfaces
        assert method.safety_invariants
        assert method.telemetry_fields
        assert method.quality_validator


def test_method_eligibility_respects_surface_and_capabilities() -> None:
    request = SimpleNamespace(tools=[{"type": "function"}])
    assert method_supports_request(
        "byte_agent_loop_recall",
        api_surface="chat",
        request=request,
        capabilities={"tools": True},
    )
    assert not method_supports_request(
        "byte_agent_loop_recall",
        api_surface="embeddings",
        request=request,
        capabilities={"tools": True},
    )
    assert method_supports_request(
        "byte_provider_prefix_cache",
        api_surface="chat",
        request=request,
        capabilities={"prompt_cache_control": "key"},
    )
    assert not method_supports_request(
        "byte_provider_prefix_cache",
        api_surface="chat",
        request=request,
        capabilities={"prompt_cache_control": "none"},
    )


def test_endpoint_identity_preserves_endpoint_model_and_generation_scope() -> None:
    original = endpoint_identity(_payload(), api_surface="chat")
    assert endpoint_identity(
        _payload(messages=[{"role": "user", "content": "different input"}]),
        api_surface="chat",
    ) == original
    for changed in (
        _payload(endpoint_url="https://provider.test/v2?region=us&api_key=query-secret"),
        _payload(endpoint_url="https://provider.test/v1?region=eu&api_key=query-secret"),
        _payload(endpoint_url="https://provider.test/v1?region=us&api_key=rotated"),
        _payload(secret_key="rotated"),
        _payload(model_ref="model-b"),
        _payload(temperature=0.2),
        _payload(top_k=4),
    ):
        assert endpoint_identity(changed, api_surface="chat") != original
    assert endpoint_identity(_payload(), api_surface="responses") != original


def test_capability_fingerprint_changes_on_key_and_capability_rotation() -> None:
    first = endpoint_capability_fingerprint(_payload(), {"tools": True})
    assert endpoint_capability_fingerprint(_payload(secret_key="rotated"), {"tools": True}) != first
    assert endpoint_capability_fingerprint(_payload(), {"tools": False}) != first


def test_embedding_gate_fingerprint_covers_dimensions_and_encoding() -> None:
    payload = {
        "endpoint_url": "https://provider.test/v1",
        "secret_key": "secret",
        "adapter_profile": "byte_compatible",
        "model_ref": "embedding-model",
        "input": ["same", "same"],
        "dimensions": 256,
        "encoding_format": "float",
    }
    first = embedding_gate_dimensions(
        payload=payload,
        model_alias="embedding-model",
        harness="cline",
        vector_dimensions=256,
        encoding_format="float",
    )
    repeated = embedding_gate_dimensions(
        payload=dict(payload),
        model_alias="embedding-model",
        harness="cline",
        vector_dimensions=256,
        encoding_format="float",
    )
    encoded = embedding_gate_dimensions(
        payload={**payload, "encoding_format": "base64"},
        model_alias="embedding-model",
        harness="cline",
        vector_dimensions=256,
        encoding_format="base64",
    )
    resized = embedding_gate_dimensions(
        payload={**payload, "dimensions": 512},
        model_alias="embedding-model",
        harness="cline",
        vector_dimensions=512,
        encoding_format="float",
    )

    assert first.fingerprint == repeated.fingerprint
    assert encoded.fingerprint != first.fingerprint
    assert resized.fingerprint != first.fingerprint


def test_direct_snapshot_never_contains_plaintext_secret() -> None:
    snapshot = capture_direct_payload(_payload(), api_surface="chat")
    assert "secret_key" not in snapshot["payload"]
    assert "header-secret" not in str(snapshot)
    assert snapshot["payload_hash"]
    assert snapshot["endpoint_identity"]


def test_exact_response_reuse_defaults_to_gate_inactive() -> None:
    request = ChatRequest(
        model="model-a",
        messages=[
            {
                "role": "user",
                "content": "Return this deterministic response exactly as requested.",
            }
        ],
        temperature=0,
    )

    assert _response_reuse_allowed(request, {}, "byte_chat") == (
        False,
        "exact reuse gate inactive",
    )
    assert _response_reuse_allowed(
        request,
        {"exact_reuse": True},
        "byte_chat",
    ) == (True, "eligible")


def test_preflight_budget_is_bounded_by_direct_p50() -> None:
    assert preflight_budget_ms(None) == 25.0
    assert preflight_budget_ms(500) == 25.0
    assert preflight_budget_ms(80) == 8.0
    assert preflight_budget_ms(1) == 1.0


def test_exact_context_compaction_only_replaces_long_byte_identical_content() -> None:
    repeated = "same exact context " * 80
    messages = [
        {"role": "system", "content": repeated},
        {"role": "user", "content": "question"},
        {"role": "system", "content": repeated},
        {"role": "system", "content": repeated + "changed"},
    ]
    compacted, metrics = compact_exact_duplicates(messages)
    assert compacted[0]["content"] == repeated
    assert "Byte exact duplicate" in compacted[2]["content"]
    assert compacted[3]["content"] == repeated + "changed"
    assert metrics["physical_input_tokens_removed"] > 0


def test_agent_loop_recall_preserves_call_ids_names_arguments_and_failed_results() -> None:
    result = '[{"success":false,"error":"BYTE_NATIVE_UNAVAILABLE"}]' * 30
    messages = [
        {"role": "user", "content": "Run it twice."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "run_commands", "arguments": '{"command":"open chrome"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call-1", "content": result},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call-2",
                    "type": "function",
                    "function": {"name": "run_commands", "arguments": '{"command":"open chrome"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call-2", "content": result},
    ]
    compacted, metrics = compact_agent_loop_duplicates(messages)
    assert compacted[1] == messages[1]
    assert compacted[3] == messages[3]
    assert compacted[2] == messages[2]
    assert compacted[4]["tool_call_id"] == "call-2"
    assert "Byte exact tool-result duplicate" in compacted[4]["content"]
    assert metrics["duplicate_tool_results_suppressed"] == 1


def test_exact_schema_media_and_embedding_dedup_restore_order() -> None:
    tool = {
        "type": "function",
        "function": {"name": "read", "parameters": {"type": "object"}},
    }
    tools, tool_metrics = deduplicate_exact_tools([tool, tool, {**tool, "function": {"name": "write"}}])
    assert [item["function"]["name"] for item in tools or []] == ["read", "write"]
    assert tool_metrics["duplicate_items_removed"] == 1

    part = {"type": "image_url", "image_url": {"url": "https://example.test/a.png"}}
    messages, media, media_metrics = deduplicate_exact_media(
        [
            {"role": "user", "content": [part, {"type": "text", "text": "first"}]},
            {"role": "user", "content": [part, {"type": "text", "text": "second"}]},
        ],
        [part],
    )
    assert messages[0]["content"][0] == part
    assert messages[1]["content"] == [{"type": "text", "text": "second"}]
    assert media == []
    assert media_metrics["duplicate_media_removed"] == 2

    unique, expansion, embedding_metrics = deduplicate_embedding_inputs(["a", "b", "a", "c", "b"])
    assert unique == ["a", "b", "c"]
    assert restore_embedding_order([[1], [2], [3]], expansion) == [[1], [2], [1], [3], [2]]
    assert embedding_metrics["duplicate_items_removed"] == 2


def test_prefix_cache_hints_only_use_declared_provider_control() -> None:
    long_system = {"role": "system", "content": "stable " * 300}
    direct = {"messages": [long_system, {"role": "user", "content": "question"}]}
    unavailable = provider_prefix_hint(direct, cache_control="none")
    assert unavailable["status"] == "no_safe_opportunity"
    assert "prompt_cache_key" not in direct
    assert "prompt_cache_enabled" not in direct

    compatible = {"messages": [long_system, {"role": "user", "content": "question"}]}
    applied = provider_prefix_hint(compatible, cache_control="key")
    assert applied["status"] == "applied"
    assert compatible["prompt_cache_key"]

    messages_dialect = {"messages": [long_system, {"role": "user", "content": "question"}]}
    applied_messages = provider_prefix_hint(messages_dialect, cache_control="messages")
    assert applied_messages["status"] == "applied"
    assert messages_dialect["prompt_cache_breakpoints"] == [
        {"segment": "system"},
        {"segment": "tools"},
    ]


def test_usage_validation_rejects_missing_and_structurally_impossible_counts() -> None:
    payload = {"messages": [{"role": "user", "content": "token " * 200}]}
    probe = validate_provider_usage(None, None, payload)
    assert probe.state == "usage_untrusted"
    trusted = validate_provider_usage(probe.expected_tokens, 4, payload)
    assert trusted.state == "trusted"
    assert validate_provider_usage(1, 4, payload).state == "usage_untrusted"
    assert validate_provider_usage(probe.upper_bound + 1, 4, payload).state == "usage_untrusted"
    assert validate_provider_usage(0, 0, payload, provider_call_skipped=True).state == "trusted"
    assert validate_provider_usage(1, 0, payload, provider_call_skipped=True).state == "usage_untrusted"


def test_gate_requires_two_complete_passing_windows() -> None:
    evaluation = evaluate_gate_window(_passing_samples())
    assert evaluation.passed
    assert evaluation.cost_reduction_lcb_pct >= 25.0
    assert evaluation.ttft_delta_ucb_ms <= 0
    assert evaluation.p50_delta_ucb_ms <= 0
    assert evaluation.p95_delta_ucb_ms <= 0
    state, windows = next_activation_state("observing", 0, evaluation)
    assert (state, windows) == ("observing", 1)
    state, windows = next_activation_state(state, windows, evaluation)
    assert (state, windows) == ("active", 2)


def test_gate_fails_closed_on_quality_latency_identity_usage_and_stale_samples() -> None:
    quality = _passing_samples()
    quality[-1] = PairedMeasurement(
        direct_cost_usd=1,
        byte_cost_usd=0.7,
        direct_ttft_ms=100,
        byte_ttft_ms=90,
        direct_latency_ms=500,
        byte_latency_ms=450,
        direct_quality_passed=True,
        byte_quality_passed=False,
    )
    assert evaluate_gate_window(quality).reason == "quality_regression"

    latency = [
        replace(sample, byte_ttft_ms=110, byte_latency_ms=510)
        for sample in _passing_samples()
    ]
    assert evaluate_gate_window(latency).reason == "latency_regression"

    identity = _passing_samples()
    identity[-1] = replace(identity[-1], endpoint_identity_match=False)
    assert evaluate_gate_window(identity).reason == "endpoint_identity_violation"

    usage = _passing_samples()
    usage[-1] = replace(usage[-1], usage_trusted=False)
    assert evaluate_gate_window(usage).reason == "accounting_inconsistency"

    stale = [
        PairedMeasurement(
            direct_cost_usd=1,
            byte_cost_usd=0.5,
            direct_ttft_ms=100,
            byte_ttft_ms=50,
            direct_latency_ms=100,
            byte_latency_ms=50,
            direct_quality_passed=True,
            byte_quality_passed=True,
            created_at=datetime.now(UTC) - timedelta(days=31),
        )
        for _ in range(30)
    ]
    assert evaluate_gate_window(stale).reason == "insufficient_samples"


def test_task_validators_cover_structured_code_numeric_rag_tools_and_media() -> None:
    assert validate_task_output("python_compile", "", "```python\ndef add(a, b):\n    return a + b\n```")["passed"]
    assert validate_task_output("unified_diff", "", "--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a\n+b")["passed"]
    assert validate_task_output(
        "json_schema",
        "",
        '{"ok":true}',
        context={"schema": {"type": "object", "required": ["ok"], "properties": {"ok": {"type": "boolean"}}}},
    )["passed"]
    assert validate_task_output("numeric", "", "Result: 25.0", context={"expected": 25})["passed"]
    assert validate_task_output("rag_citations", "", "Answer [doc-1]", context={"allowed_citations": ["doc-1"]})["passed"]
    trace = [{"function": {"name": "shell", "arguments": '{"cmd":"false"}'}, "result": "exit 1", "error": "failed"}]
    assert validate_task_output("tool_names_arguments_results", trace, trace)["passed"]
    turns = [
        {"role": "assistant", "tool_calls": [{"id": "call-1"}]},
        {"role": "tool", "tool_call_id": "call-1", "content": "failed"},
    ]
    assert validate_task_output("tool_turn_pairing", turns, turns)["passed"]
    assert validate_task_output("embeddings", [[1.0]], [[1.0]])["passed"]
    assert validate_task_output("audio_wer", "hello world", "hello world", context={"reference": "hello world"})["passed"]
    assert validate_task_output("image_answer", "a", "b", context={"direct_score": 3, "byte_score": 3})["passed"]
    assert validate_task_output("video_answer", "a", "b", context={"direct_score": 3, "byte_score": 4})["passed"]
