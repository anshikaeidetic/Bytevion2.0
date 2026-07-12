from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from byte_api.context_state_graph import (
    apply_byte_unified_patch,
    optimize_context_state_graph,
    optimize_exact_block_anchors,
)
from byte_api.exact_optimization import (
    METHOD_REGISTRY,
    PairedMeasurement,
    capture_direct_payload,
    compact_agent_loop_duplicates,
    context_size_bucket,
    deduplicate_embedding_inputs,
    deduplicate_exact_media,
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
from byte_api.provider_cache import (
    _optimize_breakpoints,
    _PrefixNode,
    _reset_prefix_survival_state,
)
from byte_api.schemas import ChatRequest
from byte_api.services import _response_reuse_allowed

EXPECTED_METHODS = {
    "byte_cache_lattice",
    "byte_causal_context",
    "byte_tool_graph",
    "byte_asset_ledger",
    "byte_exact_work",
    "byte_verbatim_rail",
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


def test_registry_contains_only_gated_exact_endpoint_methods() -> None:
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
        "byte_tool_graph",
        api_surface="chat",
        request=request,
        capabilities={"tools": True},
    )
    assert not method_supports_request(
        "byte_tool_graph",
        api_surface="embeddings",
        request=request,
        capabilities={"tools": True},
    )
    assert method_supports_request(
        "byte_causal_context",
        api_surface="chat",
        request=SimpleNamespace(
            tools=None,
            messages=[{"role": "tool", "tool_call_id": "call-1"}],
        ),
        capabilities={},
    )
    assert method_supports_request(
        "byte_cache_lattice",
        api_surface="chat",
        request=request,
        capabilities={"prompt_cache_control": "key"},
    )
    assert not method_supports_request(
        "byte_cache_lattice",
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


def test_capability_fingerprint_survives_key_rotation_but_tracks_capabilities() -> None:
    first = endpoint_capability_fingerprint(_payload(), {"tools": True})
    assert endpoint_capability_fingerprint(_payload(secret_key="rotated"), {"tools": True}) == first
    assert endpoint_capability_fingerprint(_payload(), {"tools": False}) != first

    query_payload = _payload(endpoint_url="https://provider.test/v1?api_key=first&region=us")
    rotated_query = _payload(endpoint_url="https://provider.test/v1?api_key=second&region=us")
    assert endpoint_capability_fingerprint(query_payload, {"tools": True}) == endpoint_capability_fingerprint(
        rotated_query, {"tools": True}
    )
    assert endpoint_identity(query_payload, api_surface="chat") != endpoint_identity(
        rotated_query, api_surface="chat"
    )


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


def test_exact_response_reuse_requires_explicit_idempotency() -> None:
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
    ) == (False, "explicit idempotency key required")
    request.metadata = {"byte_idempotency_key": "retry-1"}
    assert _response_reuse_allowed(request, {"exact_reuse": True}, "byte_chat") == (
        True,
        "eligible",
    )


def test_preflight_budget_is_bounded_by_direct_p50() -> None:
    assert preflight_budget_ms(None) == 25.0
    assert preflight_budget_ms(500) == 25.0
    assert preflight_budget_ms(80) == 8.0
    assert preflight_budget_ms(1) == 1.0


def test_context_size_buckets_prevent_cross_scale_gate_activation() -> None:
    assert context_size_bucket(2_047) == "context_lt2k"
    assert context_size_bucket(2_048) == "context_2k_8k"
    assert context_size_bucket(8_192) == "context_8k_32k"
    assert context_size_bucket(32_768) == "context_32k_128k"
    assert context_size_bucket(131_072) == "context_gte128k"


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


def test_media_occurrences_are_preserved_and_embedding_dedup_restores_order() -> None:
    part = {"type": "image_url", "image_url": {"url": "https://example.test/a.png"}}
    messages, media, media_metrics = deduplicate_exact_media(
        [
            {"role": "user", "content": [part, {"type": "text", "text": "first"}]},
            {"role": "user", "content": [part, {"type": "text", "text": "second"}]},
        ],
        [part],
    )
    assert messages[0]["content"][0] == part
    assert messages[1]["content"][0] == part
    assert media == [part]
    assert media_metrics["duplicate_media_observed"] == 2
    assert media_metrics["duplicate_media_removed"] == 0

    unique, expansion, embedding_metrics = deduplicate_embedding_inputs(["a", "b", "a", "c", "b"])
    assert unique == ["a", "b", "c"]
    assert restore_embedding_order([[1], [2], [3]], expansion) == [[1], [2], [1], [3], [2]]
    assert embedding_metrics["duplicate_items_removed"] == 2


def test_prefix_cache_hints_only_use_declared_provider_control() -> None:
    long_system = {"role": "system", "content": "stable " * 1_000}
    direct = {"messages": [long_system, {"role": "user", "content": "question"}]}
    unavailable = provider_prefix_hint(direct, cache_control="none")
    assert unavailable["status"] == "no_safe_opportunity"
    assert "prompt_cache_key" not in direct
    assert "prompt_cache_enabled" not in direct

    compatible = {"messages": [long_system, {"role": "user", "content": "question"}]}
    applied = provider_prefix_hint(compatible, cache_control="key")
    assert applied["status"] == "applied"
    assert compatible["prompt_cache_key"]

    xai = {"messages": [long_system, {"role": "user", "content": "question"}]}
    applied_header = provider_prefix_hint(xai, cache_control="header")
    assert applied_header["status"] == "applied"
    assert xai["prompt_cache_affinity"]
    assert "prompt_cache_key" not in xai

    mistral = {
        "endpoint_url": "https://api.mistral.ai/v1",
        "messages": [
            {"role": "system", "content": "stable " * 80},
            {"role": "user", "content": "question"},
        ],
    }
    mistral_result = provider_prefix_hint(mistral, cache_control="key")
    assert mistral_result["status"] == "applied"
    assert mistral_result["provider_floor_tokens"] == 64

    messages_dialect = {"messages": [long_system, {"role": "user", "content": "question"}]}
    applied_messages = provider_prefix_hint(messages_dialect, cache_control="messages")
    assert applied_messages["status"] == "applied"
    assert messages_dialect["prompt_cache_breakpoints"] == [
        {"segment": "system"},
    ]


def test_prefix_affinity_key_is_stable_as_a_harness_appends_turns() -> None:
    system = {"role": "system", "content": "coding policy " * 500}
    first_task = {"role": "user", "content": "Fix src/main.py"}
    first = {
        "secret_key": "endpoint-secret",
        "adapter_profile": "byte_compatible",
        "model_ref": "gpt-5.4",
        "messages": [system, first_task, {"role": "assistant", "content": "working"}],
        "tools": [{"type": "function", "function": {"name": "read_file"}}],
    }
    second = {
        **first,
        "messages": [
            system,
            first_task,
            {"role": "assistant", "content": "working"},
            {"role": "user", "content": "continue"},
        ],
    }

    assert provider_prefix_hint(first, cache_control="key")["status"] == "applied"
    assert provider_prefix_hint(second, cache_control="key")["status"] == "applied"
    assert first["prompt_cache_key"] == second["prompt_cache_key"]
    assert len(first["prompt_cache_key"]) == 64


def test_cache_lattice_uses_exact_prefix_digests_and_learns_survival() -> None:
    _reset_prefix_survival_state()
    try:
        base = {
            "byte_org_id": 101,
            "byte_provider_account_id": 202,
            "model_ref": "model-a",
            "native_api_surface": "chat",
            "endpoint_url": "https://provider.test/v1",
            "input_price_per_million": 2.0,
        }
        stable_probabilities: list[float] = []
        stable_digest = ""
        for _index in range(5):
            payload = {
                **base,
                "messages": [
                    {"role": "system", "content": "stable-system " * 500},
                    {"role": "user", "content": "new task"},
                ],
            }
            result = provider_prefix_hint(payload, cache_control="key")
            system = next(
                node for node in result["prefix_nodes"] if node["segment"] == "system"
            )
            stable_digest = str(system["digest"])
            stable_probabilities.append(float(system["survival_probability"]))
        assert stable_probabilities[-1] >= stable_probabilities[0]

        changed = {
            **base,
            "messages": [
                {"role": "system", "content": "changed-system " * 500},
                {"role": "user", "content": "new task"},
            ],
        }
        changed_result = provider_prefix_hint(changed, cache_control="key")
        changed_system = next(
            node
            for node in changed_result["prefix_nodes"]
            if node["segment"] == "system"
        )
        assert changed_system["digest"] != stable_digest
        assert float(changed_system["survival_probability"]) < stable_probabilities[-1]
    finally:
        _reset_prefix_survival_state()


def test_cache_lattice_dynamic_program_skips_negative_middle_breakpoint() -> None:
    nodes = [
        _PrefixNode("system", "a", 100, 0.99),
        _PrefixNode("tools", "b", 200, 0.01),
        _PrefixNode("stable_history", "c", 400, 0.5),
    ]
    selected, value = _optimize_breakpoints(
        nodes,
        expected_reuses=2.0,
        cache_read_ratio=0.1,
        cache_write_ratio=1.25,
    )
    assert [node.segment for node in selected] == ["system", "stable_history"]
    assert value > 0


def test_context_state_graph_reconstructs_changed_code_byte_for_byte() -> None:
    base = "\n".join(f"line_{index} = {index}" for index in range(600))
    target = base.replace("line_301 = 301", "line_301 = calculate_total(value)")
    messages = [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "read-1",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": '{"path":"src/main.py"}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "read-1", "content": base},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "read-2",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": '{"path":"src/main.py"}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "read-2", "content": target},
    ]

    optimized, metrics = optimize_context_state_graph(messages)
    encoded = str(optimized[-1]["content"])
    patch_start = encoded.index("--- byte-base:")
    patch_end = encoded.rindex("\n[/Byte exact state delta]")
    patch = encoded[patch_start:patch_end]

    assert apply_byte_unified_patch(base, patch) == target
    assert metrics["verified_reconstructions"] == 1
    assert metrics["max_reconstruction_depth"] == 1
    assert metrics["prefix_stable"] is True
    assert metrics["invariant_atoms_preserved"] is True
    assert metrics["physical_input_tokens_removed"] > 1_000
    assert optimized[1] == messages[1]
    assert optimized[-1]["tool_call_id"] == "read-2"


def test_context_state_graph_does_not_rewrite_an_existing_prefix() -> None:
    base = "\n".join(f"value_{index} = {index}" for index in range(500))
    second = base.replace("value_200 = 200", "value_200 = 201")
    third = second.replace("value_300 = 300", "value_300 = 301")

    def turn(call_id: str, content: str) -> list[dict[str, object]]:
        return [
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": '{"path":"src/state.py"}',
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": call_id, "content": content},
        ]

    first_two = [*turn("one", base), *turn("two", second)]
    extended = [*first_two, *turn("three", third)]
    initial, _ = optimize_context_state_graph(first_two)
    appended, _ = optimize_context_state_graph(extended)

    assert appended[: len(initial)] == initial


def test_context_state_graph_fails_closed_for_unbound_and_malformed_tools() -> None:
    content = "stable output\n" * 500
    messages = [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "bad",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": "{malformed",
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "bad", "content": content},
        {"role": "tool", "tool_call_id": "missing", "content": content},
    ]

    optimized, metrics = optimize_context_state_graph(messages)

    assert optimized == messages
    assert metrics["status"] == "no_safe_opportunity"
    assert metrics["skipped"]["resource_identity_unavailable"] == 2


def test_exact_block_anchors_cover_overlapping_failed_tool_outputs() -> None:
    shared = "\n".join(
        f"Error: BYTE_NATIVE_UNAVAILABLE module_{index} path=C:/repo/src/{index}.py"
        for index in range(500)
    )
    first = f"{shared}\nCommand exited with code 1: first"
    second = f"{shared}\nCommand exited with code 1: second"
    messages = [
        {"role": "tool", "tool_call_id": "first", "content": first},
        {"role": "tool", "tool_call_id": "second", "content": second},
    ]

    optimized, metrics = optimize_exact_block_anchors(messages)

    assert optimized[0] == messages[0]
    assert "Byte exact block recall" in str(optimized[1]["content"])
    assert "Command exited with code 1: second" in str(optimized[1]["content"])
    assert metrics["anchored_blocks"] > 0
    assert metrics["verified_reconstructions"] == 1
    assert metrics["hash_collisions"] == 0
    assert metrics["physical_input_tokens_removed"] > 1_000


def test_exact_block_anchor_prefix_is_stable_when_new_turns_arrive() -> None:
    shared = "\n".join(f"result line {index}" for index in range(600))
    first_two = [
        {"role": "tool", "tool_call_id": "one", "content": f"{shared}\none"},
        {"role": "tool", "tool_call_id": "two", "content": f"{shared}\ntwo"},
    ]
    extended = [
        *first_two,
        {"role": "tool", "tool_call_id": "three", "content": f"{shared}\nthree"},
    ]

    initial, _ = optimize_exact_block_anchors(first_two)
    appended, _ = optimize_exact_block_anchors(extended)

    assert appended[:2] == initial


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
