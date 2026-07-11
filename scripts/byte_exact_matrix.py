from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
API_DIR = ROOT / "apps" / "api"
sys.path.insert(0, str(API_DIR))

from byte_api.app import create_app
from byte_api.context_state_graph import optimize_context_state_graph
from byte_api.exact_optimization import (
    METHOD_REGISTRY,
    PairedMeasurement,
    endpoint_identity,
    evaluate_gate_window,
    validate_task_output,
)
from byte_api.harness_catalog import HARNESS_CATALOG, render_configuration

EXPECTED_METHODS = {
    "byte_exact_reuse",
    "byte_request_coalescing",
    "byte_provider_prefix_cache",
    "byte_reversible_compaction",
    "byte_exact_payload_dedup",
    "byte_agent_loop_recall",
    "byte_coding_context_graph",
}

REQUIRED_PATHS = {
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/responses",
    "/v1/messages",
    "/v1/embeddings",
    "/v1/models",
    "/api/v1/optimizations",
    "/api/v1/optimizations/registry",
    "/api/v1/optimizations/gates",
    "/api/v1/optimizations/paired-samples",
    "/api/v1/optimizations/matrix",
    "/api/v1/integrations",
}


def _check(condition: bool, message: str, failures: list[str]) -> None:
    if not condition:
        failures.append(message)


def _passing_samples() -> list[PairedMeasurement]:
    now = datetime.now(UTC)
    return [
        PairedMeasurement(
            direct_cost_usd=1.0,
            byte_cost_usd=0.7,
            direct_ttft_ms=100.0 + index,
            byte_ttft_ms=90.0 + index,
            direct_latency_ms=500.0 + index,
            byte_latency_ms=450.0 + index,
            direct_quality_passed=True,
            byte_quality_passed=True,
            endpoint_identity_match=True,
            usage_trusted=True,
            eligible=True,
            created_at=now,
        )
        for index in range(30)
    ]


def _validator_cases() -> list[tuple[str, Any, Any, dict[str, Any]]]:
    tool_trace = [
        {
            "id": "call-1",
            "type": "function",
            "function": {"name": "run_commands", "arguments": '{"command":"exit 1"}'},
            "result": {"success": False, "exit_code": 1},
        }
    ]
    turns = [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "run_commands", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call-1", "content": "failed"},
    ]
    return [
        ("exact_response", "same", "same", {}),
        ("provider_output", {"answer": 1}, {"answer": 1}, {}),
        ("python_compile", "", "```python\nvalue = 1\n```", {}),
        ("unified_diff", "", "--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-old\n+new\n", {}),
        ("json_schema", "", '{"ok":true}', {"schema": {"type": "object", "required": ["ok"]}}),
        ("numeric", "", "The result is 42.", {"expected": 42}),
        ("rag_citations", "", "Grounded answer [doc-1].", {"allowed_citations": ["doc-1"]}),
        ("tool_names_arguments_results", tool_trace, tool_trace, {"direct_tool_trace": tool_trace}),
        ("tool_turn_pairing", turns, turns, {}),
        ("embeddings", [[0.1, 0.2]], [[0.1, 0.2]], {}),
        ("audio_wer", "one two", "one two", {"reference": "one two"}),
        ("image_answer", "", "", {"direct_score": 0.9, "byte_score": 0.9}),
        ("video_answer", "", "", {"direct_score": 0.9, "byte_score": 0.9}),
    ]


def run_static_matrix() -> list[str]:
    failures: list[str] = []
    _check(set(METHOD_REGISTRY) == EXPECTED_METHODS, "method registry is not the exact-endpoint Byte policy", failures)
    _check(len(HARNESS_CATALOG) == 53, "harness catalog must contain 53 entries", failures)
    _check(len({item.key for item in HARNESS_CATALOG}) == 53, "harness keys are not unique", failures)

    for harness in HARNESS_CATALOG:
        _, rendered = render_configuration(
            harness.key,
            base_url="https://byte.example",
            api_key="BYTE_API_KEY",
            model="byte-model",
        )
        _check("{base_url}" not in rendered, f"{harness.key}: base URL placeholder remained", failures)
        _check("{api_key}" not in rendered, f"{harness.key}: key placeholder remained", failures)
        _check("{model}" not in rendered, f"{harness.key}: model placeholder remained", failures)
        _check("byte-model" in rendered, f"{harness.key}: model is missing", failures)
        if harness.content_type == "application/json":
            try:
                json.loads(rendered)
            except json.JSONDecodeError:
                failures.append(f"{harness.key}: generated JSON is invalid")

    payload = {
        "endpoint_url": "https://provider.example/v1",
        "secret_key": "process-only-secret",
        "adapter_profile": "byte_compatible",
        "model_ref": "native-model",
        "messages": [{"role": "user", "content": "exact"}],
        "temperature": 0,
        "tools": [],
    }
    identity = endpoint_identity(payload, api_surface="chat")
    _check(identity == endpoint_identity(dict(payload), api_surface="chat"), "stable endpoint identity failed", failures)
    changed = {**payload, "model_ref": "different-model"}
    _check(identity != endpoint_identity(changed, api_surface="chat"), "model mismatch did not change endpoint identity", failures)

    base_state = "\n".join(
        f"line_{index} = {index}" for index in range(400)
    )
    next_state = base_state.replace("line_10 = 10", "line_10 = 777")
    state_messages = [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "read-1",
                    "function": {
                        "name": "read_file",
                        "arguments": '{"path":"src/state.py"}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "read-1", "content": base_state},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "read-2",
                    "function": {
                        "name": "read_file",
                        "arguments": '{"path":"src/state.py"}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "read-2", "content": next_state},
    ]
    _optimized, graph = optimize_context_state_graph(state_messages)
    _check(graph["status"] == "applied", "coding state graph did not apply", failures)
    _check(graph["verified_reconstructions"] == 1, "coding state graph reconstruction was not verified", failures)
    _check(bool(graph["prefix_stable"]), "coding state graph rewrote the request prefix", failures)

    gate = evaluate_gate_window(_passing_samples())
    _check(gate.passed, f"passing gate window failed: {gate.reason}", failures)
    _check(gate.cost_reduction_lcb_pct >= 25.0, "cost-reduction lower bound is below 25%", failures)
    _check(gate.ttft_delta_ucb_ms <= 0, "TTFT upper bound regressed", failures)
    _check(gate.p50_delta_ucb_ms <= 0, "p50 upper bound regressed", failures)
    _check(gate.p95_delta_ucb_ms <= 0, "p95 upper bound regressed", failures)

    for validator, direct, byte, context in _validator_cases():
        result = validate_task_output(validator, direct, byte, context=context)
        _check(bool(result.get("passed")), f"validator failed: {validator}", failures)

    schema = create_app().openapi()
    paths = set(schema.get("paths") or {})
    for path in sorted(REQUIRED_PATHS - paths):
        failures.append(f"OpenAPI path missing: {path}")
    operation_ids = [
        operation.get("operationId")
        for path in (schema.get("paths") or {}).values()
        if isinstance(path, dict)
        for operation in path.values()
        if isinstance(operation, dict) and operation.get("operationId")
    ]
    _check(len(operation_ids) == len(set(operation_ids)), "OpenAPI operation IDs are not unique", failures)
    return failures


def _live_corpus() -> list[tuple[str, dict[str, Any]]]:
    duplicate = "Keep this exact context. " * 80
    failed_tool_output = (
        "Error: BYTE_NATIVE_UNAVAILABLE. Command exited with code 1 while opening Chrome. "
        * 48
    )
    tool = {
        "type": "function",
        "function": {
            "name": "run_commands",
            "description": "Run a command.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    }
    standard = {
        "api_surface": "chat",
        "messages": [
            {"role": "system", "content": duplicate},
            {"role": "system", "content": duplicate},
            {"role": "user", "content": "Return the word exact."},
        ],
        "temperature": 0,
        "max_tokens": 16,
    }
    agent = {
        "api_surface": "chat",
        "messages": [
            {"role": "user", "content": "Run the command once."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {"name": "run_commands", "arguments": '{"command":"exit 1"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call-1", "content": failed_tool_output},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call-2",
                        "type": "function",
                        "function": {"name": "run_commands", "arguments": '{"command":"exit 1"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call-2", "content": failed_tool_output},
            {"role": "user", "content": "Report the failure."},
        ],
        "tools": [tool],
        "temperature": 0,
        "max_tokens": 64,
    }
    read_tool = {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    }
    base_state = "\n".join(
        f"line_{index} = {index}" for index in range(600)
    )
    next_state = base_state.replace("line_10 = 10", "line_10 = 777")
    coding_graph = {
        "api_surface": "chat",
        "messages": [
            {"role": "user", "content": "Inspect both file revisions."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "read-1",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": '{"path":"src/state.py"}',
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "read-1", "content": base_state},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "read-2",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": '{"path":"src/state.py"}',
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "read-2", "content": next_state},
            {"role": "user", "content": "Return only the integer assigned to line_10 in the newest revision."},
        ],
        "tools": [read_tool],
        "tool_choice": "none",
        "temperature": 0,
        "max_tokens": 32,
        "metadata": {"quality_validator": "numeric", "expected": 777},
    }
    return [
        ("byte_exact_reuse", standard),
        ("byte_request_coalescing", standard),
        ("byte_provider_prefix_cache", standard),
        ("byte_reversible_compaction", standard),
        ("byte_exact_payload_dedup", {**standard, "tools": [tool, tool]}),
        ("byte_agent_loop_recall", agent),
        ("byte_coding_context_graph", coding_graph),
    ]


def run_live_matrix() -> list[str]:
    api_url = os.getenv("BYTE_EXACT_API_URL", "").strip().rstrip("/")
    token = os.getenv("BYTE_EXACT_ADMIN_TOKEN", "").strip()
    model = os.getenv("BYTE_EXACT_MODEL", "").strip()
    harness = os.getenv("BYTE_EXACT_HARNESS", "cline").strip() or "cline"
    missing = [name for name, value in (("BYTE_EXACT_API_URL", api_url), ("BYTE_EXACT_ADMIN_TOKEN", token), ("BYTE_EXACT_MODEL", model)) if not value]
    if missing:
        return [f"live matrix requires process environment: {', '.join(missing)}"]

    failures: list[str] = []
    headers = {"Authorization": f"Bearer {token}"}
    with httpx.Client(timeout=180.0) as client:
        for method_id, request in _live_corpus():
            response = client.post(
                f"{api_url}/api/v1/optimizations/matrix",
                headers=headers,
                json={
                    "model": model,
                    "harness": harness,
                    "method_ids": [method_id],
                    "samples_per_cell": 1,
                    "requests": [request],
                },
            )
            if response.status_code != 200:
                failures.append(f"{method_id}: matrix request failed with HTTP {response.status_code}")
                continue
            body = response.json()
            results = body.get("results") if isinstance(body, dict) else None
            if not isinstance(results, list) or len(results) != 1:
                failures.append(f"{method_id}: matrix returned an invalid result set")
                continue
            result = results[0]
            if not result.get("eligible"):
                reason = str(result.get("no_opportunity_reason") or "unknown")
                failures.append(f"{method_id}: workload was not eligible ({reason})")
            if not result.get("endpoint_identity_match"):
                failures.append(f"{method_id}: endpoint identity mismatch")
            if result.get("error"):
                failures.append(f"{method_id}: provider lane failed")
            if not result.get("usage_trusted"):
                failures.append(f"{method_id}: provider usage is untrusted")
            validator = ((result.get("accuracy") or {}).get("validator") or {})
            if not validator.get("passed"):
                failures.append(f"{method_id}: quality validation failed")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the Byte exact-endpoint contract matrix.")
    parser.add_argument("--live", action="store_true", help="Run paid pairs through an authenticated Byte deployment.")
    args = parser.parse_args()

    failures = run_static_matrix()
    if args.live and not failures:
        failures.extend(run_live_matrix())
    if failures:
        print("BYTE_EXACT_MATRIX_FAILED")
        for failure in failures:
            print(failure)
        return 1
    print("BYTE_EXACT_MATRIX_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
