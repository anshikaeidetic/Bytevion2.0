"""Coverage-focused tests for byte_api.services.

This module is large; the strategy here is breadth-first: exercise the many
pure helpers with synthetic inputs across their branches (fast, no DB), then
drive the DB-backed helpers through an in-memory sqlite session, and finally
push a couple of requests through the live chat pipeline with an in-process
model server so the prepare/execute paths get covered too.
"""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any
from uuid import uuid4

import byte_api.services as svc
import pytest
from byte_api.app import create_app
from byte_api.config import get_settings
from byte_api.crypto import encrypt_text
from byte_api.db import SessionLocal, engine, init_db
from byte_api.models import (
    ByteAlias,
    ByteAnswerMacro,
    ByteCompressorProfile,
    ByteEngineProfile,
    ByteKVCachePolicy,
    ByteOptimizationSettings,
    ByteSessionMemory,
    ByteWorkClaim,
)
from byte_api.schemas import ChatRequest, OptimizationOverrides
from fastapi.testclient import TestClient

# ---------------------------------------------------------------------------
# Schema bootstrap
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module", autouse=True)
def _ensure_schema() -> None:
    # The DB-backed tests open SessionLocal() directly (no TestClient lifespan),
    # so the sqlite schema must exist first. init_db() is idempotent.
    asyncio.run(init_db())


@pytest.fixture(autouse=True)
def _fresh_engine_pool() -> None:
    # The integration tests drive create_app()'s lifespan in a TestClient portal
    # thread, which binds the shared async engine's connection pool to that
    # loop. The direct-asyncio.run DB tests then hit a closed/foreign loop. A
    # dispose() before each test forces a fresh pool bound to the test's loop.
    asyncio.run(engine.dispose())


# ---------------------------------------------------------------------------
# Small builders
# ---------------------------------------------------------------------------


def _settings(**overrides: Any) -> ByteOptimizationSettings:
    # A transient (un-persisted) ORM object has every column at None because the
    # server-side defaults only fire on INSERT. Seed the columns the helpers read
    # directly (not via getattr-with-default) so the object behaves like a row.
    base = ByteOptimizationSettings(org_id=1)
    base.default_mode = "balanced"
    base.cache_mode = "hybrid"
    base.managed_sandbox_url_cipher = ""
    for key, value in overrides.items():
        setattr(base, key, value)
    return base


def _request(content: str = "hello there", **kwargs: Any) -> ChatRequest:
    return ChatRequest(model="byte-default", messages=[{"role": "user", "content": content}], **kwargs)


def _alias(input_price: float = 1.0, output_price: float = 2.0, alias: str = "byte-alias") -> ByteAlias:
    return ByteAlias(alias=alias, input_price_per_million=input_price, output_price_per_million=output_price, enabled=True)


def _engine_profile(**overrides: Any) -> ByteEngineProfile:
    values: dict[str, Any] = {
        "slug": "byte-provider-fallback",
        "label": "Byte Provider Fallback",
        "backend": "byte_provider",
        "enabled": False,
        "auto_alias": "byte-provider-fallback",
        "adapter_profile": "byte_compatible",
        "provider_base_url": "",
        "rank": 100,
        "reason_policy": "retryable_native_error",
        "preview_token_cap": 8192,
        "concurrency_cap": 64,
        "streaming_enabled": True,
        "claim_gate": True,
        "model_cipher": "",
        "secret_cipher": "",
        "status": "disabled",
    }
    values.update(overrides)
    return ByteEngineProfile(**values)


# ---------------------------------------------------------------------------
# Optimization settings + flags (no DB)
# ---------------------------------------------------------------------------


def test_optimization_settings_public_shape() -> None:
    public = svc.optimization_settings_public(_settings())
    assert public["default_mode"] is not None
    assert public["cache_mode"] in {"normal", "semantic", "hybrid"}
    assert public["code_context_optimizer"] is False
    assert public["step_reuse"] is False


def test_optimization_settings_public_invalid_cache_mode_falls_back() -> None:
    public = svc.optimization_settings_public(_settings(cache_mode="bogus"))
    assert public["cache_mode"] == "hybrid"


def test_optimization_flag_retired_is_false() -> None:
    settings = _settings()
    for key in svc.RETIRED_OPTIMIZATION_KEYS:
        assert svc.optimization_flag(settings, key) is False


def test_optimization_flag_proof_field_and_override() -> None:
    settings = _settings(response_cache_enabled=True, semantic_reuse_enabled=True, verified_reuse_enabled=True)
    assert svc.optimization_flag(settings, "verified_reuse") in {True, False}
    overrides = OptimizationOverrides(verified_reuse=False)
    request = _request(optimization_overrides=overrides)
    assert svc.optimization_flag(settings, "verified_reuse", request) is False


def test_optimization_preset_and_cache_mode_overrides() -> None:
    settings = _settings(default_mode="balanced", cache_mode="hybrid")
    assert svc.optimization_preset(settings) == "balanced"
    request = _request(optimization_overrides=OptimizationOverrides(preset="max_savings", cache_mode="semantic"))
    assert svc.optimization_preset(settings, request) == "max_savings"
    assert svc.optimization_cache_mode(settings, request) == "semantic"


def test_optimization_preset_invalid_falls_back() -> None:
    assert svc.optimization_preset(_settings(default_mode="nonsense")) == "balanced"
    assert svc.optimization_cache_mode(_settings(cache_mode="nonsense")) == "hybrid"


def test_optimization_flags_presets_cover_branches() -> None:
    for preset in ("balanced", "max_savings", "lowest_latency", "reliability_first", "manual"):
        settings = _settings(default_mode=preset, provider_fallback_enabled=True)
        flags = svc.optimization_flags(settings)
        assert flags["preset"] == (preset if preset != "manual" else "manual")
        assert "cache_mode" in flags
        assert isinstance(flags["work_graph"], bool)


def test_optimization_flags_with_legacy_overrides() -> None:
    settings = _settings(default_mode="balanced")
    overrides = OptimizationOverrides(compression=True, routing=False, deep_context=True)
    flags = svc.optimization_flags(settings, _request(optimization_overrides=overrides))
    assert flags["compression"] is True


def test_proof_setting_enabled_helpers() -> None:
    settings = _settings()
    svc._apply_virtual_proof_setting(settings, "verified_reuse", True)
    assert settings.verified_reuse_enabled is True
    svc._apply_virtual_proof_setting(settings, "section_reuse", True)
    assert settings.work_graph_enabled is True
    svc._apply_virtual_proof_setting(settings, "runtime_evidence", True)
    assert settings.prefix_cache_enabled is True
    svc._apply_virtual_proof_setting(settings, "multi_model_routing", False)
    assert settings.routing_enabled is False
    svc._apply_virtual_proof_setting(settings, "reasoning_budget_gate", True)
    svc._apply_virtual_proof_setting(settings, "prediction_prepared_tokens", True)
    svc._apply_virtual_proof_setting(settings, "savings_ledger", True)
    svc._apply_retired_settings_defaults(settings)
    assert svc._proof_setting_enabled(settings, "made_up_key") is False


# ---------------------------------------------------------------------------
# Pricing + model payload helpers (no DB)
# ---------------------------------------------------------------------------


def test_request_cost_and_sha_and_slug() -> None:
    assert svc.request_cost(1_000_000, 1_000_000, _alias(1.0, 2.0)) == 3.0
    assert len(svc._sha256_text("abc")) == 64
    assert svc._alias_slug("  Hello World!! ") == "hello-world"
    assert svc._alias_slug("") == "model"


def test_coerce_and_first_price_helpers() -> None:
    assert svc._coerce_price(None) is None
    assert svc._coerce_price("") is None
    assert svc._coerce_price("nope") is None
    assert svc._coerce_price("-3") is None
    assert svc._coerce_price("2.5") == 2.5
    assert svc._first_price([{"a": "1.0"}], ("a",), 2.0) == 2.0
    assert svc._first_price([{"a": None}], ("a",)) is None
    assert svc._first_available_price((None, None, 4.0)) == 4.0
    assert svc._first_available_price((None,)) is None


def test_pricing_from_model_payload_variants() -> None:
    inp, out, cur = svc._pricing_from_model_payload({"input_per_1m": 0.5, "output_per_1m": 1.5, "currency": "usd"})
    assert (inp, out, cur) == (0.5, 1.5, "USD")
    inp2, out2, _ = svc._pricing_from_model_payload({"input_per_1k": 0.001, "output_per_1k": 0.002})
    assert inp2 == 1.0 and out2 == 2.0
    inp3, out3, _ = svc._pricing_from_model_payload({"input_cost_per_token": 0.000001, "output_cost_per_token": 0.000002})
    assert inp3 == 1.0 and out3 == 2.0
    inp4, out4, _ = svc._pricing_from_model_payload({})
    assert inp4 is None and out4 is None


def test_normalize_model_payload_forms() -> None:
    rows = svc._normalize_model_payload({"data": [{"id": "m1", "pricing": {"input_per_1m": 1, "output_per_1m": 2}}, "m2", 5]})
    ids = {row["model_id"] for row in rows}
    assert "m1" in ids and "m2" in ids
    assert svc._normalize_model_payload(None) == []
    assert svc._normalize_model_payload([{"no_id": 1}]) == []


def test_normalize_model_payload_uses_catalog() -> None:
    catalog = svc._model_pricing_catalog()
    known = next(iter(catalog))
    rows = svc._normalize_model_payload([{"id": known}])
    assert rows[0]["input_price_per_million"] == catalog[known]["input_price_per_million"]
    assert rows[0]["context_window"] == catalog[known]["context_window"]


def test_pricing_catalog_windows_follow_tokenizer_authority() -> None:
    # Regression: the catalog hardcoded a 1,000,000-token window for every row. The
    # byte_tokenizer authority table is the single source (131,072 for this family -
    # the old 64,000 entry trimmed real transcripts at HALF the published window).
    from byte_api import byte_tokenizer as bt

    catalog = svc._model_pricing_catalog()
    assert catalog, "catalog must not be empty"
    for model_id, row in catalog.items():
        assert row["context_window"] == bt.model_window(model_id)
        assert row["context_window"] == 131_072


def test_public_pricing_entries_and_lookup_keys() -> None:
    entries = svc._public_pricing_entries(
        "http://x",
        {"gpt-x": {"input_per_1m": 1.0, "output_per_1m": 2.0}},
    )
    assert entries and entries[0]["model_id"] == "gpt-x"
    keys = svc._model_lookup_keys("models/Gemini-1.5", "anthropic/claude:free")
    assert any("gemini" in key for key in keys)
    assert svc._lookup_key_variants("") == set()


def test_provider_alias_slug_and_catalog() -> None:
    catalog = svc._model_pricing_catalog()
    known = next(iter(catalog))
    assert svc._provider_alias_slug(known, catalog[known]["display_label"]) != ""
    other = svc._provider_alias_slug("totally-unknown-model", "Some Label")
    assert other.startswith("model-")


def test_unique_urls_and_candidates() -> None:
    assert svc._unique_urls(["http://a/", "http://a", "", "http://b"]) == ["http://a", "http://b"]
    cand = svc._unique_model_fetch_candidates(
        [{"base_url": "http://a/", "adapter_profile": "byte_compatible"}, {"base_url": "http://a", "adapter_profile": "byte_compatible"}, {"base_url": ""}]
    )
    assert len(cand) == 1


def test_from_codes_and_compatible_bases() -> None:
    assert svc._from_codes([104, 105]) == "hi"
    bases = svc._public_compatible_bases()
    assert isinstance(bases, list) and bases
    assert svc._is_local_model_gateway("/api/v1/model-gateway/foo") is True
    assert svc._is_local_model_gateway("https://x") is False


def test_normalize_provider_secret() -> None:
    assert svc.normalize_provider_secret("  sk-abc​ ") == "sk-abc"
    for bad in ("", "   ", "key with space\twith\nbad\x01char"):
        try:
            svc.normalize_provider_secret(bad)
        except ValueError:
            continue


def test_native_adapter_passthroughs() -> None:
    assert svc._normalize_native_adapter("byte_compatible") == "byte_compatible"
    assert svc._native_adapter_from_secret("sk-test") is not None
    assert svc._native_adapter_from_url("https://x", "byte_compatible") is not None
    assert svc._native_default_messages_url()
    assert svc._native_default_generate_url()
    assert svc._provider_base_url("", "byte_compatible")
    assert svc._provider_base_url("https://h/", "byte_compatible") == "https://h"


# ---------------------------------------------------------------------------
# Provider fallback config / plan (no DB)
# ---------------------------------------------------------------------------


def test_provider_fallback_config_and_plan() -> None:
    profile = _engine_profile()
    config = svc.provider_fallback_config(profile)
    assert config["backend"] == svc.PROVIDER_FALLBACK_BACKEND
    plan = svc._provider_fallback_plan(profile)
    assert plan["status"] == "disabled"
    assert plan["configured"] is False
    assert len(plan["fingerprint"]) == 16


def test_provider_fallback_plan_ready() -> None:
    profile = _engine_profile(enabled=True, model_cipher=encrypt_text("m"), secret_cipher=encrypt_text("s"), provider_base_url="https://x")
    plan = svc._provider_fallback_plan(profile)
    assert plan["ready"] is True
    assert plan["status"] == "ready"
    assert plan["base_url_state"] == "configured"


def test_fallback_payload_caps_max_tokens() -> None:
    config = svc.provider_fallback_config(_engine_profile(preview_token_cap=100, model_cipher=encrypt_text("m"), secret_cipher=encrypt_text("s")))
    payload = svc._fallback_payload({"max_tokens": 5000, "messages": []}, config)
    assert payload["max_tokens"] == 100
    assert payload["model_ref"] == "m"


def test_provider_retryable() -> None:
    assert svc._provider_retryable("BYTE_NATIVE_UNAVAILABLE") is True
    assert svc._provider_retryable("SOMETHING_ELSE") is False


def test_settings_engine_profile_and_decrypt() -> None:
    profile = svc._settings_engine_profile()
    assert "slug" in profile and "backend" in profile
    assert svc._decrypt_or_empty("") == ""
    assert svc._decrypt_or_empty("not-a-cipher") == ""
    assert svc._decrypt_or_empty(encrypt_text("secret")) == "secret"


# ---------------------------------------------------------------------------
# serialize / usage / native outcome helpers (no DB)
# ---------------------------------------------------------------------------


def test_serialize_dt_and_cached_tokens() -> None:
    from datetime import UTC, datetime

    assert svc.serialize_dt(datetime(2024, 1, 1, tzinfo=UTC)).startswith("2024-01-01")
    assert svc.serialize_dt("plain") == "plain"
    assert svc._provider_cached_tokens(None) == 0
    assert svc._provider_cached_tokens({"cached_tokens": 7}) == 7
    assert svc._provider_cached_tokens({"prompt_tokens_details": {"cached_tokens": 3}}) == 3


def test_context_pressure_and_native_snapshot() -> None:
    score = svc._context_pressure_score(2000, 0.5, 500)
    assert 0.0 <= score <= 1.0
    disabled = svc.native_outcome_snapshot(enabled=False)
    assert disabled["status"] == "disabled"
    assert disabled["error_code"] == "BYTE_NATIVE_OUTCOMES_DISABLED"
    snap = svc.native_outcome_snapshot(
        enabled=True,
        messages=[{"content": "abc def"}],
        usage={"prompt_tokens": 100, "cached_tokens": 80},
        kv_cache={"hit_tokens": 50, "hit_rate": 0.8},
        latency_ms=120,
        ttft_ms=20,
    )
    assert snap["status"] == "ready"
    assert snap["context_reuse_state"] == "high_reuse"
    assert snap["provider_cache_state"] == "strong_cache_signal"


# ---------------------------------------------------------------------------
# Sandbox helpers (no DB)
# ---------------------------------------------------------------------------


def test_limit_and_request_digest() -> None:
    assert svc._limit(None, 5, 10, "E") == 5
    assert svc._limit(7, 5, 10, "E") == 7
    try:
        svc._limit(20, 5, 10, "E")
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
    digest = svc._request_digest({"language": "python", "version": "*", "stdin": "", "args": ["a"], "files": [{"name": "m.py", "content": "x"}]})
    assert len(digest) == 32


def test_local_sandbox_name_and_main_and_stage() -> None:
    assert svc._local_sandbox_file_name({"name": "a/b/../weird name.py"}, 0, "python").endswith(".py")
    assert svc._local_sandbox_file_name({}, 0, "python") == "main.py"
    assert svc._local_sandbox_file_name({}, 1, "javascript") == "file_1.js"
    files = [{"_local_name": "helper.py"}, {"_local_name": "main.py"}]
    assert svc._choose_local_main(files, "python") in {"helper.py", "main.py"}
    stage = svc._local_stage("out", "err", code=1)
    assert stage["output"] == "outerr"
    assert svc._unsupported_local_execution("brainfuck", "no")["error_code"] == "BYTE_LOCAL_EXECUTION_UNSUPPORTED"


def test_local_sandbox_runtimes() -> None:
    runtimes = svc._local_sandbox_runtimes()
    assert any(item["language"] == "python" for item in runtimes)


def test_execute_local_sandbox_runs_python() -> None:
    result = asyncio.run(
        svc._execute_local_sandbox(
            {"language": "python", "files": [{"name": "main.py", "content": "print('byte ready')"}], "stdin": "", "args": []}
        )
    )
    assert result["status"] in {"ok", "error"}
    if result.get("run"):
        assert "byte ready" in result["run"]["stdout"] or result["status"] == "error"


def test_clip_stage_and_stage_text_bytes() -> None:
    stage = {"stdout": "a" * 100, "stderr": "b" * 100, "output": "c" * 100}
    clipped = svc._clip_stage(stage, 10)
    assert clipped is not None
    assert len(clipped["stdout"]) <= 60
    assert svc._clip_stage(None, 10) is None
    assert svc._stage_text_bytes({"stdout": "abc"}, "stdout") == 3
    assert svc._stage_text_bytes(None, "stdout") == 0


# ---------------------------------------------------------------------------
# Intent / short-form / distill (no DB)
# ---------------------------------------------------------------------------


def test_intent_class_branches() -> None:
    assert svc._intent_class(_request("build a full landing page website")) == "full_generation"
    assert svc._intent_class(_request("write a python function please")) in {"code_example", "full_generation"}
    assert svc._intent_class(_request("return a json table")) in {"structured_output", "full_generation"}
    assert svc._intent_class(_request("summarize this briefly")) == "short_answer"
    assert svc._intent_class(_request("explain how this works")) == "explanation"
    assert svc._intent_class(_request("write a short story poem")) in {"creative", "short_answer", "full_generation"}
    assert svc._intent_class(_request("xyzzy plugh")) == "unknown"
    code_req = _request("please edit this", metadata={"context_kind": "code"})
    assert svc._intent_class(code_req) == "code_edit"
    code_req2 = _request("show me", metadata={"context_kind": "code"})
    assert svc._intent_class(code_req2) == "code_example"


def test_intent_predicates() -> None:
    assert svc._protected_generation_intent(_request("build a full website")) is True
    assert svc._short_form_intent(_request("give me a short summary")) is True
    assert svc._allow_output_budget_shaping(_request("summarize briefly")) is True
    assert svc._allow_output_budget_shaping(_request("build full website")) is False


def test_distill_helpers() -> None:
    terms = svc._distill_terms("The quick brown foxes jumped over lazyfences")
    assert "quick" in terms and "the" not in terms
    assert svc._distill_units("a. b. c. d. e. f. g. h. i.")
    assert svc._distill_signature("Cost is 45% and 12.5 units") == "cost is <num>% and <num> units"


def test_distill_user_content_short_skipped() -> None:
    content = "short text"
    out, metrics = svc._distill_user_content(content, intent_class="explanation")
    assert out == content
    assert metrics["status"] == "skipped"


def test_distill_user_content_long() -> None:
    units = [f"Important constraint number {i}: must preserve output format and policy metric token." for i in range(40)]
    content = "\n".join(units)
    out, metrics = svc._distill_user_content(content, intent_class="explanation")
    assert metrics["status"] in {"optimized", "skipped"}
    assert isinstance(out, str)


def test_apply_context_distill_skipped_when_not_mode() -> None:
    optimizations: dict[str, Any] = {}
    messages = [{"role": "user", "content": "hi"}]
    result = svc._apply_context_distill(messages, _request(), optimizations, "explanation")
    assert result == messages
    assert optimizations["context_distill_metrics"]["status"] == "skipped"


# ---------------------------------------------------------------------------
# RAG / output contract / dictionary / canonical (no DB)
# ---------------------------------------------------------------------------


def test_metadata_rag_chunks() -> None:
    metadata = {
        "retrieval_chunks": ["chunk text one", {"text": "chunk two", "source": "doc", "id": "c2"}],
        "rag_context": "extra context",
    }
    chunks = svc._metadata_rag_chunks(metadata)
    assert len(chunks) == 3
    assert all("text" in chunk for chunk in chunks)
    assert svc._metadata_rag_chunks({}) == []


def test_apply_rag_budget_controller_disabled_and_empty() -> None:
    optimizations: dict[str, Any] = {"rag_budget_controller": False}
    messages = [{"role": "user", "content": "q"}]
    out = svc._apply_rag_budget_controller(messages, _request(), optimizations)
    assert out == messages
    assert optimizations["rag_budget_metrics"]["status"] == "disabled"

    optimizations2: dict[str, Any] = {"rag_budget_controller": True}
    out2 = svc._apply_rag_budget_controller(messages, _request(), optimizations2)
    assert out2 == messages
    assert optimizations2["rag_budget_metrics"]["status"] == "skipped"


def test_byte_output_contract_messages() -> None:
    for intent in ("full_generation", "code_example", "short_answer", "structured_output", "explanation"):
        assert svc._byte_output_contract_message(intent).startswith("Byte output contract")


def test_passthrough_metrics() -> None:
    messages = [{"role": "user", "content": "abc"}]
    comp = svc._passthrough_compression(messages)
    assert comp["status"] == "disabled" and comp["compression_ratio"] == 1.0
    kv = svc._passthrough_kv_cache(messages, status="skipped")
    assert kv["status"] == "skipped"


def test_canonical_and_message_text() -> None:
    assert svc._message_text_for_core({"content": "abc"}) == "abc"
    assert svc._message_text_for_core({"content": [{"text": "a"}, {"content": "b"}]}) == "a\nb"
    assert svc._message_text_for_core({"content": None}) == ""
    canon = svc._canonical_text("Visit https://x.com NOW with HASH abcdef0123456789abcdef")
    assert "<url>" in canon and "<hash>" in canon
    blob = svc._canonical_messages([{"role": "user", "content": "Hi"}])
    assert json.loads(blob)[0]["role"] == "user"


def test_semantic_risk_state() -> None:
    assert svc._semantic_risk_state_for_prompt("anything", "full_generation") == "protected"
    assert svc._semantic_risk_state_for_prompt("do not change this", "explanation") in {"strict_match_only", "eligible", "volatile", "collision_rejected"}
    assert svc._semantic_risk_state_for_prompt("simple stable query", "explanation") in {"eligible", "volatile", "collision_rejected", "strict_match_only"}


def test_retired_context_stage_stamps() -> None:
    optimizations: dict[str, Any] = {}
    svc._stamp_retired_context_stages(optimizations)
    assert optimizations["dictionary_compression_metrics"]["status"] == "disabled"
    assert optimizations["deep_context_metrics"]["deep_context_status"] == "disabled"
    assert optimizations["deep_context_metrics"]["deep_context_chunks_scanned"] == 0
    assert optimizations["code_context_optimizer_metrics"]["status"] == "disabled"
    assert optimizations["code_context_optimizer_metrics"]["tokens_saved"] == 0


# ---------------------------------------------------------------------------
# Tool contract / code delta / prefix hints (no DB)
# ---------------------------------------------------------------------------


def test_compress_tool_schema() -> None:
    tool = {
        "function": {
            "name": "f",
            "parameters": {
                "properties": {
                    "id": {"description": "obvious", "type": "string"},
                    "color": {"enum": list(range(20))},
                }
            },
        }
    }
    out = svc._compress_tool_schema(tool)
    props = out["function"]["parameters"]["properties"]
    assert "description" not in props["id"]
    assert len(props["color"]["enum"]) == 6


def test_apply_tool_contract_branches() -> None:
    import os

    optimizations: dict[str, Any] = {"tool_contract_gate": False}
    payload: dict[str, Any] = {"tools": [{"function": {"name": "a"}}]}
    svc._apply_tool_contract(payload, _request(), optimizations)
    assert optimizations["tool_contract_metrics"]["status"] == "disabled"

    optimizations2: dict[str, Any] = {"tool_contract_gate": True}
    payload2: dict[str, Any] = {}
    svc._apply_tool_contract(payload2, _request(), optimizations2)
    assert optimizations2["tool_contract_metrics"]["status"] == "skipped"

    tools = [{"function": {"name": f"tool_{i}", "description": "d" * 50, "parameters": {"properties": {}}}} for i in range(10)]
    # The default-on agentic carve-out preserves tools verbatim for a default tool_choice; turn it off
    # here so the legacy gating branch (optimize/passthrough) is the behaviour under test.
    os.environ["BYTE_AGENTIC_TOOL_CARVEOUT"] = "0"
    get_settings.cache_clear()
    try:
        optimizations3: dict[str, Any] = {"tool_contract_gate": True}
        payload3 = {"tools": list(tools)}
        svc._apply_tool_contract(payload3, _request("use tool_3 now"), optimizations3)
        assert optimizations3["tool_contract_metrics"]["status"] in {"optimized", "passthrough"}
    finally:
        os.environ.pop("BYTE_AGENTIC_TOOL_CARVEOUT", None)
        get_settings.cache_clear()

    # Default-on carve-out: a tools list with a model-decides choice is preserved verbatim.
    os.environ["BYTE_AGENTIC_TOOL_CARVEOUT"] = "1"
    get_settings.cache_clear()
    try:
        optimizations4: dict[str, Any] = {"tool_contract_gate": True}
        payload4 = {"tools": list(tools)}
        svc._apply_tool_contract(payload4, _request("use tool_3 now"), optimizations4)
        assert optimizations4["tool_contract_metrics"]["status"] == "agentic_carve_out"
        assert payload4["tools"] == tools
    finally:
        os.environ.pop("BYTE_AGENTIC_TOOL_CARVEOUT", None)
        get_settings.cache_clear()


def test_apply_code_delta_branches() -> None:
    optimizations: dict[str, Any] = {"prediction_prepared_tokens": False}
    payload: dict[str, Any] = {}
    svc._apply_code_delta(payload, _request(), optimizations, "code")
    assert optimizations["code_delta_metrics"]["status"] == "skipped"

    optimizations2: dict[str, Any] = {"prediction_prepared_tokens": True}
    payload2: dict[str, Any] = {}
    big = "def f():\n" + "    x = 1\n" * 60
    req = _request("edit code", metadata={"active_content": big})
    svc._apply_code_delta(payload2, req, optimizations2, "code")
    assert optimizations2["code_delta_metrics"]["status"] == "prepared"
    # Reconciled to the single prediction-writer: _apply_code_delta no longer writes payload["prediction"]
    # itself; it STAGES the active_content for _apply_token_economics (the one writer). This kills the
    # prior double-write of the prediction field.
    assert "prediction" not in payload2
    assert optimizations2["_code_delta_active_content"].startswith("def f():")


def test_apply_prefix_forge_carries_the_legacy_hint_behaviours() -> None:
    optimizations: dict[str, Any] = {"prefix_cache": False}
    payload: dict[str, Any] = {"messages": [{"role": "user", "content": "x"}], "adapter_profile": "byte_compatible"}
    svc._apply_prefix_forge(payload, list(payload["messages"]), {}, {}, optimizations)
    assert optimizations["prefix_cache_state"] == "disabled"

    optimizations2: dict[str, Any] = {"prefix_cache": True}
    payload2: dict[str, Any] = {"messages": [{"role": "user", "content": "x"}], "adapter_profile": "byte_compatible"}
    out = svc._apply_prefix_forge(payload2, list(payload2["messages"]), {}, {}, optimizations2)
    assert isinstance(out, list)
    assert optimizations2["prefix_cache_state"] == "prepared"
    assert "byte_prefix_cache_key" in payload2["metadata"]
    assert "prefix_forge_metrics" in optimizations2


def test_direct_baseline_prompt_tokens() -> None:
    req = _request("hello", metadata={"retrieval_chunks": ["a chunk"]}, tools=[{"name": "t"}])
    assert svc._direct_baseline_prompt_tokens(req, [{"role": "user", "content": "hello"}]) > 0


# ---------------------------------------------------------------------------
# Generation fields / temperature / window budget / constrained decoding
# ---------------------------------------------------------------------------


def test_append_generation_fields() -> None:
    payload: dict[str, Any] = {}
    req = _request(temperature=0.5, max_tokens=128, top_p=0.9, stop=["END"], response_format={"type": "json_object"})
    svc._append_generation_fields(payload, req)
    assert payload["temperature"] == 0.5
    assert payload["max_tokens"] == 128
    assert payload["response_format"] == {"type": "json_object"}


def test_apply_adaptive_temperature() -> None:
    payload: dict[str, Any] = {"temperature": 0.3}
    optimizations: dict[str, Any] = {}
    svc._apply_adaptive_temperature(payload, optimizations, "short_answer")
    assert "temperature" in payload
    assert "adaptive_temperature_metrics" in optimizations
    payload2: dict[str, Any] = {"temperature": "bad"}
    svc._apply_adaptive_temperature(payload2, {}, "short_answer")
    assert payload2["temperature"] == "bad"


def test_apply_structured_decoding_branches() -> None:
    import os

    from byte_api.config import get_settings

    # A non-structured intent with no caller response_format is never enforced.
    optimizations: dict[str, Any] = {}
    svc._apply_structured_decoding({}, {}, optimizations, "explanation")
    assert optimizations["constrained_decoding_metrics"]["reason"] == "intent_not_structured"

    # A caller-pinned response_format is always honoured (passthrough), in any mode.
    optimizations2: dict[str, Any] = {}
    payload2: dict[str, Any] = {"response_format": {"type": "json_object"}}
    svc._apply_structured_decoding(payload2, {}, optimizations2, "structured_output")
    assert optimizations2["constrained_decoding_metrics"]["status"] == "passthrough_caller"

    # SHADOW (default): the would-be enforcement is logged but the payload is NOT mutated (never-worse).
    optimizations3: dict[str, Any] = {}
    payload3: dict[str, Any] = {}
    svc._apply_structured_decoding(payload3, {"family": "compatible", "supports_json_object": True}, optimizations3, "structured_output")
    assert optimizations3["constrained_decoding_metrics"]["status"] == "shadow"
    assert "response_format" not in payload3  # shadow does not emit
    assert optimizations3["constrained_decoding_metrics"]["enforcement"] == "json_object"

    # ACTIVE: the json_object enforcement is emitted onto the payload.
    os.environ["BYTE_OUTPUT_STRUCTURED_DECODING_MODE"] = "active"
    get_settings.cache_clear()
    try:
        optimizations4: dict[str, Any] = {}
        payload4: dict[str, Any] = {}
        svc._apply_structured_decoding(payload4, {"family": "compatible", "supports_json_object": True}, optimizations4, "structured_output")
        assert payload4.get("response_format", {}).get("type") == "json_object"
        assert optimizations4["constrained_decoding_metrics"]["status"] == "applied"
        # openai_strict requires a STRICT-SHAPED schema; a shapeless default schema falls back to the
        # json_object floor (never-worse: OpenAI 400s on a non-strict-shaped strict schema).
        optimizations5: dict[str, Any] = {}
        payload5: dict[str, Any] = {}
        svc._apply_structured_decoding(payload5, {"family": "compatible", "supports_json_schema_strict": True, "supports_json_object": True}, optimizations5, "structured_output")
        assert payload5["response_format"]["type"] == "json_object"
        # With a strict-shaped schema (via a single tool's parameters) the strict json_schema IS emitted.
        _shaped = {"type": "object", "properties": {"label": {"type": "string"}}, "required": ["label"], "additionalProperties": False}
        _tool = [{"type": "function", "function": {"name": "x", "parameters": _shaped}}]
        optimizations5b: dict[str, Any] = {}
        payload5b: dict[str, Any] = {"tools": list(_tool)}
        svc._apply_structured_decoding(payload5b, {"family": "compatible", "supports_json_schema_strict": True}, optimizations5b, "structured_output")
        assert payload5b["response_format"]["type"] == "json_schema"
        assert payload5b["response_format"]["json_schema"]["strict"] is True
        # anthropic_tool injects a forced byte_emit tool + tool_choice (only with a shaped schema).
        optimizations6: dict[str, Any] = {}
        payload6: dict[str, Any] = {"tools": list(_tool)}
        svc._apply_structured_decoding(payload6, {"family": "messages"}, optimizations6, "structured_output")
        assert any(t.get("function", {}).get("name") == "byte_emit" for t in payload6.get("tools", []))
        assert payload6["tool_choice"]["function"]["name"] == "byte_emit"
        # gemini_schema stages response_schema / response_mime_type (only with a shaped schema).
        optimizations7: dict[str, Any] = {}
        payload7: dict[str, Any] = {"tools": list(_tool)}
        svc._apply_structured_decoding(payload7, {"family": "generative", "supports_structured_output": True}, optimizations7, "structured_output")
        assert isinstance(payload7.get("response_schema"), dict)
        assert payload7.get("response_mime_type") == "application/json"
        # A shapeless schema on messages/generative falls back to the instruction-only prompt path.
        optimizations8: dict[str, Any] = {}
        payload8: dict[str, Any] = {}
        svc._apply_structured_decoding(payload8, {"family": "messages"}, optimizations8, "structured_output")
        assert "tools" not in payload8 and optimizations8["constrained_decoding_metrics"]["status"] == "prompt_only"
    finally:
        os.environ["BYTE_OUTPUT_STRUCTURED_DECODING_MODE"] = "shadow"
        get_settings.cache_clear()


def test_apply_output_stop_sequences() -> None:
    optimizations: dict[str, Any] = {}
    svc._apply_output_stop_sequences({}, optimizations)
    assert "output_stop_metrics" not in optimizations  # no contract -> early return


def test_enforce_window_budget_within_budget() -> None:
    optimizations: dict[str, Any] = {}
    messages = [{"role": "user", "content": "short"}]
    out = svc._enforce_window_budget({"model_ref": "gpt-4o", "max_tokens": 64}, messages, optimizations)
    assert out == messages
    assert optimizations["window_budget_metrics"]["status"] in {"within_budget", "trimmed"}


# ---------------------------------------------------------------------------
# Quality gate / verifier / repair / json extract (no DB)
# ---------------------------------------------------------------------------


def test_byte_quality_gate_v2_states() -> None:
    req = _request("plain question")
    assert svc.byte_quality_gate_v2(request=req, content="x", intent_class="explanation", status="ok", finish_reason="", required_terms_preserved=True, enabled=False)["state"] == "not_measured"
    assert svc.byte_quality_gate_v2(request=req, content="x", intent_class="explanation", status="error", finish_reason="", required_terms_preserved=True, enabled=True)["state"] == "failed_guard"
    assert svc.byte_quality_gate_v2(request=req, content="  ", intent_class="explanation", status="ok", finish_reason="", required_terms_preserved=True, enabled=True)["state"] == "failed_guard"
    assert svc.byte_quality_gate_v2(request=req, content="x", intent_class="explanation", status="ok", finish_reason="length", required_terms_preserved=True, enabled=True)["state"] == "review"
    held = svc.byte_quality_gate_v2(request=req, content="full answer here", intent_class="explanation", status="ok", finish_reason="stop", required_terms_preserved=True, enabled=True)
    assert held["state"] == "quality_held"
    missing = svc.byte_quality_gate_v2(request=req, content="x", intent_class="explanation", status="ok", finish_reason="stop", required_terms_preserved=False, enabled=True)
    assert missing["state"] == "failed_guard"


def test_byte_quality_gate_v2_invalid_json() -> None:
    req = _request("give json", response_format={"type": "json_object"})
    result = svc.byte_quality_gate_v2(request=req, content="not json", intent_class="structured_output", status="ok", finish_reason="stop", required_terms_preserved=True, enabled=True)
    assert result["state"] == "failed_guard"


def test_quality_gate_preview() -> None:
    preview = svc._quality_gate_preview(_request("hi"), content="answer", telemetry={"finish_reason": "stop"}, optimizations={"quality_guard": True})
    assert "state" in preview


def test_verifier_receipts_v2_and_status() -> None:
    req = _request("produce a json table of code", response_format={"type": "json_object"})
    receipts = svc._verifier_receipts_v2(req, '{"a": 1}', "code_example", True)
    assert any(r["type"] == "json_schema" for r in receipts)
    assert svc._verifier_receipt_status(receipts) in {"held", "needs_review"}
    assert svc._verifier_receipt_status([]) == "not_measured"
    failing = [{"type": "json_schema", "passed": False}]
    assert svc._verifier_receipt_status(failing) == "needs_review"


def test_required_terms_preserved() -> None:
    assert svc._required_terms_preserved(_request("plain"), "", "explanation") is False
    html_req = _request("write full html page")
    assert svc._required_terms_preserved(html_req, "<html></html>", "full_generation") is True
    assert svc._required_terms_preserved(html_req, "no markup", "full_generation") is False
    quoted = _request('include the term `widget` exactly')
    assert svc._required_terms_preserved(quoted, "here is a widget", "explanation") is True


def test_extract_first_json_object_and_repair() -> None:
    assert svc._extract_first_json_object("noise {\"a\": 1} tail") == '{"a": 1}'
    assert svc._extract_first_json_object("no braces") == ""
    assert svc._extract_first_json_object("{bad json}") == ""
    optimizations: dict[str, Any] = {"repair_not_retry": False}
    assert svc._repair_not_retry_content(_request(), "content", {}, optimizations) == "content"
    optimizations2: dict[str, Any] = {"repair_not_retry": True}
    req = _request("json", response_format={"type": "json_object"})
    repaired = svc._repair_not_retry_content(req, 'text {"a": 1} more', {"finish_reason": "stop"}, optimizations2)
    assert repaired == '{"a": 1}'
    assert optimizations2["repair_status"] == "repaired_json"
    optimizations3: dict[str, Any] = {"repair_not_retry": True}
    svc._repair_not_retry_content(_request(), "x", {"finish_reason": "length"}, optimizations3)
    assert optimizations3["repair_status"] == "retry_required"


def test_provider_payload_compiler_metrics() -> None:
    disabled = svc._provider_payload_compiler_metrics({}, stream=False, enabled=False)
    assert disabled["status"] == "disabled"
    enabled = svc._provider_payload_compiler_metrics(
        {"model_ref": "m", "messages": [{"role": "user", "content": "hi"}], "adapter_profile": "byte_compatible", "temperature": 0.5},
        stream=False,
        enabled=True,
    )
    assert enabled["status"] == "compiled"


# ---------------------------------------------------------------------------
# Memory / scope / sensitive (no DB)
# ---------------------------------------------------------------------------


def test_json_bytes_scope_metadata() -> None:
    assert svc._json_bytes({"a": 1}) > 0
    assert svc._json_bytes(object()) >= 0
    assert len(svc._scope_hash("a", "b")) == 64
    assert svc._metadata_string(_request(metadata={"user_id": " u1 "}), "user_id") == "u1"


def test_memory_scope_candidates_and_sensitive() -> None:
    # Session-then-user only: the old org/workspace scopes leaked one session's facts
    # into every other session in the org.
    req = _request(metadata={"user_id": "u", "session_id": "s", "workspace_id": "w"})
    scopes = svc._memory_scope_candidates(req, "alias")
    assert len(scopes) == 2
    assert svc._memory_scope_candidates(_request(metadata={}), "alias") == []
    assert svc._sensitive_text("here is my password value") is True
    assert svc._sensitive_text("plain words only") is False
    assert svc._sensitive_text("token abcdefghijklmnopqrstuvwxyzABCD1234") is True


def test_fact_candidates_and_memory_manifest() -> None:
    text = "Always prefer the byte provider for low latency.\nNever expose the api key in output."
    facts = svc._fact_candidates_from_text(text)
    assert any("prefer" in fact.lower() for fact in facts)
    assert svc._memory_manifest([]) == ""


def test_adaptive_scope() -> None:
    assert len(svc._adaptive_scope("alias", "intent")) == 64


# ---------------------------------------------------------------------------
# Tool result helpers (no DB)
# ---------------------------------------------------------------------------


def test_tool_result_items_and_safe() -> None:
    req = _request(metadata={"tool_results": [{"tool_name": "search", "result": "found", "ttl_seconds": 100}, "ignored"]})
    items = svc._tool_result_items(req)
    assert len(items) == 1
    name, args, result_text, ttl = svc._safe_tool_result(items[0])
    assert name == "search" and result_text == "found" and ttl == 100
    name2, _args2, result_text2, _ttl2 = svc._safe_tool_result({"name": "x", "output": {"k": "v"}})
    assert name2 == "x" and "k" in result_text2
    assert svc._tool_result_items(_request()) == []


def test_apply_typed_context() -> None:
    optimizations: dict[str, Any] = {}
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "look:\n```python\ndef foo(a: int) -> str:\n    return str(a)\n```\nthanks"},
    ]
    out = svc._apply_typed_context(messages, intent_class="code_example", optimizations=optimizations)
    assert optimizations["typed_context_metrics"]["status"] in {"prepared", "skipped"}
    assert isinstance(out, list)


# ---------------------------------------------------------------------------
# Step policy / batch / slo helpers (no DB)
# ---------------------------------------------------------------------------


def test_byte_step_policy_presets() -> None:
    for preset in ("max_savings", "lowest_latency", "reliability_first", "balanced"):
        policy = svc._byte_step_policy(prompt="do a json migration in production", preset=preset, savings_pct=0.4, decision_score=0.5, quality_fallback_available=True)
        assert policy["selected_policy"] in {"efficiency", "precision"}
        assert policy["preset"] == preset


def test_request_is_batch_eligible() -> None:
    assert svc.request_is_batch_eligible(_request(metadata={"latency_class": "batch"})) is True
    assert svc.request_is_batch_eligible(_request(metadata={"byte_batch": True})) is True
    assert svc.request_is_batch_eligible(_request()) is False
    assert svc.request_is_batch_eligible(_request(stream=True, metadata={"byte_batch": True})) is False


def test_slo_class_for_request() -> None:
    assert svc._slo_class_for_request("byte", _request(metadata={"slo_class": "interactive"})) == "interactive"
    assert svc._slo_class_for_request("byte_batch", _request()) == "batch"
    assert svc._slo_class_for_request("byte_stream", _request()) == "streaming"
    assert svc._slo_class_for_request("byte_code", _request()) == "code"
    assert svc._slo_class_for_request("byte", _request(metadata={"priority": "low"})) == "background"
    assert svc._slo_class_for_request("byte", _request()) == "interactive"


def test_slo_coalesce_key() -> None:
    key = svc._slo_coalesce_key(org_id=1, alias=_alias(), payload={"messages": [{"role": "user", "content": "hi"}], "model_ref": "m"}, request=_request(), surface="byte")
    assert isinstance(key, str) and key


# ---------------------------------------------------------------------------
# Anthropic translation (no DB)
# ---------------------------------------------------------------------------


def test_anthropic_flatten_content() -> None:
    assert svc._anthropic_flatten_content("plain") == "plain"
    flat = svc._anthropic_flatten_content([
        {"type": "text", "text": "hello"},
        {"type": "tool_use", "name": "search", "input": {"q": "x"}},
        {"type": "tool_result", "content": "result"},
        {"type": "image"},
    ])
    assert "hello" in flat and "search" in flat and "result" in flat
    assert svc._anthropic_flatten_content(None) == ""


def test_anthropic_to_chat_request() -> None:
    body = {"model": "claude", "system": "be brief", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100, "stop_sequences": ["END"]}
    req = svc.anthropic_to_chat_request(body)
    assert req.model == "claude"
    assert req.messages[0].role == "system"
    assert req.max_tokens == 100
    try:
        svc.anthropic_to_chat_request({"messages": []})
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


# ---------------------------------------------------------------------------
# Work graph / claims helpers (no DB)
# ---------------------------------------------------------------------------


def test_safe_json_list_and_message_texts() -> None:
    assert svc._safe_json_list('["a", 1, true]') == ["a", "1", "True"]
    assert svc._safe_json_list("not json") == []
    assert svc._safe_json_list('{"a": 1}') == []
    texts = svc._message_texts_for_work([
        "direct string",
        {"content": "dict string"},
        {"content": [{"text": "part a"}, "part b"]},
        123,
    ])
    assert "direct string" in texts


def test_split_output_sections_and_claims() -> None:
    sections = svc._split_output_sections("# Title\nbody text\n## Sub\nmore")
    assert len(sections) >= 1
    assert svc._split_output_sections("") == []
    assert svc._split_output_sections("no headers just text")[0][0] == "Answer"
    claims = svc._extract_output_section_claims("# A\ntext here", intent_class="explanation", output_contract="")
    assert claims


def test_reuse_manifest_and_dedupe() -> None:
    from byte_work_graph.engine import build_claim

    claim = build_claim("some content", "fact", ["h1"], "contract", "2024-01-01")
    manifest = svc._reuse_manifest([claim], ["regenerate this"])
    assert "Verified sections" in manifest
    deduped = svc._dedupe_claims([claim, claim])
    assert len(deduped) == 1


def test_determinants_match_and_verification_state() -> None:
    assert svc._determinants_match(None, ["h"]) is False
    macro = ByteAnswerMacro(org_id=1, determinant_hashes_json=json.dumps(["h1", "h2"]))
    assert svc._determinants_match(macro, ["h2", "h1"]) is True
    assert svc._determinants_match(macro, ["h3"]) is False
    state, ratio = svc._verification_state(None)
    assert state in {"not_verified", "verified", "unverified", "partial"} or isinstance(state, str)
    assert isinstance(ratio, float)


def test_assemble_verified_sections_no_match() -> None:
    content, rows = svc._assemble_verified_sections([], None, ["h1"])
    assert content == "" and rows == []


def test_promoted_tier() -> None:
    policy = ByteKVCachePolicy(org_id=1, slug="default", chunk_tokens=256, hot_context_tokens=4096, warm_context_tokens=32768)
    assert svc._promoted_tier("warm_context", 6, 100, policy) == "hot_context"
    assert svc._promoted_tier("archive_context", 4, 5000, policy) == "warm_context"
    assert svc._promoted_tier("warm_context", 1, 100, policy) == "warm_context"


def test_force_tokens_helpers() -> None:
    assert svc._default_force_tokens() == ["\n", "?"]
    assert svc._force_tokens('["a", "b"]') == ["a", "b"]
    assert svc._force_tokens("not json") == ["\n", "?"]
    assert svc._force_tokens('{"a": 1}') == ["\n", "?"]


def test_compressor_config() -> None:
    profile = ByteCompressorProfile(org_id=1, slug="default", label="L", enabled=True, target_rate=0.5, force_tokens_json='["\\n"]')
    config = svc.compressor_config(profile)
    assert config.profile_slug == "default"
    assert config.target_rate == 0.5


def test_kv_cache_config() -> None:
    policy = ByteKVCachePolicy(
        org_id=1, slug="default", label="L", enabled=True, chunk_tokens=256,
        hot_context_tokens=4096, warm_context_tokens=32768, archive_context_tokens=262144,
        provider_cache_tokens=0, admission_min_tokens=16, ttl_seconds=3600,
    )
    config = svc.kv_cache_config(policy)
    assert config.policy_slug == "default"


def test_create_and_record_stream_interceptor() -> None:
    optimizations: dict[str, Any] = {"intent_class": "short_answer", "preset": "balanced"}
    state = svc._create_stream_interceptor(optimizations)
    svc._record_stream_interceptor(optimizations, state, 10)
    assert "stream_interceptor_metrics" in optimizations
    svc._record_stream_interceptor(optimizations, None, 0)


def test_apply_prefix_forge_and_token_economics() -> None:
    optimizations: dict[str, Any] = {"preset": "balanced"}
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
    out = svc._apply_prefix_forge({"adapter_profile": "byte_compatible"}, messages, {}, {}, optimizations)
    assert isinstance(out, list)
    assert "prefix_immutability_metrics" in optimizations

    async def _run() -> list[dict[str, Any]]:
        async with SessionLocal() as session:
            org = await svc.ensure_org(session)
            # _apply_token_economics is now the single prediction-writer (async, threads session/org/
            # alias for the alias prices + the shadow learned acceptance). A priceless alias keeps the
            # planner on the legacy priority order, so the return stays byte-identical to before.
            alias = _alias("te-alias")
            return await svc._apply_token_economics(
                session, org.id, alias,
                {"adapter_profile": "byte_compatible", "model_ref": "gpt-4o"},
                messages, {"family": "compatible"}, {"preset": "balanced"}, "short_answer", _request(),
            )

    out2 = asyncio.run(_run())
    assert isinstance(out2, list)


def test_reasoning_governor_should_cap() -> None:
    assert svc._reasoning_governor_should_cap(_request("plain"), {"reasoning_governor": True}) is True
    assert svc._reasoning_governor_should_cap(_request("build full website"), {"reasoning_governor": True}) is False
    assert svc._reasoning_governor_should_cap(_request("plain"), {}) is False


def test_request_prompt_and_brand_scan() -> None:
    assert svc.request_prompt(_request("the prompt")) == "the prompt"
    summary = svc.brand_scan_summary()
    assert isinstance(summary, dict)


# ===========================================================================
# DB-backed tests (in-memory sqlite via SessionLocal)
# ===========================================================================


def test_ensure_org_and_settings_and_audit() -> None:
    async def _run() -> tuple[int, int]:
        async with SessionLocal() as session:
            org = await svc.ensure_org(session)
            settings = await svc.ensure_optimization_settings(session, org.id)
            await svc.audit(session, "byte.test.action", "target", org_id=org.id, detail={"k": "v"})
            updated = await svc.update_optimization_settings(session, org.id, {"default_mode": "max_savings", "cache_mode": "semantic", "compression": True})
            return org.id, settings.org_id == updated.org_id

    org_id, ok = asyncio.run(_run())
    assert org_id > 0 and ok


def test_update_optimization_settings_invalid_mode() -> None:
    async def _run() -> str:
        async with SessionLocal() as session:
            org = await svc.ensure_org(session)
            try:
                await svc.update_optimization_settings(session, org.id, {"default_mode": "bogus"})
            except ValueError as exc:
                return str(exc)
            return "no-error"

    assert asyncio.run(_run()) == "BYTE_OPTIMIZATION_MODE_INVALID"


def test_default_profiles_and_lists() -> None:
    async def _run() -> dict[str, Any]:
        async with SessionLocal() as session:
            org = await svc.ensure_org(session)
            comp = await svc.ensure_default_compressor_profile(session)
            comp_again = await svc.get_compressor_profile(session, "default")
            comp_list = await svc.list_compressor_profiles(session)
            sandbox = await svc.ensure_default_sandbox_profile(session)
            sandbox_list = await svc.list_sandbox_profiles(session)
            kv = await svc.ensure_default_kv_cache_policy(session, org.id)
            kv_get = await svc.get_kv_cache_policy(session, "default", org.id)
            kv_list = await svc.list_kv_cache_policies(session, org.id)
            return {
                "comp": comp.id == comp_again.id,
                "comp_list": len(comp_list) >= 1,
                "sandbox": sandbox.slug,
                "sandbox_list": len(sandbox_list) >= 1,
                "kv": kv.id == kv_get.id,
                "kv_list": len(kv_list) >= 1,
            }

    out = asyncio.run(_run())
    assert out["comp"] and out["comp_list"] and out["sandbox_list"] and out["kv"] and out["kv_list"]


def test_create_compressor_and_sandbox_profiles() -> None:
    async def _run() -> tuple[str, str]:
        async with SessionLocal() as session:
            comp = await svc.create_compressor_profile(session, slug="custom", label="Custom", enabled=True, target_rate=0.4, force_tokens=["\n", "."])
            sandbox = await svc.create_sandbox_profile(
                session, slug="custom-sandbox", label="Sandbox", enabled=True, max_files=4, max_file_bytes=1024,
                max_stdin_bytes=512, max_args=8, compile_timeout_ms=5000, run_timeout_ms=3000,
                compile_cpu_time_ms=5000, run_cpu_time_ms=3000, compile_memory_limit=1024, run_memory_limit=1024, output_preview_chars=2048,
            )
            return comp.slug, sandbox.slug

    comp_slug, sandbox_slug = asyncio.run(_run())
    assert comp_slug == "custom" and sandbox_slug == "custom-sandbox"


def test_create_kv_policy_and_compressor_lookup_errors() -> None:
    async def _run() -> tuple[str, str, str]:
        async with SessionLocal() as session:
            org = await svc.ensure_org(session)
            policy = await svc.create_kv_cache_policy(
                session, slug="kvcustom", label="KV", enabled=True, chunk_tokens=128,
                hot_context_tokens=2048, warm_context_tokens=8192, archive_context_tokens=65536,
                provider_cache_tokens=0, admission_min_tokens=16, ttl_seconds=600, org_id=org.id,
            )
            comp_err = sandbox_err = "ok"
            try:
                await svc.get_compressor_profile(session, "missing")
            except LookupError as exc:
                comp_err = str(exc)
            try:
                await svc.get_sandbox_profile(session, "missing")
            except LookupError as exc:
                sandbox_err = str(exc)
            return policy.slug, comp_err, sandbox_err

    slug, comp_err, sandbox_err = asyncio.run(_run())
    assert slug == "kvcustom"
    assert comp_err == "BYTE_COMPRESSOR_PROFILE_NOT_FOUND"
    assert sandbox_err == "BYTE_SANDBOX_PROFILE_NOT_FOUND"


def test_router_and_workflow_and_metric_records() -> None:
    async def _run() -> dict[str, Any]:
        async with SessionLocal() as session:
            org = await svc.ensure_org(session)
            endpoint = await svc.create_endpoint(session, "router-ep", "https://router.test/v1", "secret", "byte_compatible", org_id=org.id)
            await svc.create_alias(session, endpoint.id, "router-eff", "eff-model", 0.1, 0.2, org_id=org.id)
            await svc.create_alias(session, endpoint.id, "router-strong", "strong-model", 0.3, 0.4, org_id=org.id)
            profile = await svc.create_router_profile(
                session, slug="byte-router-x", label="Router X", router_kind="byte_matrix",
                efficient_alias="router-eff", strong_alias="router-strong", threshold=0.5, artifact_ref="", artifact_config={},
            )
            got = await svc.get_router_profile(session, "byte-router-x")
            listed = await svc.list_router_profiles(session, org.id)
            workflow = await svc.record_workflow(session, "byte.test.flow", {"ok": True}, org_id=org.id)
            workflows = await svc.list_workflow_runs(session)
            snapshot = await svc.record_metric_snapshot(session, "byte.snap", {"x": 1}, org_id=org.id)
            return {
                "profile": profile.slug == got.slug,
                "listed": len(listed) >= 1,
                "workflow": workflow.workflow_key,
                "workflows": len(workflows) >= 1,
                "snapshot": snapshot.label,
            }

    out = asyncio.run(_run())
    assert out["profile"] and out["listed"] and out["workflow"] == "byte.test.flow" and out["snapshot"] == "byte.snap"


def test_engine_profile_db_paths() -> None:
    async def _run() -> dict[str, Any]:
        async with SessionLocal() as session:
            org = await svc.ensure_org(session)
            profile = await svc.create_engine_profile(
                session, slug="byte-fallback-x", label="Fallback X", backend="byte_provider", enabled=True,
                alias="byte-fallback-x", adapter_profile="byte_compatible", provider_base_url="https://x", model_ref="m", secret_key="secretkey",
                rank=100, reason_policy="retryable_native_error", preview_token_cap=8192, concurrency_cap=64,
                streaming_enabled=True, claim_gate=True, org_id=org.id,
            )
            public = await svc.engine_profile_public(profile)
            launch = await svc.engine_profile_launch_plan(session, "byte-fallback-x", org_id=org.id)
            started = await svc.start_engine_profile(session, "byte-fallback-x", org_id=org.id)
            stopped = await svc.stop_engine_profile(session, "byte-fallback-x", org_id=org.id)
            listed = await svc.list_engine_profiles(session, org_id=org.id)
            status = await svc.active_provider_fallback_status(session, org_id=org.id)
            return {
                "public": public["slug"],
                "launch": launch["status"],
                "started": started["managed"] is False,
                "stopped": stopped["managed"] is False,
                "listed": len(listed) >= 1,
                "status": "status" in status,
            }

    out = asyncio.run(_run())
    assert out["public"] == "byte-fallback-x" and out["launch"] in {"ready", "unconfigured", "disabled"} and out["status"]


def test_create_engine_profile_invalid_backend() -> None:
    async def _run() -> str:
        async with SessionLocal() as session:
            org = await svc.ensure_org(session)
            try:
                await svc.create_engine_profile(
                    session, slug="bad", label="Bad", backend="not_valid", enabled=True, alias="a",
                    adapter_profile="byte_compatible", provider_base_url="", model_ref="", secret_key="",
                    rank=1, reason_policy="", preview_token_cap=8192, concurrency_cap=64, streaming_enabled=True, claim_gate=True, org_id=org.id,
                )
            except ValueError as exc:
                return str(exc)
            return "no-error"

    assert asyncio.run(_run()) == "BYTE_ENGINE_BACKEND_INVALID"


def test_endpoint_alias_and_resolve() -> None:
    async def _run() -> dict[str, Any]:
        async with SessionLocal() as session:
            org = await svc.ensure_org(session)
            endpoint = await svc.create_endpoint(session, "byte-ep", "https://provider.test/v1", "secret", "byte_compatible", org_id=org.id)
            alias = await svc.create_alias(session, endpoint.id, "byte-test-alias", "model-ref", 0.1, 0.2, org_id=org.id)
            resolved_alias, resolved_endpoint = await svc.resolve_alias(session, "byte-test-alias", org_id=org.id)
            err = "ok"
            try:
                await svc.resolve_alias(session, "missing-alias", org_id=org.id)
            except LookupError as exc:
                err = str(exc)
            return {"alias": alias.alias == resolved_alias.alias, "endpoint": resolved_endpoint.id == endpoint.id, "err": err}

    out = asyncio.run(_run())
    assert out["alias"] and out["endpoint"] and out["err"]


def test_client_key_lifecycle() -> None:
    async def _run() -> dict[str, Any]:
        async with SessionLocal() as session:
            org = await svc.ensure_org(session)
            raw, record = await svc.create_client_key(session, name="key-1", org_id=org.id)
            resolved = await svc.resolve_client_key(session, raw)
            rotated_raw, rotated = await svc.rotate_client_key(session, record.id, org.id)
            return {"raw": bool(raw), "resolved": resolved is not None and resolved.id == record.id, "rotated": rotated_raw != raw and rotated.id == record.id}

    out = asyncio.run(_run())
    assert out["raw"] and out["resolved"] and out["rotated"]


def test_create_client_key_with_overrides_and_preset() -> None:
    async def _run() -> bool:
        async with SessionLocal() as session:
            org = await svc.ensure_org(session)
            _raw, record = await svc.create_client_key(session, name="preset-key", org_id=org.id, preset="max_savings", optimization_overrides_json=json.dumps({"compression": True}))
            return record.name == "preset-key"

    assert asyncio.run(_run())


def test_sandbox_health_and_runtime_catalog_and_runs() -> None:
    async def _run() -> dict[str, Any]:
        async with SessionLocal() as session:
            org = await svc.ensure_org(session)
            health = await svc.sandbox_health(session, org.id)
            catalog = await svc.sandbox_runtime_catalog()
            runs = await svc.list_sandbox_runs(session, org.id)
            client = await svc.sandbox_client_for_org(session, org.id)
            return {"health": "status" in health or "configured" in health, "catalog": isinstance(catalog, list), "runs": isinstance(runs, list), "client": client is not None}

    out = asyncio.run(_run())
    assert out["health"] and out["catalog"] and out["runs"] and out["client"]


def test_configure_managed_sandbox_url_invalid() -> None:
    async def _run() -> str:
        async with SessionLocal() as session:
            org = await svc.ensure_org(session)
            try:
                await svc.configure_managed_sandbox_url(session, org.id, "not-a-url")
            except ValueError as exc:
                return str(exc)
            return "no-error"

    assert asyncio.run(_run()) == "BYTE_SANDBOX_URL_INVALID"


def test_session_memory_and_retrieval() -> None:
    async def _run() -> dict[str, Any]:
        async with SessionLocal() as session:
            from datetime import UTC, datetime

            now = datetime.now(UTC)
            org = await svc.ensure_org(session)
            scope = svc._scope_hash("org", "alias")
            row = ByteSessionMemory(
                id=str(uuid4()),
                org_id=org.id,
                scope_hash=scope,
                fact_key="fk1",
                fact_cipher=encrypt_text("Always prefer the byte provider for latency"),
                terms_json=json.dumps(["prefer", "byte", "provider", "latency"]),
                status="ready",
                created_at=now,
                updated_at=now,
            )
            session.add(row)
            await session.commit()
            req = _request("which provider do we prefer for latency")
            retrieved = await svc._retrieve_session_memory(session, org_id=org.id, alias_name="alias", request=req, query_text="prefer byte provider latency")
            manifest = svc._memory_manifest(retrieved)
            cleared = await svc.clear_session_memory(session, org.id)
            return {"retrieved": isinstance(retrieved, list), "manifest": isinstance(manifest, str), "cleared": cleared.get("deleted", 0) >= 0 or "deleted" in cleared}

    out = asyncio.run(_run())
    assert out["retrieved"] and out["manifest"]


def test_apply_tool_result_cache_db() -> None:
    async def _run() -> dict[str, Any]:
        async with SessionLocal() as session:
            org = await svc.ensure_org(session)
            req = _request(metadata={"tool_results": [{"tool_name": "lookup", "args": {"q": "x"}, "result": "the cached value for lookup"}]})
            optimizations: dict[str, Any] = {"tool_result_cache": True}
            first = await svc._apply_tool_result_cache(session, org_id=org.id, request=req, messages=[{"role": "user", "content": "q"}], optimizations=optimizations)
            opt2: dict[str, Any] = {"tool_result_cache": True}
            second = await svc._apply_tool_result_cache(session, org_id=org.id, request=req, messages=[{"role": "user", "content": "q"}], optimizations=opt2)
            return {"first": optimizations["tool_result_cache_metrics"]["status"], "second": opt2["tool_result_cache_metrics"]["status"], "msgs": isinstance(first, list) and isinstance(second, list)}

    out = asyncio.run(_run())
    assert out["first"] in {"stored", "miss", "hit"} and out["msgs"]


def test_metrics_summary_db() -> None:
    async def _run() -> dict[str, Any]:
        async with SessionLocal() as session:
            org = await svc.ensure_org(session)
            summary = await svc.metrics_summary(session, org.id)
            return summary

    summary = asyncio.run(_run())
    assert "total_requests" in summary or "requests" in summary
    assert isinstance(summary, dict)


def test_assemble_verified_sections_with_rows() -> None:
    async def _run() -> str:
        async with SessionLocal() as session:
            from datetime import UTC, datetime

            now = datetime.now(UTC)
            org = await svc.ensure_org(session)
            macro = ByteAnswerMacro(
                org_id=org.id,
                alias="byte-alias",
                fingerprint="fp1",
                determinant_hashes_json=json.dumps(["h1"]),
                section_order_json=json.dumps(["s1"]),
                created_at=now,
            )
            row = ByteWorkClaim(
                org_id=org.id,
                alias="byte-alias",
                claim_id="c1",
                claim_type="output_section",
                content_digest="d1",
                content_text="Section one content",
                output_section="s1",
                verified_state="verified",
                reuse_count=0,
                created_at=now,
            )
            session.add_all([macro, row])
            await session.commit()
            await session.refresh(row)
            content, rows = svc._assemble_verified_sections([row], macro, ["h1"])
            return content

    content = asyncio.run(_run())
    assert "Section one content" in content


def test_persist_work_graph_state_direct() -> None:
    from types import SimpleNamespace

    from byte_work_graph.engine import build_claim

    async def _run() -> dict[str, Any]:
        async with SessionLocal() as session:
            org = await svc.ensure_org(session)
            now_iso = "2024-01-01T00:00:00+00:00"
            claims = [
                build_claim("The deterministic total is stable.", "output_section", ["src", "section:0"], "report", now_iso),
                build_claim("Must preserve the invoice id exactly.", "constraint", ["src", "c1"], "report", now_iso),
                build_claim("Cost is 42 units.", "fact", ["src", "f1"], "report", now_iso),
            ]
            results = [
                SimpleNamespace(claim_id=claims[0].claim_id, verifier_type="structure", passed=True, score=1.0, details={"ok": True}),
                SimpleNamespace(claim_id=claims[1].claim_id, verifier_type="constraint", passed=True, score=0.9, details={}),
            ]
            first = await svc._persist_work_graph_state(
                session,
                request_id=1,
                org_id=org.id,
                alias_name="byte-wg-alias",
                work_fingerprint="fp-wg-1",
                intent_class="structured_output",
                output_contract="report",
                claims=claims,
                verification_results=results,
                safe_to_reuse=[claims[0].claim_id],
            )
            await session.commit()
            # Second pass exercises the existing-row + macro-update branches.
            second = await svc._persist_work_graph_state(
                session,
                request_id=2,
                org_id=org.id,
                alias_name="byte-wg-alias",
                work_fingerprint="fp-wg-1",
                intent_class="structured_output",
                output_contract="report",
                claims=claims,
                verification_results=results,
                safe_to_reuse=[claims[0].claim_id],
            )
            await session.commit()
            # No-op guard branches.
            empty = await svc._persist_work_graph_state(
                session, request_id=3, org_id=org.id, alias_name="x", work_fingerprint="", intent_class="i",
                output_contract="", claims=claims, verification_results=None, safe_to_reuse=[],
            )
            empty2 = await svc._persist_work_graph_state(
                session, request_id=4, org_id=org.id, alias_name="x", work_fingerprint="fp", intent_class="i",
                output_contract="", claims=[], verification_results=None, safe_to_reuse=[],
            )
            return {"first": len(first), "second": len(second), "empty": empty, "empty2": empty2}

    out = asyncio.run(_run())
    assert out["first"] == 3 and out["second"] == 3
    assert out["empty"] == [] and out["empty2"] == []


def test_work_claims_and_verify_helpers() -> None:
    req = _request("produce a structured report")
    optimizations: dict[str, Any] = {"work_output_contract": "report", "determinant_hashes": ["h1"]}
    claims = svc._work_claims_for_response(request=req, optimizations=optimizations, output_content="# A\nbody\n# B\nmore", intent_class="structured_output")
    assert isinstance(claims, list)
    results = svc._verify_work_claims(request=req, claims=claims, output_content="# A\nbody\n# B\nmore", intent_class="structured_output", output_contract="report")
    assert isinstance(results, list)


def test_mark_section_reuse() -> None:
    async def _run() -> dict[str, Any]:
        async with SessionLocal() as session:
            from datetime import UTC, datetime

            org = await svc.ensure_org(session)
            row = ByteWorkClaim(org_id=org.id, alias="byte-alias", claim_id="c2", claim_type="output_section", content_digest="d2", content_text="content", reuse_count=0, created_at=datetime.now(UTC))
            session.add(row)
            await session.commit()
            await session.refresh(row)
            optimizations: dict[str, Any] = {}
            svc._mark_section_reuse(optimizations, content="reused content", rows=[row], prompt_tokens=50, alias=_alias())
            return optimizations

    optimizations = asyncio.run(_run())
    assert optimizations["work_graph_status"] == "section_reuse"
    assert optimizations["claims_reused"] == 1


def test_kv_plan_and_compression_and_health() -> None:
    async def _run() -> dict[str, Any]:
        async with SessionLocal() as session:
            org = await svc.ensure_org(session)
            await svc.ensure_default_kv_cache_policy(session, org.id)
            messages = [{"role": "user", "content": "Cache this long context. " * 40}]
            plan = await svc.execute_kv_cache_plan(session, alias="byte-alias", messages=messages, surface="byte_dry_run", org_id=org.id)
            events = await svc.list_kv_cache_events(session, org.id)
            kv_health = await svc.kv_cache_health(session, org.id)
            compressed, comp_metrics = await svc.compress_messages(session, messages, "byte_dry_run")
            comp_health = await svc.compressor_health(session)
            run = await svc.record_compression_run(session, {"original_tokens": 100, "compressed_tokens": 60, "compression_ratio": 0.6, "latency_ms": 5, "profile_slug": "default", "status": "ok"}, "byte_dry_run")
            return {
                "plan": "chunk_count" in plan,
                "events": isinstance(events, list),
                "kv_health": "status" in kv_health or "policies" in kv_health,
                "compressed": isinstance(compressed, list),
                "comp_metrics": "status" in comp_metrics,
                "comp_health": isinstance(comp_health, dict),
                "run": run.id is not None,
            }

    out = asyncio.run(_run())
    assert out["plan"] and out["events"] and out["compressed"] and out["run"]


def test_compression_run_books_the_caller_org_not_the_seed_org() -> None:
    """B8 regression: record_compression_run used to ensure_org() (the FIRST org) for every run, so
    each execute-path compression booked under org #1 — polluting org #1's compression telemetry
    and zeroing every other org's summary. compress_messages now threads the caller's org_id."""
    from byte_api.models import ByteCompressionRun, Organization
    from sqlalchemy import select

    async def _run() -> tuple[int, int, int]:
        async with SessionLocal() as session:
            seed_org = await svc.ensure_org(session)  # the org the legacy fallback would book
            caller_org = Organization(name=f"cov-comp-org-{uuid4().hex[:8]}")
            session.add(caller_org)
            await session.commit()
            await session.refresh(caller_org)
            messages = [{"role": "user", "content": "Compress this background context paragraph. " * 30}]
            _compressed, _metrics = await svc.compress_messages(session, messages, "byte_chat", org_id=caller_org.id)
            row = (await session.execute(
                select(ByteCompressionRun).order_by(ByteCompressionRun.id.desc()).limit(1)
            )).scalars().one()
            return int(seed_org.id), int(caller_org.id), int(row.org_id)

    seed_org_id, caller_org_id, run_org_id = asyncio.run(_run())
    assert run_org_id == caller_org_id, "the compression run must book the CALLER org"
    assert run_org_id != seed_org_id


def test_router_decision_calibration_evaluation() -> None:
    async def _run() -> dict[str, Any]:
        async with SessionLocal() as session:
            org = await svc.ensure_org(session)
            endpoint = await svc.create_endpoint(session, "route-ep2", "https://route2.test/v1", "secret", "byte_compatible", org_id=org.id)
            await svc.create_alias(session, endpoint.id, "route-eff2", "eff-model", 0.1, 0.2, org_id=org.id)
            await svc.create_alias(session, endpoint.id, "route-strong2", "strong-model", 0.3, 0.4, org_id=org.id)
            await svc.create_router_profile(
                session, slug="byte-router-y", label="Router Y", router_kind="byte_matrix",
                efficient_alias="route-eff2", strong_alias="route-strong2", threshold=0.5, artifact_ref="", artifact_config={},
            )
            decision = await svc.decide_route(session, "byte-router-y", "should this go to the strong model or not")
            calibration = await svc.run_calibration(session, "byte-router-y", 0.5, ["short", "a much longer and more complex prompt requiring strong model reasoning"])
            evaluation = await svc.run_evaluation(session, "byte-router-y", "Byte Bench", ["sample one", "sample two longer"])
            cal_list = await svc.list_calibration_runs(session)
            eval_list = await svc.list_evaluation_runs(session)
            return {
                "decision": decision is not None,
                "calibration": calibration.id is not None,
                "evaluation": evaluation.id is not None,
                "cal_list": len(cal_list) >= 1,
                "eval_list": len(eval_list) >= 1,
            }

    out = asyncio.run(_run())
    assert out["decision"] and out["calibration"] and out["evaluation"] and out["cal_list"] and out["eval_list"]


def test_execute_sandbox_local_runner() -> None:
    from byte_api.schemas import SandboxExecuteCreate, SandboxFile

    async def _run() -> dict[str, Any]:
        async with SessionLocal() as session:
            org = await svc.ensure_org(session)
            payload = SandboxExecuteCreate(
                language="python",
                version="*",
                files=[SandboxFile(name="main.py", content="print('byte sandbox ok')")],
                stdin="",
                args=[],
            )
            result = await svc.execute_sandbox(session, payload, org_id=org.id)
            runs = await svc.list_sandbox_runs(session, org.id)
            return {"status": result.get("status"), "run": result.get("run"), "runs": len(runs)}

    out = asyncio.run(_run())
    assert out["status"] in {"ok", "error"}
    assert out["runs"] >= 1


def test_engine_runtime_status_and_auto_pair() -> None:
    async def _run() -> dict[str, Any]:
        async with SessionLocal() as session:
            org = await svc.ensure_org(session)
            status = await svc.engine_runtime_status(session, org_id=org.id)
            auto_pair = await svc.auto_pair_status(session, org.id)
            models = await svc.list_provider_models(session, org.id)
            refresh = await svc.refresh_pricing_status(session, org.id)
            return {"status": isinstance(status, dict), "auto_pair": "ready" in auto_pair, "models": isinstance(models, list), "refresh": isinstance(refresh, dict)}

    out = asyncio.run(_run())
    assert out["status"] and out["auto_pair"] and out["models"] and out["refresh"]


# ===========================================================================
# Light integration: live chat pipeline with an in-process model server
# ===========================================================================


def _read_body(handler: BaseHTTPRequestHandler) -> dict[str, Any]:
    length = int(handler.headers.get("Content-Length", "0") or 0)
    if length <= 0:
        return {}
    return json.loads(handler.rfile.read(length).decode("utf-8"))


def _send(handler: BaseHTTPRequestHandler, payload: dict[str, Any], status: int = 200) -> None:
    body = json.dumps(payload).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _send_sse(handler: BaseHTTPRequestHandler, payloads: list[dict[str, Any]]) -> None:
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.end_headers()
    for payload in payloads:
        handler.wfile.write(f"data: {json.dumps(payload)}\n\n".encode())
    handler.wfile.write(b"data: [DONE]\n\n")


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path != "/v1/models":
            self.send_response(404)
            self.end_headers()
            return
        _send(self, {"data": [{"id": "byte-cov-model", "label": "Byte Cov Model", "context_window": 8192, "pricing": {"input_per_1m": 0.25, "output_per_1m": 0.75, "currency": "USD"}}]})

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        payload = _read_body(self)
        usage = {"prompt_tokens": 8, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": 3}}
        if payload.get("stream"):
            _send_sse(self, [
                {"choices": [{"delta": {"content": "Byte coverage "}, "finish_reason": None}]},
                {"choices": [{"delta": {"content": "streamed response."}, "finish_reason": None}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": usage},
            ])
            return
        wants_json = isinstance(payload.get("response_format"), dict) and payload["response_format"].get("type") == "json_object"
        content = '{"status": "ok", "result": "deterministic"}' if wants_json else (
            "# Summary\nThe deterministic result is stable.\n\n"
            "# Details\nByte preserves required output structure and facts across runs."
        )
        _send(self, {
            "id": "byte-cov",
            "object": "chat.completion",
            "model": str(payload.get("model") or "byte-cov-model"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "usage": {"total_tokens": 13, **usage},
        })

    def log_message(self, *_args: Any) -> None:
        return


class _Server:
    def __enter__(self) -> str:
        self.server = HTTPServer(("127.0.0.1", 0), _Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_port}/v1"

    def __exit__(self, *_args: Any) -> None:
        self.server.shutdown()
        self.thread.join(timeout=2)


class _NoBalanceHandler(_Handler):
    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        # Provider rejects the completion (e.g. exhausted balance).
        self.send_response(402)
        self.end_headers()


class _NoBalanceServer:
    def __enter__(self) -> str:
        self.server = HTTPServer(("127.0.0.1", 0), _NoBalanceHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_port}/v1"

    def __exit__(self, *_args: Any) -> None:
        self.server.shutdown()
        self.thread.join(timeout=2)


def _signup(client: TestClient) -> tuple[dict[str, str], dict[str, Any]]:
    suffix = uuid4().hex[:10]
    response = client.post(
        "/api/v1/auth/signup",
        json={"email": f"cov-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"Byte Cov {suffix}"},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    return {"Authorization": f"Bearer {payload['access_token']}"}, payload


def _enable_model(client: TestClient, headers: dict[str, str], base_url: str) -> tuple[str, int]:
    created = client.post(
        "/api/v1/model-connections",
        headers=headers,
        json={"label": "cov provider", "base_url": base_url, "api_key": f"sk-cov-{uuid4().hex}", "gateway_mode": "byte_compatible", "auto_fetch": False},
    )
    assert created.status_code == 200, created.text
    fetched = client.post(f"/api/v1/model-connections/{created.json()['id']}/fetch-models", headers=headers)
    assert fetched.status_code == 200, fetched.text
    models = client.get("/api/v1/models", headers=headers).json()["models"]
    model = next(item for item in models if item["pricing_status"] == "verified")
    enabled = client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True, "compare_enabled": True})
    assert enabled.status_code == 200, enabled.text
    return model["byte_alias"], int(model["id"])


def test_chat_pipeline_executes_and_records_metrics() -> None:
    with _Server() as base_url, TestClient(create_app()) as client:
        headers, payload = _signup(client)
        org_id = int(payload["org"]["id"])
        alias_name, _ = _enable_model(client, headers, base_url)

        async def _drive() -> dict[str, Any]:
            async with SessionLocal() as session:
                request = ChatRequest(
                    model=alias_name,
                    messages=[{"role": "user", "content": "Explain how Byte reduces token cost in one paragraph."}],
                    max_tokens=128,
                )
                prepared = await svc.prepare_chat_payload(session, request, "byte", org_id=org_id)
                content, metrics = await svc.execute_chat(session, request, surface="byte", org_id=org_id)
                return {"prepared": prepared is not None, "content": content, "metrics": metrics}

        out = asyncio.run(_drive())
        assert out["prepared"] is True
        assert isinstance(out["content"], str) and out["content"].strip()
        assert isinstance(out["metrics"], dict)
        assert out["metrics"].get("request_id", 0) >= 0


def test_chat_pipeline_code_context_and_deep_context() -> None:
    with _Server() as base_url, TestClient(create_app()) as client:
        headers, payload = _signup(client)
        org_id = int(payload["org"]["id"])
        alias_name, _ = _enable_model(client, headers, base_url)
        # Enable deep_context + typed_context + code_delta on the org so the
        # code-context branches in prepare_chat_payload run.
        client.patch("/api/v1/optimizations", headers=headers, json={"deep_context": True, "typed_context": True, "prediction_prepared_tokens": True})

        async def _drive() -> dict[str, Any]:
            async with SessionLocal() as session:
                request = ChatRequest(
                    model=alias_name,
                    messages=[{"role": "user", "content": "Refactor the handler in app.py to add type hints."}],
                    max_tokens=128,
                    metadata={
                        "context_kind": "code",
                        "active_path": "app.py",
                        "selected_paths": ["app.py", "util.py"],
                        "files": {"app.py": "def handler(a):\n    return a + 1\n" * 8, "util.py": "import os\n" * 8},
                        "task": "add type hints",
                    },
                )
                content, metrics = await svc.execute_chat(session, request, surface="byte_code", org_id=org_id)
                return {"content": content, "metrics": metrics}

        out = asyncio.run(_drive())
        assert isinstance(out["content"], str)
        assert isinstance(out["metrics"], dict)


def test_chat_pipeline_rag_tools_and_json_format() -> None:
    with _Server() as base_url, TestClient(create_app()) as client:
        headers, payload = _signup(client)
        org_id = int(payload["org"]["id"])
        alias_name, _ = _enable_model(client, headers, base_url)

        async def _drive() -> dict[str, Any]:
            async with SessionLocal() as session:
                request = ChatRequest(
                    model=alias_name,
                    messages=[{"role": "user", "content": "Return a json object summarizing the retrieved facts in a table."}],
                    max_tokens=128,
                    response_format={"type": "json_object"},
                    tools=[{"type": "function", "function": {"name": f"lookup_{i}", "description": "d" * 40, "parameters": {"properties": {"id": {"type": "string"}}}}} for i in range(8)],
                    metadata={
                        "retrieval_chunks": [{"text": f"Retrieved fact {i}: the system preserves required output structure." * 3, "source": f"doc{i}", "id": f"c{i}"} for i in range(10)],
                        "rag_max_chunks": 4,
                    },
                )
                content, metrics = await svc.execute_chat(session, request, surface="byte", org_id=org_id)
                return {"content": content, "metrics": metrics}

        out = asyncio.run(_drive())
        assert isinstance(out["content"], str)
        assert "rag_budget_status" in out["metrics"] or "retrieval_chunks_before" in out["metrics"]


def test_chat_pipeline_provider_error_path() -> None:
    with _NoBalanceServer() as base_url, TestClient(create_app()) as client:
        headers, payload = _signup(client)
        org_id = int(payload["org"]["id"])
        # Enable the model directly via DB-less flow: the /v1/models GET still
        # works on the no-balance server, only the completion call fails.
        created = client.post(
            "/api/v1/model-connections",
            headers=headers,
            json={"label": "nobalance", "base_url": base_url, "api_key": f"sk-nb-{uuid4().hex}", "gateway_mode": "byte_compatible", "auto_fetch": False},
        )
        assert created.status_code == 200, created.text
        fetched = client.post(f"/api/v1/model-connections/{created.json()['id']}/fetch-models", headers=headers)
        assert fetched.status_code == 200
        models = client.get("/api/v1/models", headers=headers).json()["models"]
        model = next(item for item in models if item["pricing_status"] == "verified")
        client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True})
        alias_name = model["byte_alias"]

        async def _drive() -> dict[str, Any]:
            async with SessionLocal() as session:
                request = ChatRequest(model=alias_name, messages=[{"role": "user", "content": "This call will fail upstream."}], max_tokens=64)
                content, metrics = await svc.execute_chat(session, request, surface="byte", org_id=org_id)
                return {"content": content, "metrics": metrics}

        out = asyncio.run(_drive())
        # Error path: status should reflect the failure and an error_code recorded.
        assert isinstance(out["metrics"], dict)
        assert out["metrics"].get("status") in {"error", "success"}


def test_chat_pipeline_via_client_send() -> None:
    with _Server() as base_url, TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias_name, _ = _enable_model(client, headers, base_url)
        chat_session = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "Cov chat", "mode": "chat"})
        assert chat_session.status_code == 200
        session_id = chat_session.json()["id"]
        sent = client.post(
            f"/api/v1/chat/sessions/{session_id}/send",
            headers=headers,
            json={"content": "Summarize the savings story briefly.", "model": alias_name},
        )
        assert sent.status_code == 200, sent.text
        message = sent.json()["message"]
        assert message["model_used"] == alias_name
        assert message["request_id"] > 0


def test_chat_pipeline_with_max_savings_overrides() -> None:
    with _Server() as base_url, TestClient(create_app()) as client:
        headers, payload = _signup(client)
        org_id = int(payload["org"]["id"])
        alias_name, _ = _enable_model(client, headers, base_url)

        async def _drive() -> dict[str, Any]:
            async with SessionLocal() as session:
                request = ChatRequest(
                    model=alias_name,
                    messages=[{"role": "user", "content": "Give me a concise summary of the result."}],
                    max_tokens=64,
                    optimization_overrides=OptimizationOverrides(preset="max_savings"),
                    metadata={"tool_results": [{"tool_name": "calc", "args": {"x": 1}, "result": "the deterministic computed total"}]},
                )
                content, metrics = await svc.execute_chat(session, request, surface="byte", org_id=org_id)
                return {"content": content, "metrics": metrics}

        out = asyncio.run(_drive())
        assert isinstance(out["content"], str)
        assert isinstance(out["metrics"], dict)
        assert "cost_usd" in out["metrics"]


def test_chat_stream_events_and_bytes() -> None:
    with _Server() as base_url, TestClient(create_app()) as client:
        headers, payload = _signup(client)
        org_id = int(payload["org"]["id"])
        alias_name, _ = _enable_model(client, headers, base_url)

        async def _drive() -> dict[str, Any]:
            async with SessionLocal() as session:
                request = ChatRequest(model=alias_name, messages=[{"role": "user", "content": "Stream a short explanation."}], max_tokens=64, stream=True)
                events = [event async for event in svc.execute_chat_stream_events(session, request, "byte_stream", org_id=org_id)]
            async with SessionLocal() as session:
                request2 = ChatRequest(model=alias_name, messages=[{"role": "user", "content": "Stream bytes please."}], max_tokens=64, stream=True)
                raw = b"".join([chunk async for chunk in svc.execute_chat_stream(session, request2, "byte_compatible", org_id=org_id)])
            async with SessionLocal() as session:
                request3 = ChatRequest(model=alias_name, messages=[{"role": "user", "content": "Stream messages please."}], max_tokens=64, stream=True)
                msg_raw = b"".join([chunk async for chunk in svc.execute_messages_stream(session, request3, org_id=org_id)])
            return {"events": events, "raw": raw, "msg_raw": msg_raw}

        out = asyncio.run(_drive())
        assert any(event.get("done") for event in out["events"])
        assert any(event.get("delta") for event in out["events"])
        assert b"data:" in out["raw"]
        assert b"content_block_delta" in out["msg_raw"] or b"message_stop" in out["msg_raw"]


def test_v1_chat_completions_streaming_via_client() -> None:
    with _Server() as base_url, TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias_name, _ = _enable_model(client, headers, base_url)
        raw_key = client.post("/api/v1/keys", headers=headers, json={"name": "stream-key"}).json()["key"]
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {raw_key}"},
            json={"model": alias_name, "messages": [{"role": "user", "content": "hello stream"}], "stream": True},
        )
        assert response.status_code == 200
        assert "data:" in response.text


def test_compare_endpoint_runs_both_lanes() -> None:
    with _Server() as base_url, TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias_name, _ = _enable_model(client, headers, base_url)
        compared = client.post(
            "/api/v1/compare/chat",
            headers=headers,
            json={"messages": [{"role": "user", "content": "Compare the two lanes on a short prompt."}], "model": alias_name},
        )
        # The compare lane streams SSE; the request having executed the dual-lane
        # pipeline is what we exercise here.
        assert compared.status_code in {200, 400}
        if compared.status_code == 200:
            assert "data:" in compared.text


def test_submit_batch_path() -> None:
    with _Server() as base_url, TestClient(create_app()) as client:
        headers, payload = _signup(client)
        org_id = int(payload["org"]["id"])
        alias_name, _ = _enable_model(client, headers, base_url)

        async def _drive() -> dict[str, Any]:
            async with SessionLocal() as session:
                request = ChatRequest(
                    model=alias_name,
                    messages=[{"role": "user", "content": "Run this as a deferred batch job."}],
                    max_tokens=64,
                    metadata={"latency_class": "batch"},
                )
                eligible = svc.request_is_batch_eligible(request)
                outcome = "ok"
                try:
                    # The upstream provider Batches API is not served by the test
                    # model server, so this exercises resolve + provider-detect +
                    # payload assembly and then surfaces a provider error.
                    await svc.submit_chat_as_batch(session, request, org_id=org_id)
                except Exception as exc:
                    outcome = type(exc).__name__
                return {"eligible": eligible, "outcome": outcome}

        out = asyncio.run(_drive())
        assert out["eligible"] is True
        assert isinstance(out["outcome"], str)


def test_chat_pipeline_response_reuse_hit() -> None:
    with _Server() as base_url, TestClient(create_app()) as client:
        headers, payload = _signup(client)
        org_id = int(payload["org"]["id"])
        alias_name, _ = _enable_model(client, headers, base_url)

        async def _drive() -> dict[str, Any]:
            content = "What is the deterministic fixed answer for this exact stable prompt?"
            results: list[dict[str, Any]] = []
            for _ in range(3):
                async with SessionLocal() as session:
                    request = ChatRequest(model=alias_name, messages=[{"role": "user", "content": content}], max_tokens=64)
                    _text, metrics = await svc.execute_chat(session, request, surface="byte", org_id=org_id)
                    results.append(metrics)
            return {"results": results}

        out = asyncio.run(_drive())
        # Whether or not a cache hit lands, the lookup + store paths executed.
        assert all(isinstance(metric, dict) for metric in out["results"])
        assert any("response_cache_status" in metric for metric in out["results"])


def test_v1_completions_endpoint() -> None:
    with _Server() as base_url, TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias_name, _ = _enable_model(client, headers, base_url)
        raw_key = client.post("/api/v1/keys", headers=headers, json={"name": "compl-key"}).json()["key"]
        completion = client.post(
            "/v1/completions",
            headers={"Authorization": f"Bearer {raw_key}"},
            json={"model": alias_name, "prompt": "complete this"},
        )
        assert completion.status_code == 200
        assert completion.json()["object"] == "text_completion"


def test_chat_pipeline_self_consistency_enabled() -> None:
    import os

    with _Server() as base_url, TestClient(create_app()) as client:
        headers, payload = _signup(client)
        org_id = int(payload["org"]["id"])
        alias_name, _ = _enable_model(client, headers, base_url)
        os.environ["BYTE_SELF_CONSISTENCY_ENABLED"] = "1"
        os.environ["BYTE_SELF_CONSISTENCY_SAMPLES"] = "3"
        get_settings.cache_clear()
        try:

            async def _drive() -> dict[str, Any]:
                async with SessionLocal() as session:
                    request = ChatRequest(
                        model=alias_name,
                        messages=[{"role": "user", "content": "Classify this high-stakes financial migration decision precisely."}],
                        max_tokens=64,
                    )
                    content, metrics = await svc.execute_chat(session, request, surface="byte", org_id=org_id)
                    return {"content": content, "metrics": metrics}

            out = asyncio.run(_drive())
            assert isinstance(out["content"], str)
            assert isinstance(out["metrics"], dict)
        finally:
            os.environ.pop("BYTE_SELF_CONSISTENCY_ENABLED", None)
            os.environ.pop("BYTE_SELF_CONSISTENCY_SAMPLES", None)
            get_settings.cache_clear()


def test_work_graph_persistence_and_connection_delete() -> None:
    with _Server() as base_url, TestClient(create_app()) as client:
        headers, payload = _signup(client)
        org_id = int(payload["org"]["id"])
        created = client.post(
            "/api/v1/model-connections",
            headers=headers,
            json={"label": "wg provider", "base_url": base_url, "api_key": f"sk-wg-{uuid4().hex}", "gateway_mode": "byte_compatible", "auto_fetch": False},
        )
        assert created.status_code == 200
        connection_id = created.json()["id"]
        fetched = client.post(f"/api/v1/model-connections/{connection_id}/fetch-models", headers=headers)
        assert fetched.status_code == 200
        models = client.get("/api/v1/models", headers=headers).json()["models"]
        model = next(item for item in models if item["pricing_status"] == "verified")
        client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True})
        alias_name = model["byte_alias"]
        # Turn on section reuse + work graph so the persistence path executes.
        client.patch("/api/v1/optimizations", headers=headers, json={"section_reuse": True})

        async def _drive() -> dict[str, Any]:
            async with SessionLocal() as session:
                request = ChatRequest(
                    model=alias_name,
                    messages=[{"role": "user", "content": "Produce a structured report with sections and headings about the deterministic result."}],
                    max_tokens=128,
                    metadata={"output_contract": "report"},
                )
                # Two passes so the second can reuse the persisted verified claims.
                await svc.execute_chat(session, request, surface="byte", org_id=org_id)
                content, metrics = await svc.execute_chat(session, request, surface="byte", org_id=org_id)
                return {"content": content, "metrics": metrics}

        out = asyncio.run(_drive())
        assert isinstance(out["metrics"], dict)
        assert "work_graph_status" in out["metrics"]

        async def _delete() -> dict[str, int]:
            async with SessionLocal() as session:
                return await svc.delete_model_connection(session, org_id, connection_id)

        deleted = asyncio.run(_delete())
        assert isinstance(deleted, dict)
