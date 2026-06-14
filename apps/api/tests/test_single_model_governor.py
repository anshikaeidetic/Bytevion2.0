from __future__ import annotations

import pytest
from byte_api.native_adapters import provider_request_body
from byte_api.single_model_governor import (
    _clamp_reasoning_effort_to_family,
    _difficulty_score,
    _difficulty_score_from_prompt,
    apply_prompt_hints,
    build_evidence_sketch,
    compile_prompt_module,
    govern_output_payload,
    govern_reasoning_payload,
    model_capability_profile,
    provider_temperature_max,
    reasoning_effort_vocab,
    verifier_receipts_v3,
)
from byte_reasoning.engine import byte_reasoning_difficulty


def test_single_model_governor_compiles_prompt_cache_and_minimal_reasoning() -> None:
    system_text = "\n".join(["Byte runtime policy: preserve accuracy, source IDs, and schema contracts."] * 220)
    messages = [
        {"role": "system", "content": system_text},
        {"role": "system", "content": system_text},
        {"role": "user", "content": "Summarize the incident handoff.\n" + ("status repeated\n" * 8)},
    ]
    capability = model_capability_profile("byte_compatible", "gpt-5-mini")

    compiled = compile_prompt_module(messages, adapter_profile="byte_compatible", model_ref="gpt-5-mini", metadata={"session_id": "s-1"})
    payload = {"model_ref": "gpt-5-mini", "adapter_profile": "byte_compatible", "messages": compiled.messages}
    payload = apply_prompt_hints(payload, capability, compiled.metrics, compiled.hints, {"cache_retention": "24h"})
    payload, reasoning = govern_reasoning_payload(
        payload,
        capability=capability,
        messages=compiled.messages,
        intent_class="short_answer",
        preset="max_savings",
    )
    body = provider_request_body(payload)

    assert len([item for item in compiled.messages if item["role"] == "system"]) == 1
    assert compiled.metrics["cacheable_prefix_tokens"] >= 1024
    assert payload["prompt_cache_key"].startswith("byte_")
    assert payload["prompt_cache_retention"] == "24h"
    # P2-5 (D8): a normal-difficulty prompt never drops below the provider default —
    # the savings preset used to push it to low and starve the answer.
    assert reasoning["applied"] == "reasoning_effort:medium"
    assert body["prompt_cache_key"] == payload["prompt_cache_key"]
    assert body["reasoning_effort"] == "medium"


def test_gateway_native_payload_shapes_preserve_provider_specific_controls(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BYTE_ANTHROPIC_ADAPTIVE_THINKING", "1")
    messages = [
        {"role": "system", "content": "Stable workspace instructions."},
        {"role": "user", "content": "Answer from the retained evidence."},
    ]
    messages_body = provider_request_body(
        {
            "model_ref": "native-messages-model",
            "adapter_profile": "byte_messages",
            "messages": messages,
            "prompt_cache_enabled": True,
            "adaptive_effort": "low",
            "max_tokens": 256,
        }
    )
    generate_body = provider_request_body(
        {
            "model_ref": "models/native-generate-model",
            "adapter_profile": "byte_generative",
            "messages": messages,
            "thinking_budget": 0,
            "thinking_level": "minimal",
            "cached_content_name": "cachedContents/workspace-1",
        }
    )

    assert isinstance(messages_body["system"], list)
    assert messages_body["system"][0]["cache_control"]["type"] == "ephemeral"
    assert messages_body["output_config"] == {"effort": "low"}
    assert generate_body["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0, "thinkingLevel": "minimal"}
    assert generate_body["cachedContent"] == "cachedContents/workspace-1"


def test_evidence_sketch_output_guard_and_verifier_receipts_v3() -> None:
    chunks = [
        {"id": "a", "source": "runbook", "text": "Queue latency increases when duplicate requests are not coalesced. TTFT rises under burst load."},
        {"id": "b", "source": "billing", "text": "Invoice metadata explains account renewal terms and contact routing."},
    ]
    selected, metrics, sketch_text = build_evidence_sketch(
        chunks,
        "How does request coalescing reduce queue latency and TTFT?",
        max_chunks=1,
        max_tokens=80,
    )
    payload, output_metrics = govern_output_payload(
        {"max_tokens": 64},
        prompt="Return the complete file, do not shorten it.",
        intent_class="full_generation",
        preset="max_savings",
        output_bound_enabled=True,
        compiler_enabled=True,
        has_response_format=False,
    )
    receipts = verifier_receipts_v3(
        "Return code with citations.",
        "```python\nprint('ok')\n```\n[source: runbook]",
        intent_class="code_example",
        required_terms_preserved=True,
        base_receipts=[],
    )

    assert selected[0]["id"] == "a"
    assert metrics["tokens_saved"] > 0
    assert "[1] id=a" in sketch_text
    assert payload["max_tokens"] == 64
    assert output_metrics["status"] == "preserved_artifact"
    assert all(receipt["passed"] for receipt in receipts)


def test_prompt_distillation_reduces_long_same_model_context_without_losing_key_facts() -> None:
    facts = "\n".join(
        [
            f"Finding {index}: invoice latency cost accuracy source id src-{index} must be preserved with amount {index * 17}."
            if index in {8, 19, 27}
            else f"Background {index}: unrelated onboarding warehouse copy repeated for low-signal context."
            for index in range(70)
        ]
    )
    # P2-3 (D12): the FINAL user message is never distilled, so the long context
    # rides an earlier turn and the live question comes last.
    result = compile_prompt_module(
        [
            {"role": "user", "content": facts},
            {"role": "assistant", "content": "Recorded the findings list."},
            {"role": "user", "content": "Task: summarize invoice latency cost accuracy facts with source IDs."},
        ],
        adapter_profile="byte_compatible",
        model_ref="gpt-5-mini",
        metadata={"preset": "max_savings", "query_text": "summarize invoice latency cost accuracy facts with source IDs"},
    )
    text = result.messages[0]["content"]

    assert result.metrics["prompt_distill_status"] == "optimized"
    assert result.metrics["prompt_distill_tokens_saved"] > 0
    assert "src-8" in text
    assert "src-19" in text
    assert "src-27" in text
    assert "Background 35" not in text
    # The live question is byte-identical.
    assert result.messages[-1]["content"] == "Task: summarize invoice latency cost accuracy facts with source IDs."


def test_prompt_module_never_touches_the_final_user_message() -> None:
    repeated_question = "List the deployment steps. " * 12  # repetition the rewriter would normally fold
    result = compile_prompt_module(
        [{"role": "user", "content": repeated_question}],
        adapter_profile="byte_compatible",
        model_ref="gpt-5-mini",
        metadata={"preset": "max_savings"},
    )
    assert result.messages[-1]["content"] == repeated_question


def test_governor_difficulty_delegates_to_canonical_estimator() -> None:
    # The governor's prompt scorer is a thin wrapper over the one canonical Byte estimator.
    prompt = "Refactor the module and fix the failing concurrency test"
    assert _difficulty_score_from_prompt(prompt, "code_edit") == byte_reasoning_difficulty(
        [{"role": "user", "content": prompt}], "code_edit"
    )[0]


def test_governor_message_scorer_excludes_system_and_matches_canonical() -> None:
    # _difficulty_score scores only the non-system turns, delegating to the shared estimator.
    body = {"role": "user", "content": "Design a distributed consensus protocol with byzantine fault tolerance"}
    messages = [{"role": "system", "content": "policy " * 200}, body]
    assert _difficulty_score(messages, "full_generation") == byte_reasoning_difficulty([body], "full_generation")[0]


def test_govern_reasoning_payload_contract_unchanged_after_unification() -> None:
    # govern_reasoning_payload's external contract (effort tier on the easy default path) is
    # preserved now that difficulty is single-sourced from byte_reasoning.engine.
    messages = [{"role": "user", "content": "Summarize the incident handoff."}]
    capability = model_capability_profile("byte_compatible", "gpt-5-mini")
    _payload, reasoning = govern_reasoning_payload(
        {"model_ref": "gpt-5-mini", "adapter_profile": "byte_compatible", "messages": messages},
        capability=capability,
        messages=messages,
        intent_class="short_answer",
        preset="max_savings",
    )
    assert reasoning["status"] == "applied"
    # P2-5 (D8): "Summarize the incident handoff." scores normal difficulty, so the
    # savings preset can no longer push it below the provider default.
    assert reasoning["applied"] == "reasoning_effort:medium"
    assert 1 <= reasoning["difficulty_level"] <= 10


def test_govern_reasoning_payload_effort_override_drives_tier_none_is_unchanged() -> None:
    # The learned reasoning policy (active, trained) passes an effort_override level: the governor must
    # emit that tier instead of the heuristic one. effort_override=None leaves the heuristic level
    # untouched -- the never-worse cold-start / untrained path.
    messages = [{"role": "user", "content": "hi"}]  # trivially easy -> heuristic emits a low tier
    capability = model_capability_profile("byte_compatible", "gpt-5-mini")
    base = {"model_ref": "gpt-5-mini", "adapter_profile": "byte_compatible", "messages": messages}

    _p_none, m_none = govern_reasoning_payload(
        dict(base), capability=capability, messages=messages, intent_class="conversation",
        preset="balanced", effort_override=None,
    )
    p_hi, m_hi = govern_reasoning_payload(
        dict(base), capability=capability, messages=messages, intent_class="conversation",
        preset="balanced", effort_override=10,
    )
    p_clamp, m_clamp = govern_reasoning_payload(
        dict(base), capability=capability, messages=messages, intent_class="conversation",
        preset="balanced", effort_override=99,
    )

    assert m_none["effort_override"] is None
    assert m_none["difficulty_level"] <= 3            # heuristic easy tier, unchanged (never-worse)
    assert m_hi["effort_override"] == 10
    assert m_hi["difficulty_level"] == 10
    assert p_hi["reasoning_effort"] == "high"          # override lifted the emitted tier
    assert m_clamp["difficulty_level"] == 10           # out-of-range override clamps into [1,10]


def test_byte2_gpt5_never_emits_minimal_reasoning_effort() -> None:
    # BYTE-2: the GPT-5 API rejects reasoning_effort="minimal". The lowest heuristic tier
    # (which would be "minimal" for a trivially-easy prompt under an aggressive preset) must be
    # clamped to "low", and no gpt-5* variant / preset / difficulty may ever emit "minimal".
    messages = [{"role": "user", "content": "hi"}]  # trivially easy -> lowest tier
    for model in ("gpt-5", "gpt-5-mini", "gpt-5-nano", "gpt-5.1"):
        capability = model_capability_profile("byte_compatible", model)
        assert capability["supports_reasoning_effort"] is True
        for preset in ("max_savings", "lowest_latency", "maximum", "balanced", "reliability_first"):
            _payload, reasoning = govern_reasoning_payload(
                {"model_ref": model, "adapter_profile": "byte_compatible", "messages": messages},
                capability=capability, messages=messages, intent_class="short_answer", preset=preset,
            )
            assert reasoning["applied"] != "reasoning_effort:minimal", (model, preset)
            assert _payload["reasoning_effort"] in ("low", "medium", "high"), (model, preset)
    # The easy/aggressive corner specifically lands on "low" (clamped up from "minimal").
    cap = model_capability_profile("byte_compatible", "gpt-5-mini")
    _p, r = govern_reasoning_payload(
        {"model_ref": "gpt-5-mini", "adapter_profile": "byte_compatible", "messages": messages},
        capability=cap, messages=messages, intent_class="short_answer", preset="max_savings",
    )
    assert r["applied"] == "reasoning_effort:low"


def test_byte2_o_series_keeps_minimal_reasoning_effort() -> None:
    # BYTE-2 never-worse guard: the o-series (o1/o3/o4) DOES accept "minimal", so the clamp must
    # NOT regress it -- an easy prompt under an aggressive preset still emits "minimal".
    messages = [{"role": "user", "content": "hi"}]
    for model in ("o1", "o1-mini", "o3", "o3-mini", "o4-mini"):
        capability = model_capability_profile("byte_compatible", model)
        assert capability["supports_reasoning_effort"] is True
        _payload, reasoning = govern_reasoning_payload(
            {"model_ref": model, "adapter_profile": "byte_compatible", "messages": messages},
            capability=capability, messages=messages, intent_class="short_answer", preset="max_savings",
        )
        assert reasoning["applied"] == "reasoning_effort:minimal", model
        assert _payload["reasoning_effort"] == "minimal", model


def test_byte2_emitted_effort_is_always_in_family_vocab() -> None:
    # The emitted reasoning_effort is always a member of the model family's accepted vocabulary,
    # and an unknown reasoning model never emits "minimal".
    assert reasoning_effort_vocab("gpt-5-mini") == ("low", "medium", "high")
    assert reasoning_effort_vocab("o3") == ("minimal", "low", "medium", "high")
    assert reasoning_effort_vocab("some-custom-reasoner") == ("low", "medium", "high")
    # The clamp is order-preserving (rounds an unaccepted tier UP, never below the family floor).
    assert _clamp_reasoning_effort_to_family("minimal", "gpt-5") == "low"
    assert _clamp_reasoning_effort_to_family("minimal", "o3") == "minimal"
    assert _clamp_reasoning_effort_to_family("medium", "gpt-5") == "medium"
    assert _clamp_reasoning_effort_to_family("high", "gpt-5-nano") == "high"
    # An unknown reasoning model (modern-compatible + matched by the "reason" substring, but
    # neither gpt-5 nor o-series) never emits "minimal" -- it falls to the conservative default set.
    messages = [{"role": "user", "content": "hi"}]
    cap = model_capability_profile("byte_compatible", "gpt-reasoner-house")
    assert cap["supports_reasoning_effort"] is True
    assert reasoning_effort_vocab("gpt-reasoner-house") == ("low", "medium", "high")
    _p, r = govern_reasoning_payload(
        {"model_ref": "gpt-reasoner-house", "adapter_profile": "byte_compatible", "messages": messages},
        capability=cap, messages=messages, intent_class="short_answer", preset="max_savings",
    )
    assert r["applied"] != "reasoning_effort:minimal"
    assert _p["reasoning_effort"] in ("low", "medium", "high")


def test_provider_temperature_max_anthropic_vs_openai_compatible() -> None:
    # P0 emission-safety ceiling source: Anthropic Messages caps at 1.0; the
    # OpenAI-compatible, generative, and reasoning families accept up to 2.0.
    assert provider_temperature_max(model_capability_profile("byte_messages", "claude-sonnet-4-6")) == 1.0
    assert provider_temperature_max(model_capability_profile("byte_compatible", "gpt-5-mini")) == 2.0
    assert provider_temperature_max(model_capability_profile("byte_generative", "models/gemini-2.5-pro")) == 2.0
    assert provider_temperature_max(model_capability_profile("byte_reasoning", "o3")) == 2.0
    # A missing/unknown profile defaults to the permissive 2.0 (only Anthropic is restrictive).
    assert provider_temperature_max({}) == 2.0


def test_byte_method_stack_lists_only_methods_that_ran() -> None:
    # B8 (incident): the stack rendered as ["Byte Prompt Cache Alignment", "", "", ""] —
    # placeholder empties for methods that never ran. Only executed methods are listed.
    compiled = compile_prompt_module(
        [{"role": "user", "content": "Say hello."}],
        adapter_profile="byte_compatible",
        model_ref="gpt-5-mini",
        metadata={"session_id": "s-stack"},
    )
    stack = compiled.metrics["byte_method_stack"]
    assert stack[0] == "Byte Prompt Cache Alignment"
    assert all(name for name in stack), f"empty placeholder leaked into the stack: {stack!r}"


def test_output_governor_never_caps_a_capless_plain_model() -> None:
    # P2-2 (D5): a request that sent NO max_tokens is never given an arbitrary
    # ceiling on a non-reasoning model — the old injected cap truncated full
    # answers (the resume-thinness mechanism).
    payload, metrics = govern_output_payload(
        {"model_ref": "gpt-4o-mini", "adapter_profile": "byte_compatible"},
        prompt="Explain the resume in detail.",
        intent_class="explanation",
        preset="balanced",
        output_bound_enabled=True,
        compiler_enabled=True,
        has_response_format=False,
        capability={},
    )
    assert "max_tokens" not in payload
    assert metrics["status"] == "uncapped_passthrough"
    assert metrics["cap_injected"] is False


def test_output_governor_reasoning_cap_carries_headroom_and_is_stamped() -> None:
    # A reasoning model's hidden pass spends from the same budget, so the ONLY
    # Byte-introduced ceiling is reasoning-aware (intent cap x headroom) and the
    # injection is stamped cap_injected for the request card.
    capability = model_capability_profile("byte_compatible", "gpt-5-mini")
    assert capability["supports_reasoning_effort"] is True
    payload, metrics = govern_output_payload(
        {"model_ref": "gpt-5-mini", "adapter_profile": "byte_compatible"},
        prompt="Explain the resume in detail.",
        intent_class="explanation",
        preset="balanced",
        output_bound_enabled=True,
        compiler_enabled=True,
        has_response_format=False,
        capability=capability,
    )
    assert metrics["status"] == "bounded"
    assert metrics["cap_injected"] is True
    assert payload["max_tokens"] == metrics["cap"]
    baseline, _ = govern_output_payload(
        {"model_ref": "gpt-4o-mini", "adapter_profile": "byte_compatible", "max_tokens": 10_000},
        prompt="Explain the resume in detail.",
        intent_class="explanation",
        preset="balanced",
        output_bound_enabled=True,
        compiler_enabled=True,
        has_response_format=False,
        capability={},
    )
    # The reasoning ceiling is a multiple of the plain intent cap (headroom).
    assert payload["max_tokens"] == int(baseline["max_tokens"]) * 4


def test_output_governor_still_lowers_an_oversized_caller_cap() -> None:
    payload, metrics = govern_output_payload(
        {"model_ref": "gpt-4o-mini", "adapter_profile": "byte_compatible", "max_tokens": 10_000},
        prompt="What is the capital of France?",
        intent_class="short_answer",
        preset="balanced",
        output_bound_enabled=True,
        compiler_enabled=True,
        has_response_format=False,
        capability={},
    )
    assert metrics["status"] == "bounded"
    assert metrics["cap_injected"] is False
    assert metrics["tokens_saved"] > 0
    assert payload["max_tokens"] < 10_000


def test_reasoning_effort_floors_at_provider_default_unless_simple() -> None:
    # P2-5 (D8): savings presets pushed normal-difficulty prompts to minimal/low and
    # starved the answer; the floor is the provider default unless confidently simple.
    capability = model_capability_profile("byte_compatible", "o3-mini")
    messages = [{"role": "user", "content": "Compare the two reconciliation strategies for the ledger and recommend one with reasons."}]
    _payload, reasoning = govern_reasoning_payload(
        {"model_ref": "o3-mini", "adapter_profile": "byte_compatible", "messages": messages},
        capability=capability, messages=messages, intent_class="analysis", preset="max_savings",
    )
    applied = str(reasoning.get("applied") or "")
    assert applied.startswith("reasoning_effort:")
    assert applied.split(":", 1)[1] not in {"minimal", "low"}
    # A confidently simple prompt may still ride the savings tier.
    simple_messages = [{"role": "user", "content": "hi"}]
    _p2, simple = govern_reasoning_payload(
        {"model_ref": "o3-mini", "adapter_profile": "byte_compatible", "messages": simple_messages},
        capability=capability, messages=simple_messages, intent_class="short_answer", preset="max_savings",
    )
    assert str(simple.get("applied") or "").split(":", 1)[1] in {"minimal", "low"}


def test_multi_part_questions_get_at_least_medium_effort() -> None:
    capability = model_capability_profile("byte_compatible", "o3-mini")
    messages = [{"role": "user", "content": "What is the SLA? And what is the refund policy? Also list the escalation owner."}]
    _payload, reasoning = govern_reasoning_payload(
        {"model_ref": "o3-mini", "adapter_profile": "byte_compatible", "messages": messages},
        capability=capability, messages=messages, intent_class="short_answer", preset="max_savings",
    )
    effort = str(reasoning.get("applied") or "").split(":", 1)[1]
    assert effort in {"medium", "high"}
