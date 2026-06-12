"""Unit tests for the Byte Token Economics innovation: real-tokenizer spend planner, measured
realized savings, the prediction overlap gate, and the learned cost-ratio model.

Covers the never-worse guarantees explicitly: the planner's <=0 -> none floor, the net-negative
realized prediction case (surfaced, not hidden), the overlap gate that skips low-overlap prose
predictions, response_format never dead-ending, and the cold-start learned model reproducing the
static 0.0625 / 0.2 ratios bit-for-bit.
"""

from __future__ import annotations

import math

from byte_token_economics import engine as engine_mod
from byte_token_economics.engine import (
    TokenEconomicsResult,
    compute_token_economics,
    economics_feature_vector,
    inject_prediction,
    inject_prefill,
    jaccard_overlap,
    plan_spend,
    realized_token_economics,
)
from byte_token_economics.learned import (
    STATIC_PREDICTION_ACCEPTANCE,
    STATIC_PREDICTION_OUTPUT_RATIO,
    STATIC_PREFILL_ACCEPTANCE,
    STATIC_PREFILL_INPUT_RATIO,
    ByteTokenEconomicsModel,
    cold_start_model,
    deserialize,
    expected_acceptance,
    serialize,
    train_acceptance_model,
)

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _msgs(user_text: str) -> list[dict]:
    return [{"role": "user", "content": user_text}]


def _code_history() -> list[dict]:
    return [
        {"role": "user", "content": "Write a sorter"},
        {"role": "assistant", "content": "```python\ndef sort_items(items):\n    return sorted(items)\n```\n" * 4},
        {"role": "user", "content": "Now make it sort descending"},
    ]


def _refine_history(prior_answer: str, instruction: str) -> list[dict]:
    return [
        {"role": "user", "content": "Explain quicksort"},
        {"role": "assistant", "content": prior_answer},
        {"role": "user", "content": instruction},
    ]


# ---------------------------------------------------------------------------
# R1: tokenizer shim
# ---------------------------------------------------------------------------

def test_tokenizer_shim_default_is_byte_identical_to_char4() -> None:
    for text in ("", "a", "hello world this is a test of the shim", "x" * 257):
        legacy = max(1, (len(text) + 3) // 4)
        assert engine_mod._approx_tokens(text) == legacy
        assert engine_mod._approx_tokens(text, "") == legacy


def test_tokenizer_shim_empty_string_with_model_ref_is_zero() -> None:
    # count_text_tokens returns 0 for empty text; the default-path keeps the legacy floor of 1.
    assert engine_mod._approx_tokens("", "gpt-4") == 0
    assert engine_mod._approx_tokens("") == 1


def test_tokenizer_shim_falls_back_when_tokenizer_import_fails(monkeypatch) -> None:
    import builtins

    real_import = builtins.__import__

    def _boom(name, *args, **kwargs):
        if name == "byte_api.byte_tokenizer" or name.endswith("byte_tokenizer"):
            raise ImportError("simulated missing tokenizer")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _boom)
    text = "some text that should fall back cleanly"
    assert engine_mod._approx_tokens(text, "gpt-4") == max(1, (len(text) + 3) // 4)


def test_tokenizer_shim_with_model_ref_uses_count_text_tokens(monkeypatch) -> None:
    calls: dict[str, object] = {}

    def _fake_count(text, *, model_ref="", adapter_profile=""):
        calls["text"] = text
        calls["model_ref"] = model_ref
        calls["adapter_profile"] = adapter_profile
        return 999

    import byte_api.byte_tokenizer as tok

    monkeypatch.setattr(tok, "count_text_tokens", _fake_count)
    out = engine_mod._approx_tokens("payload", "gpt-4o", "byte_compatible")
    assert out == 999
    assert calls == {"text": "payload", "model_ref": "gpt-4o", "adapter_profile": "byte_compatible"}


# ---------------------------------------------------------------------------
# R2: realized savings
# ---------------------------------------------------------------------------

def test_realized_prediction_accepted_tokens_book_zero_dollars() -> None:
    # E12: predicted-output acceptance is a LATENCY feature — the provider bills accepted predicted
    # tokens at the normal completion price, so they must book ZERO realized dollars. The old code
    # credited 0.9375x output price per accepted token, inflating dashboards and training labels.
    usage = {"prediction_accepted_tokens": 1000, "prediction_rejected_tokens": 0, "completion_tokens": 1000}
    out = realized_token_economics(usage, input_price_per_million=5.0, output_price_per_million=15.0)
    assert out["prediction_savings_usd"] == 0.0
    assert out["realized_savings_usd"] == 0.0
    assert out["net_negative"] is False
    # The latency-side telemetry still reports the acceptance.
    assert math.isclose(out["prediction_acceptance_rate"], 1.0, rel_tol=1e-9)
    assert math.isclose(out["output_token_reduction"], 1000 / 2000, rel_tol=1e-9)


def test_realized_prediction_rejection_penalty_only() -> None:
    # Rejected predicted tokens are billed as completion output ON TOP of the final answer: a pure
    # penalty. Accepted tokens contribute no dollar credit to offset it.
    usage = {"prediction_accepted_tokens": 1000, "prediction_rejected_tokens": 10, "completion_tokens": 1000}
    out = realized_token_economics(usage, input_price_per_million=5.0, output_price_per_million=15.0)
    out_price = 15.0 / 1_000_000
    expected = -(10 * out_price)
    assert math.isclose(out["prediction_savings_usd"], expected, rel_tol=1e-9)
    assert math.isclose(out["realized_savings_usd"], expected, rel_tol=1e-9)
    assert out["realized_savings_usd"] < 0
    assert out["net_negative"] is True
    assert math.isclose(out["prediction_acceptance_rate"], 1000 / 1010, rel_tol=1e-9)


def test_realized_prediction_net_negative_is_surfaced_not_hidden() -> None:
    # Low acceptance: 50 accepted, 950 rejected. Rejected tokens are billed full output, so this is
    # a clear net loss that MUST surface as negative, not clamp to zero.
    usage = {"prediction_accepted_tokens": 50, "prediction_rejected_tokens": 950, "completion_tokens": 2000}
    out = realized_token_economics(usage, input_price_per_million=1.0, output_price_per_million=10.0)
    out_price = 10.0 / 1_000_000
    expected = -(950 * out_price)
    assert expected < 0
    assert math.isclose(out["realized_savings_usd"], expected, rel_tol=1e-9)
    assert out["realized_savings_usd"] < 0
    assert out["net_negative"] is True
    assert math.isclose(out["prediction_acceptance_rate"], 50 / 1000, rel_tol=1e-9)


def test_realized_cache_read_and_write_premium() -> None:
    # E12: the cache READ discount uses the authoritative settings ratio (default 0.5), not the old
    # hardcoded 0.1 that valued reads at 0.9x input price (a ~1.8x overstatement at the default).
    usage = {"cached_input_tokens": 10000, "cache_creation_tokens": 2000}
    out = realized_token_economics(usage, input_price_per_million=3.0, output_price_per_million=6.0)
    in_price = 3.0 / 1_000_000
    read_savings = 10000 * in_price * (1 - 0.5)
    write_premium = 2000 * in_price * (1.25 - 1.0)
    assert math.isclose(out["cache_read_savings_usd"], read_savings, rel_tol=1e-9)
    assert math.isclose(out["cache_write_premium_usd"], write_premium, rel_tol=1e-9)
    assert math.isclose(out["realized_savings_usd"], read_savings - write_premium, rel_tol=1e-9)


def test_realized_cache_read_ratio_follows_settings(monkeypatch) -> None:
    # The ratio is read from get_settings().provider_cached_input_price_ratio so realized numbers
    # always match the billing path's ratio, env-overridable.
    from byte_api import config as byte_config

    monkeypatch.setenv("BYTE_PROVIDER_CACHED_INPUT_PRICE_RATIO", "0.25")
    byte_config.get_settings.cache_clear()
    try:
        usage = {"cached_input_tokens": 1000}
        out = realized_token_economics(usage, input_price_per_million=2.0, output_price_per_million=4.0)
        in_price = 2.0 / 1_000_000
        assert math.isclose(out["cache_read_savings_usd"], 1000 * in_price * (1 - 0.25), rel_tol=1e-9)
    finally:
        monkeypatch.delenv("BYTE_PROVIDER_CACHED_INPUT_PRICE_RATIO", raising=False)
        byte_config.get_settings.cache_clear()


def test_realized_cache_write_only_is_net_negative() -> None:
    # A cache creation that earned no read this request is a pure premium => negative net.
    usage = {"cache_creation_tokens": 5000}
    out = realized_token_economics(usage, input_price_per_million=2.0, output_price_per_million=4.0)
    assert out["realized_savings_usd"] < 0
    assert out["net_negative"] is True


def test_realized_empty_usage_is_zero() -> None:
    out = realized_token_economics({}, input_price_per_million=5.0, output_price_per_million=15.0)
    assert out["realized_savings_usd"] == 0.0
    assert out["net_negative"] is False
    assert out["prediction_acceptance_rate"] == 0.0
    assert out["output_token_reduction"] == 0.0


def test_realized_alias_keys_are_read() -> None:
    usage = {"accepted_prediction_tokens": 100, "rejected_prediction_tokens": 0, "cache_read_input_tokens": 500}
    out = realized_token_economics(usage, input_price_per_million=1.0, output_price_per_million=10.0)
    assert out["prediction_accepted_tokens"] == 100
    assert out["cache_read_tokens"] == 500
    assert out["realized_savings_usd"] > 0


def test_realized_output_token_reduction() -> None:
    usage = {"prediction_accepted_tokens": 300, "prediction_rejected_tokens": 0, "completion_tokens": 700}
    out = realized_token_economics(usage, input_price_per_million=1.0, output_price_per_million=10.0)
    assert math.isclose(out["output_token_reduction"], 300 / 1000, rel_tol=1e-9)


# ---------------------------------------------------------------------------
# R3: planner argmax + <=0 floor + response_format fallback
# ---------------------------------------------------------------------------

def test_planner_prediction_never_books_positive_dollars() -> None:
    # Realization credits accepted predicted tokens ZERO dollars (prediction is a latency
    # feature), so even a high-acceptance prediction must not win the priced dollar argmax.
    result = plan_spend(
        _code_history(),
        capability={"family": "compatible", "supports_prediction": True},
        intent_class="code_edit",
        model_ref="gpt-4.1",
        input_price=2.0,
        output_price=10.0,
        expected_acceptance=0.95,
    )
    assert result.strategy == "none"
    assert result.status == "not_worth_it"
    assert result.expected_net_savings_usd <= 0.0
    assert result.expected_acceptance == 0.95


def test_planner_floor_picks_none_when_best_net_non_positive() -> None:
    # A prediction with very low acceptance has negative expected net for every predicted token.
    result = plan_spend(
        _code_history(),
        capability={"family": "compatible", "supports_prediction": True},
        intent_class="code_edit",
        model_ref="gpt-4.1",
        input_price=2.0,
        output_price=10.0,
        expected_acceptance=0.05,
    )
    assert result.strategy == "none"
    assert result.status == "not_worth_it"
    assert result.expected_net_savings_usd <= 0.0


def test_planner_prediction_net_matches_realization_dollar_model() -> None:
    # Expected dollars = -(1-acc) * predicted_tokens * out_price: <= 0 by construction, strictly
    # less negative as acceptance rises (the rejected-token penalty is the only priced effect).
    high = plan_spend(
        _code_history(), capability={"family": "compatible", "supports_prediction": True},
        intent_class="code_edit", model_ref="gpt-4.1", input_price=1.0, output_price=10.0,
        expected_acceptance=0.9,
    )
    low = plan_spend(
        _code_history(), capability={"family": "compatible", "supports_prediction": True},
        intent_class="code_edit", model_ref="gpt-4.1", input_price=1.0, output_price=10.0,
        expected_acceptance=0.4,
    )
    assert high.strategy == "none" and low.strategy == "none"
    assert high.expected_net_savings_usd <= 0.0
    assert low.expected_net_savings_usd < high.expected_net_savings_usd


def test_planner_acceptance_dict_conditions_only_named_strategies() -> None:
    # A model conditioned only on prediction must leave prefill at its static ratio.
    result = plan_spend(
        _msgs("Return as JSON please"),
        capability={"family": "messages"},
        intent_class="short_answer",
        model_ref="claude-4.5",
        input_price=3.0,
        output_price=15.0,
        expected_acceptance={"prediction_injection": 0.1},
    )
    assert result.strategy == "assistant_prefill"
    assert math.isclose(result.expected_acceptance, STATIC_PREFILL_ACCEPTANCE, rel_tol=1e-12)


def test_planner_acceptance_dict_applies_to_named_strategy() -> None:
    result = plan_spend(
        _code_history(),
        capability={"family": "compatible", "supports_prediction": True},
        intent_class="code_edit",
        model_ref="gpt-4.1",
        input_price=2.0,
        output_price=10.0,
        expected_acceptance={"prediction_injection": 0.4},
    )
    assert result.expected_acceptance == 0.4
    assert result.strategy == "none"


def test_planner_response_format_messages_family_uses_prefill_not_dead_end() -> None:
    # Even with a non-JSON-looking instruction, response_format must route to a JSON prefill.
    result = plan_spend(
        _msgs("Tell me about cats"),
        capability={"family": "messages"},
        intent_class="conversation",
        has_response_format=True,
        model_ref="claude-4.5",
        input_price=3.0,
        output_price=15.0,
    )
    assert result.strategy == "assistant_prefill"
    assert result.status == "prefill_ready"
    assert result.prefill_tokens > 0


def test_planner_response_format_compatible_uses_structured_decoding() -> None:
    result = plan_spend(
        _msgs("Return the user record"),
        capability={"family": "compatible", "supports_prediction": True, "supports_structured_output": True},
        intent_class="structured_output",
        has_response_format=True,
        model_ref="gpt-4o",
        input_price=2.0,
        output_price=8.0,
        schema_token_estimate=200,
    )
    assert result.strategy == "structured_decoding"
    assert result.status == "structured_ready"
    assert result.expected_net_savings_usd > 0


def test_planner_response_format_no_structured_support_falls_back_to_conflict() -> None:
    # compatible + prediction but NO structured support and NO prefill => response_format conflict
    # rather than a dead-end / silent prediction injection.
    result = plan_spend(
        _code_history(),
        capability={"family": "compatible", "supports_prediction": True},
        intent_class="code_edit",
        has_response_format=True,
        model_ref="gpt-4.1",
        input_price=2.0,
        output_price=10.0,
    )
    assert result.strategy == "none"
    assert result.status == "response_format_conflict"


def test_planner_unsupported_when_no_capability() -> None:
    result = plan_spend(_msgs("hi"), capability={})
    assert result.status == "unsupported"
    assert result.strategy == "none"


def test_planner_protected_full_generation() -> None:
    result = plan_spend(
        _msgs("Generate a whole file"),
        capability={"family": "messages"},
        intent_class="full_generation",
        preset="balanced",
    )
    assert result.status == "protected"


def test_planner_priceless_caller_is_byte_identical_priority() -> None:
    # With no prices the planner falls back to legacy priority (prefill > structured > prediction)
    # and produces the legacy statuses, exactly like compute_token_economics did before.
    result = plan_spend(
        _msgs("Return as JSON please"),
        capability={"family": "messages"},
        intent_class="short_answer",
    )
    assert result.strategy == "assistant_prefill"
    assert result.status == "prefill_ready"
    assert result.estimated_input_cost_ratio == 0.2


# ---------------------------------------------------------------------------
# R4: prediction overlap gate
# ---------------------------------------------------------------------------

def test_overlap_gate_skips_low_overlap_prose_prediction() -> None:
    prior = "Quicksort is a divide and conquer algorithm that partitions an array around a pivot. " * 5
    # Instruction pivots to a totally unrelated topic => low overlap => skip prediction.
    msgs = _refine_history(prior, "Now write me a poem about the ocean and seagulls")
    content = engine_mod._build_prediction_content(msgs, "refine")
    assert content == ""


def test_overlap_gate_keeps_high_overlap_prose_prediction() -> None:
    prior = "Quicksort is a divide and conquer sorting algorithm that partitions an array around a pivot element. " * 4
    msgs = _refine_history(prior, "Refine the quicksort partition pivot explanation and the array divide step")
    content = engine_mod._build_prediction_content(msgs, "refine")
    assert content != ""
    assert "Quicksort" in content


def test_overlap_gate_exempts_code_edit_with_terse_instruction() -> None:
    # Terse code-edit directive shares no tokens with the code block, but the code is the re-emit
    # target and is provider-verified, so prediction is kept.
    msgs = _code_history()
    assert jaccard_overlap(msgs[1]["content"], msgs[2]["content"]) < 0.12
    content = engine_mod._build_prediction_content(msgs, "code_edit")
    assert content != ""
    assert "sort_items" in content


def test_active_content_preferred_for_code_edits() -> None:
    active = "def widget(state):\n    return render(state)\n" * 5
    msgs = [
        {"role": "user", "content": "Refactor the widget"},
        {"role": "assistant", "content": "```python\ndef tiny():\n    pass\n```"},
        {"role": "user", "content": "rename widget to panel"},
    ]
    content = engine_mod._build_prediction_content(msgs, "code_edit", active_content=active)
    assert "widget" in content
    assert content.startswith("def widget")


def test_prediction_token_capped_via_shim() -> None:
    big = "x" * 100000
    msgs = [
        {"role": "user", "content": "edit"},
        {"role": "assistant", "content": f"```python\n{big}\n```"},
        {"role": "user", "content": "update"},
    ]
    content = engine_mod._build_prediction_content(msgs, "code_edit", token_cap=100)
    # char//4 fallback => <=100 tokens means <=~400 chars; capped well under the original 100k.
    assert engine_mod._approx_tokens(content) <= 100
    assert len(content) < 1000


def test_jaccard_overlap_basic() -> None:
    assert jaccard_overlap("the quick brown fox", "the quick brown fox") == 1.0
    assert jaccard_overlap("apple banana", "cherry date") == 0.0
    assert 0.0 < jaccard_overlap("the cat sat", "the dog sat") < 1.0
    assert jaccard_overlap("", "anything") == 0.0


# ---------------------------------------------------------------------------
# R5: learned cost-ratio model
# ---------------------------------------------------------------------------

def test_cold_start_reproduces_static_prediction_ratio() -> None:
    model = cold_start_model(org_id=7, kind="byte_token_economics")
    acc = expected_acceptance(model, {"prediction_eligible": 1.0})
    assert math.isclose(acc, STATIC_PREDICTION_ACCEPTANCE, rel_tol=1e-12)
    assert math.isclose(acc, 1.0 - STATIC_PREDICTION_OUTPUT_RATIO, rel_tol=1e-12)


def test_cold_start_reproduces_static_prefill_ratio() -> None:
    model = cold_start_model(org_id=7, kind="byte_token_economics")
    acc = expected_acceptance(model, {"prediction_eligible": 0.0, "prefill_eligible": 1.0})
    assert math.isclose(acc, STATIC_PREFILL_ACCEPTANCE, rel_tol=1e-12)
    assert math.isclose(acc, 1.0 - STATIC_PREFILL_INPUT_RATIO, rel_tol=1e-12)


def test_cold_start_source_and_metadata() -> None:
    model = cold_start_model(org_id=3, kind="byte_token_economics", version=5)
    assert model.source == "cold_start"
    assert model.n_train == 0
    assert model.org_id == 3
    assert model.version == 5
    assert len(model.weights) == 15


def test_serialize_deserialize_round_trip_cold_start() -> None:
    model = cold_start_model(org_id=11, kind="byte_token_economics", version=2)
    blob = serialize(model)
    restored = deserialize(blob)
    assert restored is not None
    assert restored.org_id == 11
    assert restored.version == 2
    assert restored.source == "cold_start"
    assert restored.weights == model.weights
    assert restored.bias == model.bias
    # The restored model scores identically.
    feats = {"prediction_eligible": 1.0}
    assert math.isclose(expected_acceptance(restored, feats), expected_acceptance(model, feats), rel_tol=1e-12)


def test_serialize_deserialize_round_trip_trained() -> None:
    examples = []
    # acceptance correlates with overlap: high overlap -> high acceptance.
    for i in range(40):
        overlap = (i % 10) / 10.0
        examples.append({
            "features": {"prediction_eligible": 1.0, "overlap": overlap, "prompt_tokens_log": 5.0},
            "label": min(1.0, 0.2 + 0.7 * overlap),
            "weight": 1.0,
        })
    model = train_acceptance_model(examples, org_id=1, kind="byte_token_economics", version=1)
    assert model.source == "trained"
    blob = serialize(model)
    restored = deserialize(blob)
    assert restored is not None
    feats = {"prediction_eligible": 1.0, "overlap": 0.9, "prompt_tokens_log": 5.0}
    assert math.isclose(expected_acceptance(restored, feats), expected_acceptance(model, feats), rel_tol=1e-9)


def test_trained_model_learns_overlap_signal() -> None:
    examples = []
    for i in range(60):
        overlap = (i % 10) / 10.0
        examples.append({
            "features": {"prediction_eligible": 1.0, "overlap": overlap, "prompt_tokens_log": 5.0},
            "label": min(1.0, max(0.0, 0.1 + 0.85 * overlap)),
            "weight": 1.0,
        })
    model = train_acceptance_model(examples, org_id=1, kind="byte_token_economics", version=1)
    low = expected_acceptance(model, {"prediction_eligible": 1.0, "overlap": 0.05, "prompt_tokens_log": 5.0})
    high = expected_acceptance(model, {"prediction_eligible": 1.0, "overlap": 0.95, "prompt_tokens_log": 5.0})
    assert high > low
    assert 0.0 <= low <= 1.0 and 0.0 <= high <= 1.0


def test_train_falls_back_to_cold_start_on_sparse_data() -> None:
    model = train_acceptance_model([{"features": {}, "label": 0.5}], org_id=2, kind="byte_token_economics", version=0)
    assert model.source == "cold_start"
    assert math.isclose(expected_acceptance(model, {"prediction_eligible": 1.0}), STATIC_PREDICTION_ACCEPTANCE, rel_tol=1e-12)


def test_train_falls_back_to_cold_start_on_single_class_labels() -> None:
    examples = [{"features": {"overlap": i / 10.0}, "label": 0.5, "weight": 1.0} for i in range(20)]
    model = train_acceptance_model(examples, org_id=2, kind="byte_token_economics", version=0)
    assert model.source == "cold_start"


def test_expected_acceptance_always_clamped_to_unit_interval() -> None:
    rogue = ByteTokenEconomicsModel(
        org_id=0, kind="byte_token_economics", version=0,
        weights=[100.0] * 15, bias=50.0,
        feature_means=[0.0] * 15, feature_scales=[1.0] * 15, n_train=5, r2=0.0, source="trained",
    )
    assert expected_acceptance(rogue, {"prediction_eligible": 1.0}) == 1.0
    rogue_low = ByteTokenEconomicsModel(
        org_id=0, kind="byte_token_economics", version=0,
        weights=[-100.0] * 15, bias=-50.0,
        feature_means=[0.0] * 15, feature_scales=[1.0] * 15, n_train=5, r2=0.0, source="trained",
    )
    assert expected_acceptance(rogue_low, {"prediction_eligible": 1.0}) == 0.0


def test_deserialize_rejects_garbage() -> None:
    assert deserialize(None) is None
    assert deserialize("") is None
    assert deserialize("not json") is None
    assert deserialize("{}") is None
    assert deserialize({"no_weights": True}) is None


def test_short_weight_vector_scores_without_misalignment() -> None:
    # An older serialized model with fewer weights must still score (loop bounds to min length).
    model = ByteTokenEconomicsModel(
        org_id=0, kind="byte_token_economics", version=0,
        weights=[0.0, 0.0, 0.0], bias=0.8,
        feature_means=[0.0, 0.0, 0.0], feature_scales=[1.0, 1.0, 1.0], n_train=5, r2=0.0, source="trained",
    )
    assert math.isclose(expected_acceptance(model, {"prediction_eligible": 1.0}), 0.8, rel_tol=1e-12)


# ---------------------------------------------------------------------------
# feature vector wiring + injectors with new kwargs
# ---------------------------------------------------------------------------

def test_economics_feature_vector_shape_and_overlap() -> None:
    feats = economics_feature_vector(
        _code_history(),
        capability={"family": "compatible", "supports_prediction": True},
        intent_class="code_edit",
        model_ref="gpt-4.1",
    )
    assert feats["intent_code_edit"] == 1.0
    assert feats["family_compatible"] == 1.0
    assert feats["prediction_eligible"] == 1.0
    assert feats["prompt_tokens_log"] > 0.0
    assert 0.0 <= feats["overlap"] <= 1.0


def test_inject_prediction_threads_active_content() -> None:
    active = "def panel(state):\n    return draw(state)\n" * 5
    msgs = [
        {"role": "user", "content": "build panel"},
        {"role": "assistant", "content": "```python\ndef x():\n    pass\n```"},
        {"role": "user", "content": "tweak panel"},
    ]
    result = TokenEconomicsResult(
        status="prediction_ready", strategy="prediction_injection",
        prefill_tokens=0, predicted_tokens=50,
        estimated_input_cost_ratio=1.0, estimated_output_cost_ratio=0.0625, estimated_savings_pct=0.0,
    )
    payload = {"model_ref": "gpt-4.1", "messages": msgs}
    out = inject_prediction(payload, result, msgs, "code_edit", active_content=active)
    assert out["prediction"]["content"].startswith("def panel")


def test_inject_prefill_response_format_fallback_does_not_drop() -> None:
    # planner chose prefill for a response_format request whose detected format is JSON.
    msgs = _msgs("Tell me a story")
    result = TokenEconomicsResult(
        status="prefill_ready", strategy="assistant_prefill",
        prefill_tokens=1, predicted_tokens=0,
        estimated_input_cost_ratio=0.2, estimated_output_cost_ratio=1.0, estimated_savings_pct=0.0,
    )
    injected = inject_prefill(msgs, result, "json")
    assert injected[-1]["role"] == "assistant"
    assert injected[-1]["content"] == "{"


# ---------------------------------------------------------------------------
# compute_token_economics wrapper: defaults stay byte-identical
# ---------------------------------------------------------------------------

def test_compute_wrapper_default_matches_legacy_contract() -> None:
    result = compute_token_economics(
        _msgs("Return JSON"),
        capability={"family": "messages"},
        intent_class="short_answer",
    )
    assert result.status == "prefill_ready"
    assert result.strategy == "assistant_prefill"
    assert result.estimated_input_cost_ratio == 0.2
    # the additive fields exist with safe defaults
    assert result.expected_net_savings_usd == 0.0


def test_compute_wrapper_engages_planner_with_prices() -> None:
    # With prices the dollar argmax (not the legacy priority order) decides: the realization-
    # aligned prediction net is <= 0, so the floor returns none — proof the prices threaded.
    result = compute_token_economics(
        _code_history(),
        capability={"family": "compatible", "supports_prediction": True},
        intent_class="code_edit",
        model_ref="gpt-4.1",
        input_price=2.0,
        output_price=10.0,
        expected_acceptance=0.9,
    )
    assert result.strategy == "none"
    assert result.status == "not_worth_it"
    assert result.expected_net_savings_usd <= 0.0
