from __future__ import annotations

from byte_provider_arbitrage.engine import (
    ByteArbitrageResult,
    arbitrage_metrics,
    build_arbitrage_registry,
    canonical_model_name,
    detect_provider_channel,
    find_cheapest_channel,
)


def _alias(
    alias: str,
    model_ref: str,
    input_price: float,
    output_price: float,
    endpoint_url: str = "https://api.openai.com/v1",
    adapter_profile: str = "byte_compatible",
    enabled: bool = True,
) -> dict:
    return {
        "alias": alias,
        "model_ref": model_ref,
        "input_price_per_million": input_price,
        "output_price_per_million": output_price,
        "endpoint_url": endpoint_url,
        "adapter_profile": adapter_profile,
        "enabled": enabled,
    }


def test_canonical_claude_models() -> None:
    assert canonical_model_name("claude-4.7-opus-20250514") == "claude-4.7-opus"
    assert canonical_model_name("claude-opus-4.7") == "claude-4.7-opus"
    assert canonical_model_name("claude-4.6-sonnet-20250401") == "claude-4.6-sonnet"
    assert canonical_model_name("claude-sonnet-4.6") == "claude-4.6-sonnet"
    assert canonical_model_name("claude-4.5-haiku") == "claude-4.5-haiku"
    assert canonical_model_name("claude-3.5-sonnet-20241022") == "claude-3.5-sonnet"


def test_canonical_gpt_models() -> None:
    assert canonical_model_name("gpt-5") == "gpt-5"
    assert canonical_model_name("gpt-4.1") == "gpt-4.1"
    assert canonical_model_name("gpt-4.1-mini") == "gpt-4.1-mini"
    assert canonical_model_name("gpt-4o") == "gpt-4o"
    assert canonical_model_name("gpt-4o-mini-2024-07-18") == "gpt-4o-mini"


def test_canonical_gemini_models() -> None:
    assert canonical_model_name("gemini-2.5-pro-preview-0506") == "gemini-2.5-pro"
    assert canonical_model_name("gemini-2.5-flash") == "gemini-2.5-flash"
    assert canonical_model_name("models/gemini-1.5-pro") == "gemini-1.5-pro"


def test_canonical_deepseek_models() -> None:
    assert canonical_model_name("deepseek-v4-flash") == "deepseek-v4-flash"
    assert canonical_model_name("deepseek-v4-pro") == "deepseek-v4-pro"
    assert canonical_model_name("deepseek-v3") == "deepseek-v3"
    assert canonical_model_name("deepseek-r1") == "deepseek-r1"
    assert canonical_model_name("deepseek-chat") == "deepseek-chat"


def test_canonical_reasoning_models() -> None:
    assert canonical_model_name("o3") == "o3"
    assert canonical_model_name("o3-mini") == "o3-mini"
    assert canonical_model_name("o4-mini") == "o4-mini"
    assert canonical_model_name("o1") == "o1"


def test_canonical_llama_models() -> None:
    assert canonical_model_name("llama-4-maverick") == "llama-4-maverick"
    assert canonical_model_name("llama-4-scout") == "llama-4-scout"
    assert canonical_model_name("meta-llama/llama-3.3-70b") == "llama-3.3-70b"


def test_canonical_strips_prefixes() -> None:
    assert canonical_model_name("anthropic.claude-4.7-opus") == "claude-4.7-opus"
    assert canonical_model_name("us.claude-4.6-sonnet") == "claude-4.6-sonnet"
    assert canonical_model_name("models/gemini-2.5-pro") == "gemini-2.5-pro"


def test_canonical_empty_string() -> None:
    assert canonical_model_name("") == ""


def test_detect_provider_bedrock() -> None:
    assert detect_provider_channel("https://bedrock-runtime.us-east-1.amazonaws.com", "") == "aws_bedrock"
    assert detect_provider_channel("", "bedrock") == "aws_bedrock"


def test_detect_provider_vertex() -> None:
    assert detect_provider_channel("https://us-east1-aiplatform.googleapis.com", "") == "gcp_vertex"


def test_detect_provider_anthropic() -> None:
    assert detect_provider_channel("https://api.anthropic.com/v1", "") == "anthropic_direct"
    assert detect_provider_channel("", "byte_messages") == "anthropic_direct"


def test_detect_provider_openai() -> None:
    assert detect_provider_channel("https://api.openai.com/v1", "") == "openai_direct"
    assert detect_provider_channel("", "byte_compatible") == "openai_direct"


def test_detect_provider_google() -> None:
    assert detect_provider_channel("https://generativelanguage.googleapis.com", "") == "google_direct"
    assert detect_provider_channel("", "byte_generative") == "google_direct"


def test_detect_provider_deepseek() -> None:
    assert detect_provider_channel("https://api.deepseek.com/v1", "") == "deepseek_direct"
    assert detect_provider_channel("https://api.deepseek.com/v1", "byte_compatible") == "deepseek_direct"
    assert detect_provider_channel("", "byte_reasoning") == "deepseek_direct"


def test_compatible_provider_hosts_override_adapter_shape() -> None:
    assert detect_provider_channel("https://api.together.xyz/v1", "byte_compatible") == "together_ai"
    assert detect_provider_channel("https://api.fireworks.ai/inference/v1", "byte_compatible") == "fireworks_ai"
    assert detect_provider_channel("https://api.groq.com/openai/v1", "byte_compatible") == "groq"


def test_detect_provider_azure() -> None:
    assert detect_provider_channel("https://my-resource.openai.azure.com", "") == "azure_openai"


def test_detect_provider_unknown() -> None:
    assert detect_provider_channel("https://my-custom-api.local", "custom_adapter") == "unknown"


def test_build_registry_groups_by_canonical() -> None:
    aliases = [
        _alias("claude-direct", "claude-4.7-opus-20250514", 15.0, 75.0, "https://api.anthropic.com/v1", "byte_messages"),
        _alias("claude-bedrock", "anthropic.claude-4.7-opus", 12.0, 60.0, "https://bedrock.us-east-1.amazonaws.com", "bedrock"),
        _alias("gpt-direct", "gpt-4o", 2.5, 10.0, "https://api.openai.com/v1", "byte_compatible"),
    ]
    registry = build_arbitrage_registry(aliases)
    assert "claude-4.7-opus" in registry
    assert len(registry["claude-4.7-opus"]) == 2
    assert "gpt-4o" in registry
    assert len(registry["gpt-4o"]) == 1


def test_build_registry_skips_empty_model_ref() -> None:
    aliases = [_alias("empty", "", 1.0, 2.0)]
    registry = build_arbitrage_registry(aliases)
    assert len(registry) == 0


def test_find_cheapest_single_channel() -> None:
    aliases = [
        _alias("claude-direct", "claude-4.7-opus", 15.0, 75.0),
    ]
    registry = build_arbitrage_registry(aliases)
    result = find_cheapest_channel(
        registry,
        current_alias="claude-direct",
        current_model_ref="claude-4.7-opus",
        current_input_price=15.0,
        current_output_price=75.0,
    )
    assert result.status == "single_channel"
    assert result.selected_alias == "claude-direct"
    assert result.savings_pct == 0.0


def test_find_cheapest_arbitraged() -> None:
    aliases = [
        _alias("claude-direct", "claude-4.7-opus", 15.0, 75.0, "https://api.anthropic.com/v1", "byte_messages"),
        _alias("claude-bedrock", "anthropic.claude-4.7-opus", 10.0, 50.0, "https://bedrock.us-east-1.amazonaws.com", "bedrock"),
    ]
    registry = build_arbitrage_registry(aliases)
    result = find_cheapest_channel(
        registry,
        current_alias="claude-direct",
        current_model_ref="claude-4.7-opus",
        current_input_price=15.0,
        current_output_price=75.0,
        current_endpoint_url="https://api.anthropic.com/v1",
        current_adapter_profile="byte_messages",
    )
    assert result.status == "arbitraged"
    assert result.selected_alias == "claude-bedrock"
    assert result.savings_pct > 0.05
    assert result.selected_input_price == 10.0
    assert result.selected_output_price == 50.0


def test_find_cheapest_current_is_cheapest() -> None:
    aliases = [
        _alias("claude-bedrock", "anthropic.claude-4.7-opus", 10.0, 50.0, "https://bedrock.us-east-1.amazonaws.com", "bedrock"),
        _alias("claude-direct", "claude-4.7-opus", 15.0, 75.0, "https://api.anthropic.com/v1", "byte_messages"),
    ]
    registry = build_arbitrage_registry(aliases)
    result = find_cheapest_channel(
        registry,
        current_alias="claude-bedrock",
        current_model_ref="anthropic.claude-4.7-opus",
        current_input_price=10.0,
        current_output_price=50.0,
        current_endpoint_url="https://bedrock.us-east-1.amazonaws.com",
        current_adapter_profile="bedrock",
    )
    assert result.status == "current_is_cheapest"
    assert result.selected_alias == "claude-bedrock"


def test_find_cheapest_below_threshold() -> None:
    aliases = [
        _alias("claude-direct", "claude-4.7-opus", 15.0, 75.0, "https://api.anthropic.com/v1", "byte_messages"),
        _alias("claude-other", "claude-4.7-opus", 14.5, 73.0, "https://api2.anthropic.com/v1", "byte_messages"),
    ]
    registry = build_arbitrage_registry(aliases)
    result = find_cheapest_channel(
        registry,
        current_alias="claude-direct",
        current_model_ref="claude-4.7-opus",
        current_input_price=15.0,
        current_output_price=75.0,
        min_savings_pct=0.10,
    )
    assert result.status == "below_threshold"


def test_find_cheapest_zero_price() -> None:
    aliases = [
        _alias("free-a", "claude-4.7-opus", 0.0, 0.0),
        _alias("free-b", "claude-4.7-opus", 0.0, 0.0),
    ]
    registry = build_arbitrage_registry(aliases)
    result = find_cheapest_channel(
        registry,
        current_alias="free-a",
        current_model_ref="claude-4.7-opus",
        current_input_price=0.0,
        current_output_price=0.0,
    )
    assert result.status == "zero_price"


def test_find_cheapest_skips_disabled() -> None:
    aliases = [
        _alias("claude-direct", "claude-4.7-opus", 15.0, 75.0, "https://api.anthropic.com/v1", "byte_messages"),
        _alias("claude-cheap", "claude-4.7-opus", 5.0, 25.0, "https://bedrock.amazonaws.com", "bedrock", enabled=False),
    ]
    registry = build_arbitrage_registry(aliases)
    result = find_cheapest_channel(
        registry,
        current_alias="claude-direct",
        current_model_ref="claude-4.7-opus",
        current_input_price=15.0,
        current_output_price=75.0,
    )
    assert result.status == "current_is_cheapest"


def test_find_cheapest_output_weight_bias() -> None:
    aliases = [
        _alias("a", "claude-4.7-opus", 20.0, 50.0, "https://api.anthropic.com/v1", "byte_messages"),
        _alias("b", "claude-4.7-opus", 5.0, 80.0, "https://bedrock.amazonaws.com", "bedrock"),
    ]
    registry = build_arbitrage_registry(aliases)
    result = find_cheapest_channel(
        registry,
        current_alias="a",
        current_model_ref="claude-4.7-opus",
        current_input_price=20.0,
        current_output_price=50.0,
        input_weight=0.4,
        output_weight=0.6,
    )
    assert result.selected_alias == "a"


def test_arbitrage_metrics_structure() -> None:
    result = ByteArbitrageResult(
        original_alias="claude-direct",
        selected_alias="claude-bedrock",
        canonical_model="claude-4.7-opus",
        original_input_price=15.0,
        original_output_price=75.0,
        selected_input_price=10.0,
        selected_output_price=50.0,
        savings_pct=0.333333,
        provider_channel="aws_bedrock",
        status="arbitraged",
        candidates_evaluated=2,
    )
    metrics = arbitrage_metrics(result)
    assert metrics["status"] == "arbitraged"
    assert metrics["canonical_model"] == "claude-4.7-opus"
    assert metrics["savings_pct"] == 0.333333
    assert metrics["input_price_delta"] == 5.0
    assert metrics["output_price_delta"] == 25.0
    assert metrics["candidates_evaluated"] == 2


def test_three_way_arbitrage() -> None:
    aliases = [
        _alias("claude-direct", "claude-4.6-sonnet", 3.0, 15.0, "https://api.anthropic.com/v1", "byte_messages"),
        _alias("claude-bedrock", "anthropic.claude-4.6-sonnet", 2.5, 12.0, "https://bedrock.us-east-1.amazonaws.com", "bedrock"),
        _alias("claude-vertex", "claude-4.6-sonnet", 2.0, 10.0, "https://us-east1-aiplatform.googleapis.com", "vertex"),
    ]
    registry = build_arbitrage_registry(aliases)
    result = find_cheapest_channel(
        registry,
        current_alias="claude-direct",
        current_model_ref="claude-4.6-sonnet",
        current_input_price=3.0,
        current_output_price=15.0,
        current_endpoint_url="https://api.anthropic.com/v1",
        current_adapter_profile="byte_messages",
    )
    assert result.status == "arbitraged"
    assert result.selected_alias == "claude-vertex"
    assert result.savings_pct > 0.3
