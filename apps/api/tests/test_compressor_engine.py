from __future__ import annotations

import json

from byte_compressor import ByteCompressionConfig, compress_message_list, compress_text


class FakeAdapter:
    def compress(self, text: str, config: ByteCompressionConfig) -> str:
        return "Byte compressed payload."


def test_fallback_compression_reduces_long_prompt() -> None:
    prompt = " ".join(
        [
            "Byte runtime compression should preserve architecture latency reliability governance telemetry calibration evaluation workflow evidence"
            for _ in range(8)
        ]
    )
    result = compress_text(prompt, ByteCompressionConfig(target_rate=0.3, backend_mode="byte_fallback"))
    assert result.status == "byte_fallback"
    assert result.compressed_tokens < result.original_tokens
    assert result.compression_ratio > 1


def test_model_adapter_path_can_be_mocked() -> None:
    result = compress_text(
        "Byte " * 80,
        ByteCompressionConfig(target_rate=0.4, backend_mode="byte_model", model_ref="byte-private-asset"),
        FakeAdapter(),
    )
    assert result.status == "byte_model"
    assert result.compressed_text == "Byte compressed payload."


def test_message_metrics_do_not_store_raw_prompt() -> None:
    secret_prompt = "byte-private-request-" + "x" * 160
    messages = [
        {"role": "system", "content": "Preserve Byte policy."},
        {"role": "user", "content": secret_prompt},
    ]
    compressed, metrics = compress_message_list(messages, ByteCompressionConfig(target_rate=0.2, backend_mode="byte_fallback"))
    assert compressed[0]["content"] == "Preserve Byte policy."
    assert metrics["compressed_tokens"] <= metrics["original_tokens"]
    assert secret_prompt not in json.dumps(metrics)
    assert metrics["prompt_hash"]
