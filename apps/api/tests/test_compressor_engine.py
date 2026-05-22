from __future__ import annotations

import json

from byte_compressor import ByteCompressionConfig, compress_message_list, compress_text


class FakeAdapter:
    def compress(self, text: str, config: ByteCompressionConfig) -> str:
        # A faithful trim -- keeps every word, drops only redundant whitespace.
        return " ".join(text.split())


def test_fallback_compression_preserves_every_word() -> None:
    prompt = (
        "Write a function that takes a list of numbers and returns the second "
        "largest unique number. If it does not exist, return None."
    )
    result = compress_text(prompt, ByteCompressionConfig(backend_mode="byte_fallback"))
    # Compression must never change the ask -- every meaningful word survives.
    for word in ("function", "list", "numbers", "second", "largest", "unique", "None"):
        assert word in result.compressed_text


def test_fallback_compression_trims_redundant_whitespace() -> None:
    prompt = "Translate this carefully:\n\n\n\nkeep every single word of the message intact."
    result = compress_text(prompt, ByteCompressionConfig(backend_mode="byte_fallback"))
    assert "\n\n\n" not in result.compressed_text
    for word in ("Translate", "carefully", "keep", "every", "single", "word", "intact"):
        assert word in result.compressed_text


def test_model_adapter_path_keeps_a_faithful_result() -> None:
    prompt = "Byte preserves the meaning of every prompt while it compresses safely."
    result = compress_text(
        prompt,
        ByteCompressionConfig(target_rate=0.4, backend_mode="byte_model", model_ref="byte-private-asset"),
        FakeAdapter(),
    )
    assert result.status == "byte_model"
    assert result.compressed_text == prompt


def test_over_aggressive_compression_is_rejected() -> None:
    class DroppingAdapter:
        def compress(self, text: str, config: ByteCompressionConfig) -> str:
            return text.split()[0]

    prompt = "Byte must keep the full meaning of a user prompt and never silently drop it."
    result = compress_text(
        prompt,
        ByteCompressionConfig(backend_mode="byte_model", model_ref="byte-private-asset"),
        DroppingAdapter(),
    )
    # The backend dropped almost everything -- it must not be trusted.
    assert result.status != "byte_model"
    for word in ("meaning", "prompt", "never", "drop"):
        assert word in result.compressed_text


def test_message_metrics_do_not_store_raw_prompt() -> None:
    secret_prompt = "byte-private-request-" + "x" * 160
    messages = [
        {"role": "system", "content": "Preserve Byte policy."},
        {"role": "user", "content": secret_prompt},
    ]
    compressed, metrics = compress_message_list(messages, ByteCompressionConfig(backend_mode="byte_fallback"))
    assert compressed[0]["content"] == "Preserve Byte policy."
    assert metrics["compressed_tokens"] <= metrics["original_tokens"]
    assert secret_prompt not in json.dumps(metrics)
    assert metrics["prompt_hash"]
