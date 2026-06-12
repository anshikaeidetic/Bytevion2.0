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


def test_compressor_never_prunes_inside_attached_file_block() -> None:
    """A7: the gateway-injected document text in a user message is re-emitted
    byte-for-byte under even the most aggressive target rate. The old engine
    treated it as ordinary prose and pruned answer-bearing sentences."""
    section = "The notice period for departures is 1.5 weeks and severance follows local policy. "
    block = (
        "[Attached file: resume.pdf (document) - 2 of 6 sections shown, selected for this question]\n"
        "\n### Notice\n" + section * 12 +
        "\n### Compensation\nBase compensation is reviewed annually with the board cycle.\n"
        "[Other sections in resume.pdf not shown: Education, References (+2 more)]"
    )
    filler = "honestly basically just please kindly note that we would like a quick informal summary now. " * 12
    message = f"{block}\n\n{filler}Tell me about this in pointers."
    result = compress_text(message, ByteCompressionConfig(target_rate=0.35, backend_mode="byte_fallback"))
    assert block in result.compressed_text  # the injected document survives verbatim
    assert "Tell me about this in pointers." in result.compressed_text


def test_compress_message_list_protects_attachment_in_user_turn() -> None:
    block = (
        "[Attached file: brief.md (markdown) - 1 of 3 sections shown, selected for this question]\n"
        "\n### Launch\nThe launch date is 2026-09-01 and the budget is fixed for the quarter.\n"
        "[Other sections in brief.md not shown: Risks, Owners]"
    )
    messages = [{"role": "user", "content": f"{block}\n\nSummarize the launch plan."}]
    compressed, metrics = compress_message_list(messages, ByteCompressionConfig(target_rate=0.35, backend_mode="byte_fallback"))
    assert block in compressed[0]["content"]
    assert metrics["original_tokens"] >= metrics["compressed_tokens"]
