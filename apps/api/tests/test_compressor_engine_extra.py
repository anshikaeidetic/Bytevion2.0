from __future__ import annotations

from byte_compressor import ByteCompressionConfig, compress_message_list, compress_text


def test_disabled_config_passes_through() -> None:
    text = "Some prompt that would otherwise be compressed by the engine."
    result = compress_text(text, ByteCompressionConfig(enabled=False))
    assert result.status == "disabled"
    assert result.compressed_text == text


def test_multi_sentence_prose_is_compressed() -> None:
    # Six redundant prose sentences, no critical entities -> the scorer drops the low-value ones
    # and the guard holds, so we get a real byte_fallback reduction.
    text = (
        "The system processes incoming requests and returns responses to clients. "
        "Honestly it is a fairly standard sort of arrangement when you think about it. "
        "Requests arrive over the network and are placed onto an internal queue. "
        "Anyway that is more or less the general gist of the whole thing really. "
        "Workers pull requests from the queue and process them one at a time. "
        "It all works out reasonably well in the end most of the time you know."
    )
    result = compress_text(text, ByteCompressionConfig(target_rate=0.5))
    assert result.status == "byte_fallback"
    assert result.compressed_tokens < result.original_tokens


def test_fenced_code_block_survives_compression() -> None:
    text = (
        "Please review this snippet and tell me whether it is correct or not at all. "
        "Here is the function in question for your careful consideration below now:\n"
        "```python\ndef add(a, b):\n    return a + b\n```\n"
        "Let me know if anything looks off or could be improved in any way please."
    )
    result = compress_text(text, ByteCompressionConfig(target_rate=0.5))
    # The code block must be preserved byte-for-byte regardless of prose compression.
    assert "def add(a, b):" in result.compressed_text
    assert "return a + b" in result.compressed_text
    assert "```python" in result.compressed_text


def test_guard_preserves_entity_under_aggressive_target() -> None:
    # A number sits in an otherwise low-value sentence; even at an aggressive target the guard
    # (via back-off or revert) must never let the answer-bearing entity disappear.
    text = (
        "We chatted about a few odds and ends over coffee this particular morning. "
        "The maximum allowed payload is 4096 bytes per request. "
        "Then we wandered off onto some other unrelated tangents for a little while. "
        "And eventually the conversation drifted to the weekend plans ahead of us."
    )
    result = compress_text(text, ByteCompressionConfig(target_rate=0.35))
    assert "4096" in result.compressed_text


def test_message_list_compresses_user_keeps_system() -> None:
    messages = [
        {"role": "system", "content": "You are Byte. Follow the policy exactly."},
        {"role": "user", "content": (
            "Could you summarize the report for me when you get a chance sometime today. "
            "It is honestly not particularly urgent or anything like that at all really. "
            "The report covers the quarterly revenue and the headcount changes this period. "
            "Whenever you find a spare moment would be perfectly fine by me thanks a lot."
        )},
    ]
    compressed, metrics = compress_message_list(messages, ByteCompressionConfig(target_rate=0.5))
    assert compressed[0]["content"] == "You are Byte. Follow the policy exactly."
    assert metrics["compressed_tokens"] <= metrics["original_tokens"]
    assert metrics["status"] in {"byte_fallback", "passthrough"}
