from __future__ import annotations

import sys
import types
from typing import Any

from byte_api import byte_tokenizer as bt


# ---------------------------------------------------------------------------
# Helpers: reset module-level tiktoken state + install a fake tiktoken module.
# ---------------------------------------------------------------------------
def _reset_tiktoken_state() -> None:
    bt._TIKTOKEN_ENCODERS.clear()
    bt._TIKTOKEN_IMPORT_FAILED = False


class _FakeEncoder:
    """Encoder whose token count is one token per whitespace-split word."""

    def encode(self, text: str) -> list[int]:
        return [0] * len(text.split())


class _RaisingEncoder:
    def encode(self, text: str) -> list[int]:
        raise RuntimeError("encode failed")


def _install_fake_tiktoken(
    *, encoder: Any, model_raises: bool = False
) -> types.ModuleType:
    module = types.ModuleType("tiktoken")

    def encoding_for_model(model_ref: str) -> Any:
        if model_raises:
            raise KeyError(model_ref)
        return encoder

    def get_encoding(name: str) -> Any:
        return encoder

    module.encoding_for_model = encoding_for_model  # type: ignore[attr-defined]
    module.get_encoding = get_encoding  # type: ignore[attr-defined]
    sys.modules["tiktoken"] = module
    return module


# ---------------------------------------------------------------------------
# _approx_tokens
# ---------------------------------------------------------------------------
def test_approx_tokens_floor_is_one() -> None:
    assert bt._approx_tokens("") == 1
    assert bt._approx_tokens("a") == 1


def test_approx_tokens_scales() -> None:
    assert bt._approx_tokens("12345678") == 2  # (8 + 3)//4 == 2


# ---------------------------------------------------------------------------
# _message_text
# ---------------------------------------------------------------------------
def test_message_text_string_content() -> None:
    assert bt._message_text({"content": "hello"}) == "hello"


def test_message_text_list_content_joins_text_fields() -> None:
    msg = {
        "content": [
            {"text": "first"},
            {"input_text": "second"},
            {"other": "ignored"},  # no text/input_text -> contributes ""
            "not-a-dict",  # skipped (not a dict)
            {"text": 123},  # non-str text -> contributes ""
        ]
    }
    # {"other": ...} appends "" (no usable text); {"text": 123} is non-str so
    # it is NOT appended; the non-dict element is skipped. parts == [first, second, ""].
    assert bt._message_text(msg) == "first\nsecond\n"


def test_message_text_none_content() -> None:
    assert bt._message_text({"content": None}) == ""
    assert bt._message_text({}) == ""


def test_message_text_other_type_stringified() -> None:
    assert bt._message_text({"content": 42}) == "42"


# ---------------------------------------------------------------------------
# _flat_text
# ---------------------------------------------------------------------------
def test_flat_text_combines_role_and_text() -> None:
    out = bt._flat_text([{"role": "user", "content": "hi"}, {"content": "no role"}])
    assert out == "user\nhi\n\n\nno role"


# ---------------------------------------------------------------------------
# count_tokens â€” heuristic fallback (no openai-family signal)
# ---------------------------------------------------------------------------
def test_count_tokens_heuristic_for_claude() -> None:
    _reset_tiktoken_state()
    messages = [{"role": "user", "content": "hello there"}]
    expected = bt._approx_tokens(bt._flat_text(messages))
    assert bt.count_tokens(messages, model_ref="claude-3-5-sonnet") == expected


def test_count_tokens_import_failed_falls_back() -> None:
    # Force the ImportError path regardless of whether tiktoken is installed: a None
    # entry in sys.modules makes `import tiktoken` raise ImportError, which sets the
    # failure flag and makes count_tokens use the heuristic even for a gpt model.
    _reset_tiktoken_state()
    had = "tiktoken" in sys.modules
    saved = sys.modules.get("tiktoken")
    sys.modules["tiktoken"] = None
    try:
        messages = [{"role": "user", "content": "count me"}]
        result = bt.count_tokens(messages, model_ref="gpt-4")
        assert result == bt._approx_tokens(bt._flat_text(messages))
        assert bt._TIKTOKEN_IMPORT_FAILED is True
    finally:
        if had:
            sys.modules["tiktoken"] = saved
        else:
            sys.modules.pop("tiktoken", None)
        _reset_tiktoken_state()


def test_tiktoken_for_returns_cached_encoder() -> None:
    # Second lookup for the same model returns the cached encoder (early return),
    # covered deterministically so the result does not depend on whether the real
    # tiktoken is installed in the environment.
    _reset_tiktoken_state()
    had = "tiktoken" in sys.modules
    saved = sys.modules.get("tiktoken")
    _install_fake_tiktoken(encoder=_FakeEncoder())
    try:
        first = bt._tiktoken_for("gpt-4")
        second = bt._tiktoken_for("gpt-4")
        assert first is second
        assert bt._TIKTOKEN_ENCODERS["gpt-4"] is first
    finally:
        if had:
            sys.modules["tiktoken"] = saved
        else:
            sys.modules.pop("tiktoken", None)
        _reset_tiktoken_state()


def test_tiktoken_for_short_circuits_after_import_failed() -> None:
    # When a prior import already failed, the flag short-circuits to None without
    # retrying the import (covers the early-return guard).
    _reset_tiktoken_state()
    bt._TIKTOKEN_IMPORT_FAILED = True
    try:
        assert bt._tiktoken_for("gpt-4") is None
    finally:
        _reset_tiktoken_state()


# ---------------------------------------------------------------------------
# count_tokens â€” tiktoken success path (fake module installed)
# ---------------------------------------------------------------------------
def test_count_tokens_with_fake_tiktoken_gpt() -> None:
    _reset_tiktoken_state()
    _install_fake_tiktoken(encoder=_FakeEncoder())
    try:
        messages = [
            {"role": "user", "content": "two words"},
            {"role": "assistant", "content": "one"},
        ]
        # 4 overhead per msg (8) + encoded(2 + 1) + 2 priming == 13.
        assert bt.count_tokens(messages, model_ref="gpt-4o") == 13
    finally:
        sys.modules.pop("tiktoken", None)
        _reset_tiktoken_state()


def test_count_tokens_adapter_profile_triggers_tiktoken() -> None:
    _reset_tiktoken_state()
    _install_fake_tiktoken(encoder=_FakeEncoder())
    try:
        messages = [{"role": "user", "content": "alpha beta gamma"}]
        # 4 + 3 + 2 == 9
        assert bt.count_tokens(messages, adapter_profile="byte_compatible") == 9
        assert bt.count_tokens(messages, adapter_profile="byte_reasoning") == 9
    finally:
        sys.modules.pop("tiktoken", None)
        _reset_tiktoken_state()


def test_count_tokens_o_series_prefix_triggers_tiktoken() -> None:
    _reset_tiktoken_state()
    _install_fake_tiktoken(encoder=_FakeEncoder())
    try:
        messages = [{"role": "user", "content": "x y"}]
        assert bt.count_tokens(messages, model_ref="o3-mini") == 4 + 2 + 2
    finally:
        sys.modules.pop("tiktoken", None)
        _reset_tiktoken_state()


def test_count_tokens_encoder_cached_is_reused() -> None:
    _reset_tiktoken_state()
    enc = _FakeEncoder()
    bt._TIKTOKEN_ENCODERS["gpt-4"] = enc  # pre-seed cache; import must not be touched.
    sys.modules.pop("tiktoken", None)
    try:
        messages = [{"role": "user", "content": "a b c"}]
        # Uses cached encoder even though tiktoken is absent.
        assert bt.count_tokens(messages, model_ref="gpt-4") == 4 + 3 + 2
    finally:
        _reset_tiktoken_state()


def test_count_tokens_encoding_for_model_falls_back_to_cl100k() -> None:
    _reset_tiktoken_state()
    _install_fake_tiktoken(encoder=_FakeEncoder(), model_raises=True)
    try:
        messages = [{"role": "user", "content": "one two"}]
        # encoding_for_model raises -> get_encoding("cl100k_base") used.
        assert bt.count_tokens(messages, model_ref="gpt-unknown-model") == 4 + 2 + 2
    finally:
        sys.modules.pop("tiktoken", None)
        _reset_tiktoken_state()


def test_count_tokens_encoding_download_failure_uses_local_estimate() -> None:
    _reset_tiktoken_state()
    module = _install_fake_tiktoken(encoder=_FakeEncoder(), model_raises=True)

    def unavailable_encoding(name: str) -> Any:
        raise OSError(name)

    module.get_encoding = unavailable_encoding  # type: ignore[attr-defined]
    try:
        messages = [{"role": "user", "content": "offline compatible model"}]
        assert bt.count_tokens(messages, model_ref="private-model", adapter_profile="byte_compatible") == bt._approx_tokens(
            bt._flat_text(messages)
        )
        assert bt._TIKTOKEN_IMPORT_FAILED is True
    finally:
        sys.modules.pop("tiktoken", None)
        _reset_tiktoken_state()


def test_count_tokens_encode_exception_falls_back_to_heuristic() -> None:
    _reset_tiktoken_state()
    _install_fake_tiktoken(encoder=_RaisingEncoder())
    try:
        messages = [{"role": "user", "content": "boom text"}]
        # encode() raises mid-loop -> outer except -> heuristic.
        assert bt.count_tokens(messages, model_ref="gpt-4") == bt._approx_tokens(bt._flat_text(messages))
    finally:
        sys.modules.pop("tiktoken", None)
        _reset_tiktoken_state()


def test_count_tokens_default_model_ref_for_empty_gpt_signal() -> None:
    # profile signal with empty model_ref -> encoder fetched for "gpt-4".
    _reset_tiktoken_state()
    _install_fake_tiktoken(encoder=_FakeEncoder())
    try:
        bt.count_tokens([{"role": "user", "content": "hi"}], adapter_profile="byte_compatible")
        assert "gpt-4" in bt._TIKTOKEN_ENCODERS
    finally:
        sys.modules.pop("tiktoken", None)
        _reset_tiktoken_state()


# ---------------------------------------------------------------------------
# model_window
# ---------------------------------------------------------------------------
def test_model_window_known_prefixes() -> None:
    # Longest matching fragment wins, so specific variants beat their family prefix.
    assert bt.model_window("gpt-3.5-turbo-16k") == 16_385
    assert bt.model_window("claude-3-5-sonnet-latest") == 200_000
    assert bt.model_window("gemini-1.5-pro-002") == 2_000_000
    assert bt.model_window("deepseek-chat") == 131_072
    assert bt.model_window("GPT-4") == 8_192  # case-insensitive exact


def test_model_window_longest_fragment_beats_family_prefix() -> None:
    # Regression: insertion-order matching let the bare "gpt-4" entry shadow its
    # longer variants down to 8,192 tokens.
    assert bt.model_window("gpt-4o") == 128_000
    assert bt.model_window("gpt-4o-mini-2024") == 128_000
    assert bt.model_window("gpt-4-turbo-preview") == 128_000
    assert bt.model_window("gpt-4.1-mini") == 1_000_000
    assert bt.model_window("o1-mini") == 128_000  # beats the bare "o1" 200k entry
    assert bt.model_window("gemini-1.5-flash-8b") == 1_000_000
    assert bt.model_window("gemini-1.5") == 1_000_000  # generic family entry


def test_known_model_window_none_for_unknown() -> None:
    assert bt.known_model_window("totally-unknown-model") is None
    assert bt.known_model_window("") is None
    assert bt.known_model_window("moonshot-v1-auto") == 200_000


def test_model_window_unknown_default() -> None:
    assert bt.model_window("some-random-model") == 8_192
    assert bt.model_window("") == 8_192
    assert bt.model_window(None) == 8_192  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# effective_window
# ---------------------------------------------------------------------------
def test_effective_window_subtracts_reservation() -> None:
    assert bt.effective_window("gpt-4") == 8_192 - 1024
    assert bt.effective_window("gpt-4", max_tokens_reserved=192) == 8_192 - 192


def test_effective_window_never_below_one() -> None:
    assert bt.effective_window("gpt-4", max_tokens_reserved=999_999) == 1


def test_public_api_exports() -> None:
    assert set(bt.__all__) == {"count_tokens", "effective_window", "known_model_window", "model_output_cap", "model_window"}
