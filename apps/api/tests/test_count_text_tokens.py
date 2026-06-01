from __future__ import annotations

from byte_api.byte_tokenizer import count_text_tokens


def test_empty_is_zero() -> None:
    assert count_text_tokens("") == 0


def test_plain_text_uses_approx_path() -> None:
    # Non-OpenAI model_ref -> approx heuristic branch; positive and roughly length/4.
    n = count_text_tokens("hello world this is a token count test", model_ref="byte-private")
    assert n > 0


def test_openai_family_branch_is_exercised() -> None:
    # gpt-* selects the tiktoken branch; when tiktoken is unavailable (local) it degrades to the
    # approx count, when available (CI) it uses the encoder. Either way it returns a positive int.
    n = count_text_tokens("count these tokens please for the gpt family path", model_ref="gpt-4")
    assert isinstance(n, int) and n > 0


def test_adapter_profile_selects_tokenizer_branch() -> None:
    n = count_text_tokens("byte compatible profile token counting path", adapter_profile="byte_compatible")
    assert isinstance(n, int) and n > 0
