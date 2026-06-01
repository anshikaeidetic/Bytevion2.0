from __future__ import annotations

from byte_compressor.segmenter import compressible_text, recompose, segment

_SAMPLES = [
    "Just a single plain sentence with no structure at all.",
    "First paragraph of prose.\n\nSecond paragraph of prose here.",
    "Here is code:\n```python\ndef f(x):\n    return x + 1\n```\nAnd prose after it.",
    "Use the helper `do_thing()` and see https://example.com/docs for details.",
    'Config:\n{\n  "a": 1,\n  "b": [2, 3]\n}\nThat is the config above.',
    "| col1 | col2 |\n| --- | --- |\n| a | b |\n\nThe table lists pairs.",
    "",
    "Mixed: prose line.\n    indented_code_line = True\nmore prose.",
]


def test_partition_is_exact_for_all_samples() -> None:
    # The defining invariant: segmentation never loses or reorders a character.
    for text in _SAMPLES:
        assert "".join(span.text for span in segment(text)) == text


def test_fenced_code_is_protected_and_verbatim() -> None:
    text = "explain this\n```js\nconst a = 1;\n```\ndone"
    spans = segment(text)
    code = [s for s in spans if s.kind == "code"]
    assert len(code) == 1
    assert code[0].protected is True
    assert "const a = 1;" in code[0].text


def test_inline_code_and_url_protected() -> None:
    text = "call `run()` then open https://byte.dev/x now"
    kinds = {s.kind for s in segment(text) if s.protected}
    assert "code" in kinds  # inline `run()`
    assert "url" in kinds


def test_json_block_is_structured_protected() -> None:
    text = '{\n  "k": "v",\n  "n": 2\n}'
    spans = segment(text)
    assert all(s.protected for s in spans)
    assert any(s.kind == "structured" for s in spans)


def test_recompose_compresses_prose_only_and_preserves_structure() -> None:
    text = "drop these filler words please\n```py\nKEEP=1\n```\nmore filler prose words here"
    # A destructive compressor (uppercase) applied only to prose; code must be untouched.
    out = recompose(segment(text), lambda s: s.upper())
    assert "KEEP=1" in out and "```py" in out      # code block byte-for-byte
    assert "DROP THESE FILLER WORDS PLEASE" in out  # prose transformed
    assert "more filler".upper() in out


def test_compressible_text_excludes_protected() -> None:
    text = "prose one\n```\ncode\n```\nprose two"
    comp = compressible_text(segment(text))
    assert "code" not in comp
    assert "prose one" in comp and "prose two" in comp


def test_pure_prose_is_single_compressible_span() -> None:
    spans = segment("one sentence. two sentence. three sentence.")
    assert len(spans) == 1
    assert spans[0].kind == "nl" and not spans[0].protected
