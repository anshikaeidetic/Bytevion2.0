from __future__ import annotations

from byte_api.byte_wordpiece import WordPiece, from_model_path, load_vocab

_VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "the", "cat", "sat", "run", "##ning", "token", "##izer", ".", "cafe"]


def _wp() -> WordPiece:
    return WordPiece({t: i for i, t in enumerate(_VOCAB)})


def test_special_token_ids_resolved_from_vocab() -> None:
    wp = _wp()
    assert (wp.pad_id, wp.unk_id, wp.cls_id, wp.sep_id) == (0, 1, 2, 3)


def test_lowercase_and_punctuation_split() -> None:
    assert _wp().encode("The cat sat.") == [4, 5, 6, 11]  # the / cat / sat / .


def test_wordpiece_continuation() -> None:
    assert _wp().encode("running") == [7, 8]    # run / ##ning
    assert _wp().encode("tokenizer") == [9, 10]  # token / ##izer


def test_unknown_word_maps_to_unk() -> None:
    assert _wp().encode("zzz") == [1]


def test_encode_words_groups_subwords_per_word() -> None:
    assert _wp().encode_words(["running", "zzz"]) == [[7, 8], [1]]


def test_accents_stripped_and_lowercased() -> None:
    assert _wp().encode("Café") == [12]  # 'café' -> 'cafe'


def test_load_vocab_and_per_model_from_model_path(tmp_path) -> None:
    vocab_file = tmp_path / "m.int8.vocab.txt"
    vocab_file.write_text("\n".join(_VOCAB), encoding="utf-8")
    vocab = load_vocab(vocab_file)
    assert vocab is not None and vocab["cat"] == 5 and len(vocab) == len(_VOCAB)

    model = tmp_path / "m.int8.onnx"
    model.write_bytes(b"\x00")
    wp = from_model_path(str(model))  # finds m.int8.vocab.txt next to the model
    assert wp is not None and wp.encode("cat") == [5]

    assert from_model_path(str(tmp_path / "absent.int8.onnx")) is None  # no vocab -> None
    assert from_model_path("") is None


def test_shared_vocab_txt_is_accepted(tmp_path) -> None:
    (tmp_path / "vocab.txt").write_text("\n".join(_VOCAB), encoding="utf-8")
    model = tmp_path / "x.int8.onnx"
    model.write_bytes(b"\x00")
    assert from_model_path(str(model)) is not None  # falls back to shared vocab.txt


def test_load_vocab_missing_file_returns_none(tmp_path) -> None:
    assert load_vocab(tmp_path / "nope.txt") is None
