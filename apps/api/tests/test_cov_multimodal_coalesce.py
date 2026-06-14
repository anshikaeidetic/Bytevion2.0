from __future__ import annotations

import byte_multimodal_coalesce.engine as engine
from byte_multimodal_coalesce.engine import (
    AttachmentBundleKey,
    attachment_bundle_key,
    should_coalesce_attachments,
)


def test_bundle_key_to_string() -> None:
    key = AttachmentBundleKey(
        org_id=7,
        session_id="sess",
        bundle_digest="dig",
        alias_name="alias",
        surface="chat",
    )
    assert key.to_string() == "7|sess|dig|alias|chat"


def test_attachment_ids_from_string_list() -> None:
    ids = engine._attachment_ids({"attachment_ids": ["b", "a", "a"]})
    # sorted + de-duplicated
    assert ids == ["a", "b"]


def test_attachment_ids_from_dict_id_field() -> None:
    ids = engine._attachment_ids({"byte_attachment_bundle": [{"id": "x1"}, {"id": "x2"}]})
    assert ids == ["x1", "x2"]


def test_attachment_ids_dict_fallback_attachment_id_then_digest() -> None:
    md = {
        "attachment_ids": [
            {"attachment_id": "via-attachment-id"},
            {"digest": "via-digest"},
        ]
    }
    ids = engine._attachment_ids(md)
    assert ids == ["via-attachment-id", "via-digest"]


def test_attachment_ids_dict_missing_all_keys_skipped() -> None:
    # dict with no id/attachment_id/digest -> val is None -> skipped.
    ids = engine._attachment_ids({"attachment_ids": [{"unrelated": "y"}]})
    assert ids == []


def test_attachment_ids_non_str_non_dict_items_skipped() -> None:
    # ints/None are neither dict nor str -> skipped.
    ids = engine._attachment_ids({"attachment_ids": [123, None, "keep"]})
    assert ids == ["keep"]


def test_attachment_ids_empty_string_value_skipped() -> None:
    # falsy string id is skipped by `if val`.
    ids = engine._attachment_ids({"attachment_ids": ["", "real"]})
    assert ids == ["real"]


def test_attachment_ids_non_list_value_ignored() -> None:
    # value not a list -> the key is ignored entirely.
    ids = engine._attachment_ids({"attachment_ids": "not-a-list"})
    assert ids == []


def test_attachment_ids_merges_all_three_field_names() -> None:
    md = {
        "byte_attachment_bundle": ["a"],
        "attachment_ids": ["b"],
        "byte_vision_images": [{"id": "c"}],
    }
    ids = engine._attachment_ids(md)
    assert ids == ["a", "b", "c"]


def test_attachment_ids_coerces_non_string_id_to_str() -> None:
    ids = engine._attachment_ids({"attachment_ids": [{"id": 42}]})
    assert ids == ["42"]


def test_bundle_key_none_when_no_attachments() -> None:
    assert attachment_bundle_key(org_id=1, metadata={}, alias_name="a", surface="s") is None


def test_bundle_key_none_when_metadata_is_none() -> None:
    assert attachment_bundle_key(org_id=1, metadata=None, alias_name="a", surface="s") is None


def test_bundle_key_none_without_session() -> None:
    md = {"attachment_ids": ["a", "b"]}
    assert attachment_bundle_key(org_id=1, metadata=md, alias_name="a", surface="s") is None


def test_bundle_key_success_with_session() -> None:
    md = {"attachment_ids": ["a", "b"], "session_id": "s1", "query": "what is this"}
    key = attachment_bundle_key(org_id=5, metadata=md, alias_name="alias", surface="chat")
    assert key is not None
    assert isinstance(key, AttachmentBundleKey)
    assert key.org_id == 5
    assert key.session_id == "s1"
    assert key.alias_name == "alias"
    assert key.surface == "chat"
    # 24-char truncated sha1 digest.
    assert len(key.bundle_digest) == 24


def test_bundle_key_accepts_legacy_session_field() -> None:
    md = {"attachment_ids": ["a"], "byte_session_id": "legacy-sess"}
    key = attachment_bundle_key(org_id=1, metadata=md, alias_name="a", surface="s")
    assert key is not None
    assert key.session_id == "legacy-sess"


def test_bundle_key_deterministic_for_same_inputs() -> None:
    md = {"attachment_ids": ["a", "b"], "session_id": "s1", "query": "q"}
    k1 = attachment_bundle_key(org_id=1, metadata=dict(md), alias_name="a", surface="s")
    k2 = attachment_bundle_key(org_id=1, metadata=dict(md), alias_name="a", surface="s")
    assert k1 == k2


def test_bundle_key_digest_invariant_to_query() -> None:
    # The bundle key is on the attachment SET only, not the question: different
    # questions about the same docs must share one prefill (the downstream
    # coalescer fans the distinct completions out).
    base = {"attachment_ids": ["a", "b"], "session_id": "s1"}
    k1 = attachment_bundle_key(org_id=1, metadata={**base, "query": "one"}, alias_name="a", surface="s")
    k2 = attachment_bundle_key(org_id=1, metadata={**base, "query": "two"}, alias_name="a", surface="s")
    assert k1 is not None and k2 is not None
    assert k1.bundle_digest == k2.bundle_digest


def test_bundle_key_builds_without_query() -> None:
    md = {"attachment_ids": ["a"], "session_id": "s1", "question": "fallback?"}
    key = attachment_bundle_key(org_id=1, metadata=md, alias_name="a", surface="s")
    assert key is not None


def test_bundle_key_coerces_org_id_to_int() -> None:
    md = {"attachment_ids": ["a"], "session_id": "s1"}
    key = attachment_bundle_key(org_id="9", metadata=md, alias_name="a", surface="s")
    assert key is not None
    assert key.org_id == 9


def test_should_coalesce_false_for_sensitive_intents() -> None:
    md = {"attachment_ids": ["a", "b"], "session_id": "s1"}
    for intent in ("creative", "brainstorm", "code_edit"):
        assert should_coalesce_attachments(intent_class=intent, metadata=md) is False


def test_should_coalesce_false_without_metadata() -> None:
    assert should_coalesce_attachments(intent_class="qa", metadata={}) is False
    assert should_coalesce_attachments(intent_class="qa", metadata=None) is False


def test_should_coalesce_false_without_session() -> None:
    md = {"attachment_ids": ["a", "b"]}
    assert should_coalesce_attachments(intent_class="qa", metadata=md) is False


def test_should_coalesce_false_with_single_attachment() -> None:
    md = {"attachment_ids": ["only"], "session_id": "s1"}
    assert should_coalesce_attachments(intent_class="qa", metadata=md) is False


def test_should_coalesce_true_with_two_attachments() -> None:
    md = {"attachment_ids": ["a", "b"], "session_id": "s1"}
    assert should_coalesce_attachments(intent_class="qa", metadata=md) is True
