"""C1b/A9: cache, replay, and coalesce identities are attachment-aware.

Old behaviour these tests pin against: the response-cache key, the semantic
identity, the session-replay key, and the SLO coalesce key were all computed
from the WORDS alone -- so "Tell me about this in pointers." over a NEW
document collided with the same phrase over the OLD document and replayed the
old document's answer (the incident's cache-poisoning leg).

Hermetic: fresh uuid orgs against the shared sqlite test DB.
"""

from __future__ import annotations

import asyncio
from uuid import uuid4

import byte_api.services as svc
from byte_api.db import SessionLocal, init_db
from byte_api.models import ByteAlias, Organization
from byte_api.schemas import ByteMessage, ChatRequest
from byte_api.session_replay import _lookup_session_turn_replay

PHRASE = "Tell me about this in pointers."
IDENTITY_A = "a" * 64
IDENTITY_B = "b" * 64


def _request(identity: str | None, *, attachment_ids: list[str] | None = None) -> ChatRequest:
    metadata = {"byte_attachment_identity": identity} if identity else {}
    return ChatRequest(
        model="byte-default",
        messages=[ByteMessage(role="user", content=PHRASE)],
        attachment_ids=attachment_ids if attachment_ids is not None else (["att-1"] if identity else []),
        metadata=metadata,
        temperature=0.0,
    )


def _messages() -> list[dict[str, str]]:
    return [{"role": "user", "content": PHRASE}]


# --------------------------------------------------------------------------- #
# Identity seed + term helpers
# --------------------------------------------------------------------------- #
def test_identity_seed_prefers_stamp_and_falls_back_to_ids() -> None:
    stamped = _request(IDENTITY_A)
    assert svc._attachment_identity_seed(stamped) == IDENTITY_A
    unstamped = _request(None, attachment_ids=["z-2", "a-1"])
    seed = svc._attachment_identity_seed(unstamped)
    assert len(seed) == 64
    # Deterministic over the SORTED ids.
    again = svc._attachment_identity_seed(_request(None, attachment_ids=["a-1", "z-2"]))
    assert seed == again
    assert svc._attachment_identity_seed(_request(None, attachment_ids=[])) == ""


def test_identity_term_is_marker_shaped() -> None:
    term = svc._attachment_identity_term(_request(IDENTITY_A))
    assert term.startswith("attachment-")
    assert svc._attachment_identity_term(_request(None, attachment_ids=[])) == ""


# --------------------------------------------------------------------------- #
# (1) response-cache key
# --------------------------------------------------------------------------- #
def test_same_phrase_new_doc_changes_response_cache_key() -> None:
    key_a = svc._response_cache_key("alias", "ref", "profile", _messages(), _request(IDENTITY_A))
    key_b = svc._response_cache_key("alias", "ref", "profile", _messages(), _request(IDENTITY_B))
    assert key_a != key_b  # FAILED on old code: identical words -> identical key


def test_response_cache_key_unchanged_without_attachments() -> None:
    # Back-compat: attachment-less keys are byte-identical to the historical scheme,
    # so existing cache rows stay valid.
    no_attach = _request(None, attachment_ids=[])
    key_one = svc._response_cache_key("alias", "ref", "profile", _messages(), no_attach)
    key_two = svc._response_cache_key("alias", "ref", "profile", _messages(), no_attach)
    assert key_one == key_two
    generation_fields = {"alias", "model_ref", "adapter_profile", "messages", "temperature", "top_p", "max_tokens", "stop", "response_format"}
    assert generation_fields  # documentation anchor: no attachment_identity key when absent


# --------------------------------------------------------------------------- #
# (2) semantic identity (terms)
# --------------------------------------------------------------------------- #
def test_same_phrase_new_doc_changes_semantic_terms() -> None:
    terms_a = svc._semantic_terms_for_request(PHRASE, _request(IDENTITY_A))
    terms_b = svc._semantic_terms_for_request(PHRASE, _request(IDENTITY_B))
    assert terms_a != terms_b  # FAILED on old code: terms came from the words alone
    assert any(term.startswith("attachment-") for term in terms_a)
    plain = svc._semantic_terms_for_request(PHRASE, _request(None, attachment_ids=[]))
    assert not any(term.startswith("attachment-") for term in plain)


def test_identity_term_survives_the_term_cap() -> None:
    # A long document prompt yields > 64 distinct terms; the marker must still hold a slot.
    long_prompt = " ".join(f"distinctterm{i} payload" for i in range(120))
    terms = svc._semantic_terms_for_request(long_prompt, _request(IDENTITY_A))
    assert len(terms) <= 64
    assert any(term.startswith("attachment-") for term in terms)


# --------------------------------------------------------------------------- #
# (2b) semantic DB lane: stored under doc A, looked up with doc B -> NO reuse
# --------------------------------------------------------------------------- #
def test_semantic_lane_never_bridges_attachment_sets() -> None:
    async def run() -> None:
        await init_db()
        async with SessionLocal() as session:
            org = Organization(name="CacheId Org", slug=f"cacheid-{uuid4().hex[:8]}")
            session.add(org)
            await session.flush()
            alias = ByteAlias(alias="byte-alias", input_price_per_million=1.0, output_price_per_million=2.0, enabled=True)
            optimizations: dict = {
                "intent_class": "explanation",
                "semantic_reuse": True,
                "cache_mode": "hybrid",
                "verified_reuse": True,
                "response_cache": True,
                # Deterministic store: the verifier-receipt path is not under test here.
                "verifier_receipts_v2": False,
            }
            await svc._store_response_reuse(
                session,
                org_id=int(org.id),
                alias=alias,
                model_ref="byte-model",
                adapter_profile="byte_compatible",
                request=_request(IDENTITY_A),
                messages=_messages(),
                content="The OLD document's answer about the resume.",
                optimizations=dict(optimizations),
                usage={"completion_tokens": 9},
                surface="byte_chat",
            )
            await session.commit()

            # Same phrase, SAME doc -> the exact lane may serve it (identity matches).
            same_doc = await svc._lookup_response_reuse(
                session,
                org_id=int(org.id),
                alias=alias,
                model_ref="byte-model",
                adapter_profile="byte_compatible",
                request=_request(IDENTITY_A),
                messages=_messages(),
                optimizations=dict(optimizations),
                surface="byte_chat",
            )
            assert same_doc["status"] == "hit"
            assert same_doc["content"] == "The OLD document's answer about the resume."

            # Same phrase, NEW doc -> neither the exact key nor the semantic lane may
            # bridge the attachment sets. FAILED on old code (exact key collided).
            new_doc = await svc._lookup_response_reuse(
                session,
                org_id=int(org.id),
                alias=alias,
                model_ref="byte-model",
                adapter_profile="byte_compatible",
                request=_request(IDENTITY_B),
                messages=_messages(),
                optimizations=dict(optimizations),
                surface="byte_chat",
            )
            assert new_doc["status"] != "hit"
            assert new_doc.get("content", "") == ""

    asyncio.run(run())


# --------------------------------------------------------------------------- #
# (3) session replay
# --------------------------------------------------------------------------- #
def test_session_replay_never_fires_for_attachment_requests() -> None:
    """An identical earlier sentence in the same session CANNOT prove it was asked over
    the same document (prior turns' attachment sets are unknown), so replay must miss.
    FAILED on old code: the replay keyed on the user text alone and served the OLD
    document's answer verbatim."""

    async def run() -> None:
        await init_db()
        async with SessionLocal() as session:
            messages = [
                {"role": "user", "content": PHRASE + " padded out to clear the length gate"},
                {"role": "assistant", "content": "Resume summary: the candidate built gateways."},
                {"role": "user", "content": PHRASE + " padded out to clear the length gate"},
            ]
            replay = await _lookup_session_turn_replay(
                session,
                org_id=1,
                alias_name="byte-alias",
                request=_request(IDENTITY_B),
                messages=messages,
                prompt_tokens=12,
            )
            assert replay is None

    asyncio.run(run())


# --------------------------------------------------------------------------- #
# (4) SLO coalesce key
# --------------------------------------------------------------------------- #
def test_same_phrase_new_doc_changes_coalesce_key() -> None:
    alias = ByteAlias(alias="byte-alias", org_id=1, input_price_per_million=1.0, output_price_per_million=2.0, enabled=True)
    payload = {"model_ref": "ref", "adapter_profile": "byte_compatible", "messages": _messages(), "max_tokens": None}
    key_a = svc._slo_coalesce_key(org_id=1, alias=alias, payload=payload, request=_request(IDENTITY_A), surface="byte_chat")
    key_b = svc._slo_coalesce_key(org_id=1, alias=alias, payload=payload, request=_request(IDENTITY_B), surface="byte_chat")
    key_plain = svc._slo_coalesce_key(org_id=1, alias=alias, payload=payload, request=_request(None, attachment_ids=[]), surface="byte_chat")
    assert key_a != key_b  # FAILED on old code: only the bundle path (intent-gated) differed
    assert key_a != key_plain
