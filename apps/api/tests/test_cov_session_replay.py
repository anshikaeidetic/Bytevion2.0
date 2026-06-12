from __future__ import annotations

import asyncio
import json
from typing import Any
from uuid import uuid4

from byte_api import session_replay as sr
from byte_api.crypto import encrypt_text
from byte_api.db import SessionLocal, engine, init_db
from byte_api.models import Base, ByteCacheEntry, ByteChatMessage, ByteChatSession, ByteUser, Organization

# A user prompt long enough to clear the >= 24 char canonical-key gate.
LONG_PROMPT = "please summarize the quarterly revenue report in detail"
ASSISTANT_ANSWER = "Here is the detailed quarterly revenue summary you asked for."


# ---------------------------------------------------------------------------
# Lightweight stand-ins for the request/message objects.
# ---------------------------------------------------------------------------
class FakeMessage:
    def __init__(self, role: str, content: str) -> None:
        self.role = role
        self.content = content


class FakeRequest:
    # P2-4 (D17): replay only fires for deterministic requests, so the fixture pins a
    # low temperature by default (tests that exercise the sampling guard override it).
    def __init__(self, messages: list[FakeMessage], metadata: dict[str, Any] | None = None, temperature: float | None = 0.0) -> None:
        self.messages = messages
        self.metadata = metadata
        self.temperature = temperature


def _replayable_messages(prompt: str = LONG_PROMPT, answer: str = ASSISTANT_ANSWER) -> list[dict[str, Any]]:
    """A history where the prompt's immediately preceding answer can be replayed.

    The matched user->assistant pair must sit directly before the repeated
    current user turn (no user message in between), per _replay_content's rule.
    """
    return [
        {"role": "system", "content": "you are byte"},
        {"role": "user", "content": "an unrelated earlier warm-up question here"},
        {"role": "assistant", "content": "warm-up answer"},
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": answer},
        {"role": "user", "content": prompt},
    ]


# ---------------------------------------------------------------------------
# DB bootstrap + seeding helpers.
# ---------------------------------------------------------------------------
async def _ensure_schema() -> None:
    await init_db()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def _seed_session_with_assistant(
    *, content: str = ASSISTANT_ANSWER, metrics: dict[str, Any] | None = None, model_used: str = "", tokens_out: int = 0
) -> tuple[str, int]:
    async with SessionLocal() as session:
        org = Organization(name=f"o-{uuid4().hex[:8]}", slug=f"o-{uuid4().hex[:8]}")
        session.add(org)
        await session.flush()
        user = ByteUser(id=str(uuid4()), org_id=org.id, email=f"u-{uuid4().hex[:8]}@b.local", password_hash="x", role="owner")
        session.add(user)
        await session.flush()
        chat = ByteChatSession(id=str(uuid4()), org_id=org.id, user_id=user.id, title="t")
        session.add(chat)
        await session.flush()
        msg = ByteChatMessage(
            id=str(uuid4()),
            session_id=chat.id,
            role="assistant",
            content=content,
            model_used=model_used,
            tokens_out=tokens_out,
            byte_metrics_json=json.dumps(metrics) if metrics is not None else "{}",
        )
        session.add(msg)
        await session.commit()
        return chat.id, int(org.id)


# ===========================================================================
# Pure helpers
# ===========================================================================
def test_message_text_variants() -> None:
    assert sr._message_text({"content": "plain"}) == "plain"
    assert sr._message_text({"content": [{"text": "a"}, {"text": "b"}, {"nope": 1}, "x"]}) == "a\nb\n"
    assert sr._message_text({"content": 5}) == ""
    assert sr._message_text({}) == ""


def test_canonical_collapses_whitespace_and_lowers() -> None:
    assert sr._canonical("  Hello   WORLD\n\tnow ") == "hello world now"
    assert sr._canonical(None) == ""  # type: ignore[arg-type]


def test_last_user_text_finds_last_user() -> None:
    messages = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "reply"},
        {"role": "user", "content": "  second  "},
    ]
    assert sr._last_user_text(messages) == "second"


def test_last_user_text_none_returns_empty() -> None:
    assert sr._last_user_text([{"role": "assistant", "content": "x"}]) == ""


def test_request_prompt_joins_user_messages() -> None:
    request = FakeRequest([FakeMessage("user", "line1"), FakeMessage("assistant", "skip"), FakeMessage("user", "line2")])
    assert sr._request_prompt(request) == "line1\nline2"


def test_request_prompt_empty_messages() -> None:
    assert sr._request_prompt(FakeRequest([])) == ""


# ---------------------------------------------------------------------------
# _replay_content
# ---------------------------------------------------------------------------
def test_replay_content_happy_path() -> None:
    assert sr._replay_content(_replayable_messages()) == ASSISTANT_ANSWER


def test_replay_content_current_index_too_early() -> None:
    # Only user at index 1 -> current_index <= 1 -> "".
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": LONG_PROMPT}]
    assert sr._replay_content(messages) == ""


def test_replay_content_key_too_short() -> None:
    short = "hi there"  # < 24 chars canonical
    messages = [
        {"role": "user", "content": short},
        {"role": "assistant", "content": "a"},
        {"role": "user", "content": short},
    ]
    assert sr._replay_content(messages) == ""


def test_replay_content_no_prior_match() -> None:
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "a wholly different earlier question here"},
        {"role": "assistant", "content": "ans"},
        {"role": "user", "content": LONG_PROMPT},
    ]
    assert sr._replay_content(messages) == ""


def test_replay_content_blocked_by_intervening_user() -> None:
    # Prior identical user turn, but a user message sits between its assistant
    # answer and the current turn -> not a clean replay.
    messages = [
        {"role": "user", "content": LONG_PROMPT},
        {"role": "assistant", "content": ASSISTANT_ANSWER},
        {"role": "user", "content": "interrupting question that is fairly long"},
        {"role": "user", "content": LONG_PROMPT},
    ]
    # current_index points at the last user; the prior match's assistant is
    # followed by a user before reaching current -> any(user) is True -> blocked.
    assert sr._replay_content(messages) == ""


def test_replay_content_no_user_before_current() -> None:
    # current user is at index 2, but the only earlier "user" lines are absent.
    messages = [
        {"role": "system", "content": "s"},
        {"role": "assistant", "content": "a"},
        {"role": "user", "content": LONG_PROMPT},
    ]
    assert sr._replay_content(messages) == ""


# ---------------------------------------------------------------------------
# _assistant_metrics
# ---------------------------------------------------------------------------
def test_assistant_metrics_parses_dict() -> None:
    msg = ByteChatMessage(id="1", session_id="s", role="assistant", content="c", byte_metrics_json='{"a": 1}')
    assert sr._assistant_metrics(msg) == {"a": 1}


def test_assistant_metrics_bad_json_returns_empty() -> None:
    msg = ByteChatMessage(id="1", session_id="s", role="assistant", content="c", byte_metrics_json="{not json")
    assert sr._assistant_metrics(msg) == {}


def test_assistant_metrics_non_dict_json_returns_empty() -> None:
    msg = ByteChatMessage(id="1", session_id="s", role="assistant", content="c", byte_metrics_json="[1, 2]")
    assert sr._assistant_metrics(msg) == {}


# ---------------------------------------------------------------------------
# _metrics_reusable
# ---------------------------------------------------------------------------
def _assistant(model_used: str = "") -> ByteChatMessage:
    return ByteChatMessage(id="1", session_id="s", role="assistant", content="c", model_used=model_used)


def test_metrics_reusable_default_ok() -> None:
    assert sr._metrics_reusable({}, _assistant(), "alias-a") is True


def test_metrics_reusable_error_status_blocks() -> None:
    assert sr._metrics_reusable({"status": "error"}, _assistant(), "alias-a") is False


def test_metrics_reusable_bad_quality_state_blocks() -> None:
    assert sr._metrics_reusable({"quality_gate_state": "failed_guard"}, _assistant(), "alias-a") is False


def test_metrics_reusable_alias_mismatch_blocks() -> None:
    assert sr._metrics_reusable({"selected_alias": "alias-b"}, _assistant(), "alias-a") is False


def test_metrics_reusable_matching_alias_ok() -> None:
    assert sr._metrics_reusable({"byte_alias": "alias-a", "quality_guard_state": "quality_improved"}, _assistant(), "alias-a") is True


def test_metrics_reusable_falls_back_to_model_used() -> None:
    # No alias in metrics -> uses assistant.model_used; mismatch blocks.
    assert sr._metrics_reusable({}, _assistant(model_used="alias-z"), "alias-a") is False
    assert sr._metrics_reusable({}, _assistant(model_used="alias-a"), "alias-a") is True


# ===========================================================================
# Async DB paths
# ===========================================================================
def test_assistant_for_content_matches_decrypted() -> None:
    async def _run() -> tuple[Any, Any, Any]:
        await _ensure_schema()
        session_id, org_id = await _seed_session_with_assistant(content=ASSISTANT_ANSWER)
        async with SessionLocal() as session:
            found = await sr._assistant_for_content(session, org_id, session_id, ASSISTANT_ANSWER)
            missing = await sr._assistant_for_content(session, org_id, session_id, "nope different content")
            # Org-ownership join (D10): a different org asking about this session id sees nothing,
            # even with the exact content in hand.
            foreign = await sr._assistant_for_content(session, org_id + 999_999, session_id, ASSISTANT_ANSWER)
            return found, missing, foreign

    found, missing, foreign = asyncio.run(_run())
    assert found is not None
    assert found.content == ASSISTANT_ANSWER
    assert missing is None
    assert foreign is None


def test_lookup_session_turn_replay_hit() -> None:
    async def _run() -> dict[str, Any] | None:
        await _ensure_schema()
        session_id, org_id = await _seed_session_with_assistant(
            content=ASSISTANT_ANSWER, metrics={"tokens_out": 17, "selected_alias": "alias-a"}
        )
        request = FakeRequest(_to_fake(_replayable_messages()), metadata={"session_id": session_id})
        async with SessionLocal() as session:
            return await sr._lookup_session_turn_replay(
                session, org_id=org_id, alias_name="alias-a", request=request, messages=_replayable_messages(), prompt_tokens=42
            )

    result = asyncio.run(_run())
    assert result is not None
    assert result["kind"] == "session_exact"
    assert result["content"] == ASSISTANT_ANSWER
    assert result["prompt_tokens"] == 42
    assert result["completion_tokens"] == 17
    assert result["semantic_risk_state"] == "safe_exact"


def test_lookup_session_turn_replay_foreign_org_session_is_ignored() -> None:
    # D10 regression: the session row's org must match the CALLER org. A foreign org presenting a
    # valid session_id (client-controlled metadata) must not get a replay decision from it.
    async def _run() -> dict[str, Any] | None:
        await _ensure_schema()
        session_id, org_id = await _seed_session_with_assistant(
            content=ASSISTANT_ANSWER, metrics={"tokens_out": 17, "selected_alias": "alias-a"}
        )
        request = FakeRequest(_to_fake(_replayable_messages()), metadata={"session_id": session_id})
        async with SessionLocal() as session:
            return await sr._lookup_session_turn_replay(
                session, org_id=org_id + 999_999, alias_name="alias-a", request=request, messages=_replayable_messages(), prompt_tokens=42
            )

    assert asyncio.run(_run()) is None


def test_lookup_session_turn_replay_no_session_id() -> None:
    async def _run() -> dict[str, Any] | None:
        await _ensure_schema()
        request = FakeRequest(_to_fake(_replayable_messages()), metadata={})
        async with SessionLocal() as session:
            return await sr._lookup_session_turn_replay(
                session, org_id=1, alias_name="alias-a", request=request, messages=_replayable_messages(), prompt_tokens=10
            )

    assert asyncio.run(_run()) is None


def test_lookup_session_turn_replay_no_replay_content() -> None:
    async def _run() -> dict[str, Any] | None:
        await _ensure_schema()
        session_id, org_id = await _seed_session_with_assistant()
        # Messages with no prior identical user turn -> content empty -> None.
        messages = [
            {"role": "user", "content": "a totally unique single question here"},
        ]
        request = FakeRequest(_to_fake(messages), metadata={"session_id": session_id})
        async with SessionLocal() as session:
            return await sr._lookup_session_turn_replay(
                session, org_id=org_id, alias_name="alias-a", request=request, messages=messages, prompt_tokens=10
            )

    assert asyncio.run(_run()) is None


def test_lookup_session_turn_replay_assistant_missing() -> None:
    async def _run() -> dict[str, Any] | None:
        await _ensure_schema()
        # Seed a session whose stored assistant content differs from the replay content.
        session_id, org_id = await _seed_session_with_assistant(content="some other stored answer entirely")
        request = FakeRequest(_to_fake(_replayable_messages()), metadata={"session_id": session_id})
        async with SessionLocal() as session:
            return await sr._lookup_session_turn_replay(
                session, org_id=org_id, alias_name="alias-a", request=request, messages=_replayable_messages(), prompt_tokens=10
            )

    assert asyncio.run(_run()) is None


def test_lookup_session_turn_replay_metrics_not_reusable() -> None:
    async def _run() -> dict[str, Any] | None:
        await _ensure_schema()
        session_id, org_id = await _seed_session_with_assistant(
            content=ASSISTANT_ANSWER, metrics={"status": "error", "selected_alias": "alias-a"}
        )
        request = FakeRequest(_to_fake(_replayable_messages()), metadata={"session_id": session_id})
        async with SessionLocal() as session:
            return await sr._lookup_session_turn_replay(
                session, org_id=org_id, alias_name="alias-a", request=request, messages=_replayable_messages(), prompt_tokens=10
            )

    assert asyncio.run(_run()) is None


def test_lookup_session_turn_replay_completion_tokens_fallback_to_approx() -> None:
    async def _run() -> dict[str, Any] | None:
        await _ensure_schema()
        # No tokens_out in metrics and message tokens_out == 0 -> approx_tokens(content).
        session_id, org_id = await _seed_session_with_assistant(content=ASSISTANT_ANSWER, metrics={"selected_alias": "alias-a"}, tokens_out=0)
        request = FakeRequest(_to_fake(_replayable_messages()), metadata={"session_id": session_id})
        async with SessionLocal() as session:
            return await sr._lookup_session_turn_replay(
                session, org_id=org_id, alias_name="alias-a", request=request, messages=_replayable_messages(), prompt_tokens=5
            )

    result = asyncio.run(_run())
    assert result is not None
    # approx_tokens(ASSISTANT_ANSWER) == (len + 3)//4
    assert result["completion_tokens"] == (len(ASSISTANT_ANSWER) + 3) // 4


# ---------------------------------------------------------------------------
# lookup_response_shortcut
# ---------------------------------------------------------------------------
def test_lookup_response_shortcut_session_replay_branch() -> None:
    async def _run() -> dict[str, Any] | None:
        await _ensure_schema()
        session_id, org_id = await _seed_session_with_assistant(
            content=ASSISTANT_ANSWER, metrics={"tokens_out": 9, "selected_alias": "alias-a"}
        )
        request = FakeRequest(_to_fake(_replayable_messages()), metadata={"session_id": session_id})
        async with SessionLocal() as session:
            # multi_model False -> route cache miss -> falls through to replay.
            return await sr.lookup_response_shortcut(
                session,
                org_id=org_id,
                prompt_hash="",
                current_alias="alias-a",
                requested_model="gpt-4",
                routing_status="inactive",
                multi_model=False,
                request=request,
                messages=_replayable_messages(),
                prompt_tokens=33,
            )

    result = asyncio.run(_run())
    assert result is not None
    assert result["status"] == "hit"
    assert result["kind"] == "session_exact"
    assert result["completion_tokens"] == 9


def test_lookup_response_shortcut_replay_requires_caller_org() -> None:
    # D10 regression through the public entry point: same session_id, wrong org -> no shortcut.
    async def _run() -> dict[str, Any] | None:
        await _ensure_schema()
        session_id, org_id = await _seed_session_with_assistant(
            content=ASSISTANT_ANSWER, metrics={"tokens_out": 9, "selected_alias": "alias-a"}
        )
        request = FakeRequest(_to_fake(_replayable_messages()), metadata={"session_id": session_id})
        async with SessionLocal() as session:
            return await sr.lookup_response_shortcut(
                session,
                org_id=org_id + 999_999,
                prompt_hash="",
                current_alias="alias-a",
                requested_model="gpt-4",
                routing_status="inactive",
                multi_model=False,
                request=request,
                messages=_replayable_messages(),
                prompt_tokens=33,
            )

    assert asyncio.run(_run()) is None


def test_lookup_response_shortcut_returns_none_when_nothing_matches() -> None:
    async def _run() -> dict[str, Any] | None:
        await _ensure_schema()
        session_id, org_id = await _seed_session_with_assistant(content="unrelated stored answer text here")
        # Current message has no prior duplicate -> no replay, no route hit.
        messages = [{"role": "user", "content": "a brand new never-seen-before question goes here"}]
        request = FakeRequest(_to_fake(messages), metadata={"session_id": session_id})
        async with SessionLocal() as session:
            return await sr.lookup_response_shortcut(
                session,
                org_id=org_id,
                prompt_hash="",
                current_alias="alias-a",
                requested_model="gpt-4",
                routing_status="inactive",
                multi_model=False,
                request=request,
                messages=messages,
                prompt_tokens=1,
            )

    assert asyncio.run(_run()) is None


def test_lookup_response_shortcut_route_cache_hit_branch() -> None:
    async def _run() -> dict[str, Any] | None:
        await _ensure_schema()
        ph = uuid4().hex[:16]
        async with SessionLocal() as session:
            org = Organization(name=f"o-{uuid4().hex[:8]}", slug=f"o-{uuid4().hex[:8]}")
            session.add(org)
            await session.flush()
            org_id = int(org.id)
            session.add(
                ByteCacheEntry(
                    org_id=org_id,
                    cache_key=uuid4().hex,
                    alias="provider-other",
                    answer_cipher=encrypt_text("route cached body"),
                    prompt_hash=ph,
                    quality_guard_state="quality_held",
                    prompt_tokens=4,
                    completion_tokens=6,
                )
            )
            await session.commit()
        request = FakeRequest(_to_fake(_replayable_messages()), metadata={"session_id": "none"})
        async with SessionLocal() as session:
            return await sr.lookup_response_shortcut(
                session,
                org_id=org_id,
                prompt_hash=ph,
                current_alias="provider-current",  # differs from cached alias -> eligible
                requested_model="auto",  # router model
                routing_status="active",
                multi_model=True,
                request=request,
                messages=_replayable_messages(),
                prompt_tokens=12,
            )

    result = asyncio.run(_run())
    assert result is not None
    assert result["status"] == "hit"
    assert result["kind"] == "route_exact"
    assert result["content"] == "route cached body"
    assert result["semantic_risk_state"] == "safe_route_exact"


def _to_fake(messages: list[dict[str, Any]]) -> list[FakeMessage]:
    return [FakeMessage(str(m.get("role")), str(m.get("content"))) for m in messages]


def test_replay_guards_creative_temperature_and_retry() -> None:
    # P2-4 (D17): replay never fires for creative intents, sampled requests
    # (temperature unset or > 0.35), or an explicit "again/retry" ask. Each guard
    # exits before any DB access, so session=None proves the early return.
    import asyncio as _asyncio
    from types import SimpleNamespace

    from byte_api.session_replay import _lookup_session_turn_replay

    long_text = "Summarize the ledger reconciliation steps for the byte workspace deployment in detail."
    messages = [
        {"role": "user", "content": long_text},
        {"role": "assistant", "content": "The steps are recorded and reconciled across regions for every group."},
        {"role": "user", "content": long_text},
    ]

    def request(temperature: float | None, text_suffix: str = "") -> SimpleNamespace:
        msgs = [SimpleNamespace(role="user", content=long_text + text_suffix)]
        return SimpleNamespace(metadata={"session_id": "s-replay"}, attachment_ids=[], temperature=temperature, messages=msgs)

    async def run(req: SimpleNamespace, intent: str = "", msgs: list[dict] | None = None) -> dict | None:
        return await _lookup_session_turn_replay(
            None, org_id=1, alias_name="byte-a", request=req, messages=msgs or messages, prompt_tokens=64, intent_class=intent
        )

    # Unset temperature -> the provider samples at its default -> no replay.
    assert _asyncio.run(run(request(None))) is None
    # Set above the deterministic ceiling -> no replay.
    assert _asyncio.run(run(request(0.9))) is None
    # Creative intent -> never replayed.
    assert _asyncio.run(run(request(0.0), intent="creative")) is None
    # An explicit retry ask -> never replayed.
    retry_messages = [
        *messages[:-1],
        {"role": "user", "content": long_text + " Try again with a different answer please."},
    ]
    assert _asyncio.run(run(request(0.0), msgs=retry_messages)) is None
