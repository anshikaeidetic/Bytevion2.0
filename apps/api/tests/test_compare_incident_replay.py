"""Phase 4: end-to-end replay of the admin.bytevion.com compare-mode incident.

The production pair (byte_request 1761 / direct 1762): two documents uploaded in
sequence, then the anaphoric "Tell me about this in pointers." bound only to the
NEW document. The byte lane never carried the term sheet (tokens_in 2366 vs 6792),
re-summarized its own resume answer, and the pair still booked `dominant`,
`accuracy_lift: 1`, savings, and 5,240 "avoided" tokens (= the missing document).

Two replays:
 * the FIXED pipeline: the byte lane now carries the new document's content
   (anchors + units intact) for the exact anaphoric question, both lanes prove
   the same sha, and no divergence is flagged;
 * a SIMULATED regression (byte-side expansion knocked out): the server-side
   divergence guard catches the wrong-document pair — savings/tokens/latency
   credit withheld, ledger `divergence_blocked`, dominance capped, the gap kept
   as informational `tokens_in_gap`.

Hermetic: fresh uuid orgs, in-process provider server, no network.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from uuid import uuid4

import byte_api.attachments as attachments_module
from byte_api.app import create_app
from byte_api.config import get_settings
from fastapi.testclient import TestClient

QUESTION = "Tell me about this in pointers."
TERM_ANCHOR = "$4.2M"
RESUME_TEXT = (
    "## Profile\n\nLakshay Sethi, full-stack engineer.\n\n"
    "## Highlights\n\n" + "Shipped the analytics platform in 1.5 weeks using React and Node. " * 8
)
TERM_SHEET_TEXT = (
    "## Investment\n\n" + "Kae Capital invests $4.2M at a $18M pre-money valuation. " * 10
    + "\n\n## Timeline\n\nThe round closes in 1.5 weeks after signing, with diligence capped at 21 days."
)
TERM_ANSWER = (
    "Key points: Kae Capital invests $4.2M at a $18M pre-money valuation; "
    "the round closes in 1.5 weeks after signing; diligence is capped at 21 days."
)
RESUME_RERUN_ANSWER = (
    "Here are the pointers: Lakshay Sethi is a full-stack engineer who shipped "
    "the analytics platform in record time using React and Node."
)


def _signup(client: TestClient) -> dict[str, str]:
    suffix = uuid4().hex[:10]
    response = client.post(
        "/api/v1/auth/signup",
        json={"email": f"replay-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"Byte Replay {suffix}"},
    )
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def _sse_events(text: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for block in text.split("\n\n"):
        block = block.strip()
        if not block.startswith("data: "):
            continue
        data = block.removeprefix("data: ").strip()
        if data and data != "[DONE]":
            events.append(json.loads(data))
    return events


class _IncidentHandler(BaseHTTPRequestHandler):
    """Answers about the term sheet ONLY when the request actually carried it —
    otherwise it re-summarizes the resume conversation, exactly like the incident."""

    captured: list[dict[str, Any]] = []

    def do_GET(self) -> None:
        if self.path != "/v1/models":
            self.send_response(404)
            self.end_headers()
            return
        body = json.dumps({
            "data": [
                {"id": "byte-replay-alpha", "label": "Byte Replay Alpha", "context_window": 16384, "pricing": {"input_per_1m": 1.0, "output_per_1m": 3.0, "currency": "USD"}},
            ]
        }).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0") or 0)
        raw = self.rfile.read(length) if length > 0 else b""
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        try:
            payload = json.loads(raw.decode("utf-8")) if raw else {}
        except json.JSONDecodeError:
            payload = {}
        type(self).captured.append(payload)
        blob = "\n".join(str(item.get("content") or "") for item in (payload.get("messages") or []))
        answer = TERM_ANSWER if TERM_ANCHOR in blob else RESUME_RERUN_ANSWER
        usage = {"prompt_tokens": max(1, len(blob) // 4), "completion_tokens": len(answer) // 4}
        if payload.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for chunk in (
                {"choices": [{"delta": {"content": answer}, "finish_reason": None}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": usage},
            ):
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            return
        body = json.dumps({
            "id": "byte-replay",
            "object": "chat.completion",
            "model": str(payload.get("model") or "byte-replay-alpha"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}],
            "usage": {"total_tokens": usage["prompt_tokens"] + usage["completion_tokens"], **usage},
        }).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, _format: str, *_args: Any) -> None:
        return


class _IncidentServer:
    def __enter__(self) -> str:
        _IncidentHandler.captured = []
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _IncidentHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_port}/v1"

    def __exit__(self, *_args: Any) -> None:
        self.server.shutdown()
        self.thread.join(timeout=2)


def _enable_model(client: TestClient, headers: dict[str, str], base_url: str) -> str:
    created = client.post(
        "/api/v1/model-connections",
        headers=headers,
        json={"label": "replay", "base_url": base_url, "api_key": f"{'sk'}-replay-{uuid4().hex}", "gateway_mode": "byte_compatible", "auto_fetch": False},
    )
    assert created.status_code == 200, created.text
    fetched = client.post(f"/api/v1/model-connections/{created.json()['id']}/fetch-models", headers=headers)
    assert fetched.status_code == 200, fetched.text
    models = client.get("/api/v1/models", headers=headers).json()["models"]
    model = next(item for item in models if item["pricing_status"] == "verified")
    patched = client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True, "compare_enabled": True})
    assert patched.status_code == 200, patched.text
    return model["byte_alias"]


def _upload(client: TestClient, headers: dict[str, str], filename: str, body: bytes) -> dict[str, Any]:
    response = client.post("/api/v1/attachments", headers=headers, files={"file": (filename, body, "text/markdown")})
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["status"] == "ready", payload
    return payload


def _incident_transcript() -> list[dict[str, str]]:
    """Turn-3 history (the resume conversation) + the turn-4 anaphoric question."""
    return [
        {"role": "user", "content": "Explain the resume"},
        {"role": "assistant", "content": "The resume shows Lakshay Sethi shipped the analytics platform in 1.5 weeks using React and Node."},
        {"role": "user", "content": QUESTION},
    ]


def _run_incident_pair(client: TestClient, headers: dict[str, str], alias: str, term_sheet_id: str) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    with client.stream(
        "POST",
        "/api/v1/compare/chat",
        headers=headers,
        json={
            "model": alias,
            "messages": _incident_transcript(),
            "attachment_ids": [term_sheet_id],
        },
    ) as response:
        assert response.status_code == 200
        text = "".join(response.iter_text())
    events = _sse_events(text)
    done = {event["panel"]: event for event in events if event.get("done") and event.get("panel")}
    assert set(done) == {"direct", "byte"}, f"panels: {sorted(done)}"
    blobs = [
        "\n".join(str(item.get("content") or "") for item in (capture.get("messages") or []))
        for capture in _IncidentHandler.captured
    ]
    return done["byte"], done["direct"], blobs


def test_incident_replay_byte_lane_carries_the_new_document() -> None:
    """The exact incident shape on the FIXED pipeline: the anaphoric follow-up about a
    just-attached document reaches BOTH lanes with the document's content. On 0c7fa79
    this failed three ways: the byte lane carried no term-sheet text (anaphora-blind
    plan_dense escalated nothing), there was no per-lane attachment proof, and the
    pair booked the missing content as savings."""
    get_settings.cache_clear()
    try:
        with _IncidentServer() as base_url, TestClient(create_app()) as client:
            headers = _signup(client)
            alias = _enable_model(client, headers, base_url)
            _upload(client, headers, "Lakshay_Sethi.md", RESUME_TEXT.encode())
            term_sheet = _upload(client, headers, "Term_Sheet_Kae_Capital.md", TERM_SHEET_TEXT.encode())

            byte_done, _direct_done, blobs = _run_incident_pair(client, headers, alias, term_sheet["id"])

            # Both provider calls carried the TERM SHEET's content — anchor and unit
            # intact ("1.5 weeks", never a bare "1.5" stripped of its unit).
            term_calls = [blob for blob in blobs if TERM_ANCHOR in blob]
            assert len(term_calls) >= 2, f"a lane answered without the term sheet: {blobs}"
            assert all("1.5 weeks" in blob for blob in term_calls)

            summary = byte_done["metrics"]["compare_summary"]
            # Per-lane attachment proof: both lanes delivered the SAME document.
            for key in ("direct_attachments_used", "byte_attachments_used"):
                used = summary[key]
                assert len(used) == 1, f"{key}: {used}"
                assert used[0]["id"] == term_sheet["id"]
                assert int(used[0]["delivered_tokens"]) > 0
            assert summary["direct_attachments_used"][0]["sha256"] == summary["byte_attachments_used"][0]["sha256"]

            # Identical grounded answers: no divergence, and the verdict axes are
            # honest (never the incident's dominant-on-wrong-document).
            assert summary["content_divergence_risk"] is False
            assert float(summary["content_equivalence"]["anchor_overlap"]) > 0.6
            assert summary["dominance_status"] != "failed"
            metrics = byte_done["metrics"]
            assert metrics["savings_ledger_state"] != "divergence_blocked"
    finally:
        get_settings.cache_clear()


def test_incident_regression_is_caught_by_the_divergence_guard(monkeypatch) -> None:
    """Defense in depth: knock the byte lane's attachment expansion back out (the
    incident's content loss) and the pair must NOT book the loss as a win — savings,
    avoided tokens, and latency credit are withheld, the ledger reads
    divergence_blocked, dominance is capped, and the gap stays visible."""

    async def _no_byte_expansion(session: Any, request: Any, org_id: Any) -> Any:
        return request

    get_settings.cache_clear()
    try:
        with _IncidentServer() as base_url, TestClient(create_app()) as client:
            headers = _signup(client)
            alias = _enable_model(client, headers, base_url)
            _upload(client, headers, "Lakshay_Sethi.md", RESUME_TEXT.encode())
            term_sheet = _upload(client, headers, "Term_Sheet_Kae_Capital.md", TERM_SHEET_TEXT.encode())
            # The byte lane loses its expansion AFTER upload/readiness (the gate is
            # untouched): exactly the incident's wrong-document mechanics.
            monkeypatch.setattr(attachments_module, "expand_request_attachments", _no_byte_expansion)

            byte_done, _direct_done, blobs = _run_incident_pair(client, headers, alias, term_sheet["id"])

            # The regression reproduced at the provider boundary: exactly ONE lane
            # (direct) carried the term sheet; the other answered from the resume
            # conversation alone.
            term_calls = [blob for blob in blobs if TERM_ANCHOR in blob]
            assert term_calls, f"no provider call carried the term sheet: {blobs}"
            assert len(term_calls) < len(blobs), "both lanes carried the doc — the regression did not reproduce"

            metrics = byte_done["metrics"]
            summary = metrics["compare_summary"]
            # The wrong-document pair is flagged...
            assert summary["content_divergence_risk"] is True
            assert metrics["content_divergence_risk"] is True
            # ...savings/token/latency credit is withheld...
            assert summary["savings_usd"] == 0.0
            assert summary["compare_tokens_avoided"] == 0
            assert summary["budget_reduced_tokens"] == 0
            assert summary["latency_saved_ms"] == 0
            assert metrics["savings_usd"] == 0.0
            assert metrics["compare_tokens_avoided"] == 0
            assert metrics["savings_ledger_state"] == "divergence_blocked"
            # ...the verdict can never read dominant on a wrong-document answer, and a
            # lift "measured" across non-equivalent content is withheld (the incident
            # booked accuracy_lift: 1 for the wrong-document answer)...
            assert summary["dominance_status"] not in {"dominant", "partial"}
            assert summary["accuracy_lift"] is None
            assert summary["accuracy_lift_fraction"] is None
            assert metrics["accuracy_lift"] is None
            # ...and the gap stays visible as INFORMATION, not credit.
            assert int(metrics["tokens_in_gap"]) > 0
            assert summary["tokens_in_gap"] == metrics["tokens_in_gap"]
            # The lanes' attachment proof tells the story: direct delivered the doc,
            # the byte lane has nothing.
            assert summary["direct_attachments_used"] and int(summary["direct_attachments_used"][0]["delivered_tokens"]) > 0
            assert summary["byte_attachments_used"] == []
    finally:
        get_settings.cache_clear()
