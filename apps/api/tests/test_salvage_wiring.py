"""Salvage Not Regenerate — wiring proofs through the real execute path.

Each test drives the live gateway with a stub provider and proves the value-matrix contract:
the layer fires with evidence stamps and honest accounting when (env mode + org toggle) allow it,
stays provably silent when either key is off, and every failure path lands on today's behaviour.
"""

from __future__ import annotations

from typing import Any
from uuid import uuid4

import byte_api.services as services
from byte_api.app import create_app
from byte_api.native_adapters import ByteNativeResult
from fastapi.testclient import TestClient

# A long, stable answer (~600 tokens) so the gray-zone draft clears the EV gate at realistic prices.
LEDGER_ANSWER = " ".join(
    f"The Byte savings ledger keeps a signed entry for request group {index}: raw provider cost, the byte cost, "
    "the counterfactual mixture, and the channel split so the totals reconcile to the cent."
    for index in range(24)
)

PROMPT_A = "Explain how the Byte savings ledger records signed cost deltas and channel splits for every gateway request in production"
PROMPT_B = "Explain how the Byte savings ledger records signed cost deltas and channel splits for most gateway requests in staging"


def _signup(client: TestClient) -> tuple[dict[str, str], dict[str, Any]]:
    suffix = uuid4().hex[:8]
    response = client.post(
        "/api/v1/auth/signup",
        json={"email": f"salvage-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"Byte Salvage {suffix}"},
    )
    assert response.status_code == 200
    body = response.json()
    return {"Authorization": f"Bearer {body['access_token']}"}, body


def _create_alias(client: TestClient, headers: dict[str, str], alias_name: str, *, input_price: float = 3.0, output_price: float = 15.0, model_ref: str = "private-model") -> None:
    endpoint = client.post(
        "/api/v1/endpoints",
        headers=headers,
        json={
            "label": f"endpoint-{alias_name}",
            "endpoint_url": f"https://provider-{alias_name}.byte.test/v1",
            "secret_key": "secret",
            "adapter_profile": "byte_compatible",
        },
    )
    assert endpoint.status_code == 200
    alias = client.post(
        "/api/v1/aliases",
        headers=headers,
        json={
            "endpoint_id": endpoint.json()["id"],
            "alias": alias_name,
            "model_ref": model_ref,
            "input_price_per_million": input_price,
            "output_price_per_million": output_price,
        },
    )
    assert alias.status_code == 200


def _api_key(client: TestClient, headers: dict[str, str]) -> str:
    return client.post("/api/v1/keys", headers=headers, json={"name": "salvage"}).json()["key"]


def _latest_detail(client: TestClient, headers: dict[str, str]) -> dict[str, Any]:
    listing = client.get("/api/v1/requests", headers=headers).json()
    rows = listing if isinstance(listing, list) else listing.get("requests", [])
    assert rows, "no recorded requests"
    return client.get(f"/api/v1/requests/{rows[0]['id']}", headers=headers).json()


class _SalvageProvider:
    """Stub provider that answers generation calls with the ledger answer and salvage-contract
    calls (recognized by the draft markers) with a scripted verdict."""

    def __init__(self, salvage_response: str) -> None:
        self.generation_calls = 0
        self.salvage_calls = 0
        self.salvage_payloads: list[dict[str, Any]] = []
        self.salvage_response = salvage_response

    async def __call__(self, payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        text = "\n".join(str(m.get("content") or "") for m in payload.get("messages", []) if isinstance(m, dict))
        if "BYTE-DRAFT-BEGIN" in text:
            self.salvage_calls += 1
            self.salvage_payloads.append(payload)
            return ByteNativeResult(
                content=self.salvage_response,
                usage={"prompt_tokens": 700, "completion_tokens": 12},
                finish_reason="stop",
            )
        self.generation_calls += 1
        return ByteNativeResult(
            content=LEDGER_ANSWER,
            usage={"prompt_tokens": 40, "completion_tokens": 620},
            finish_reason="stop",
        )


def _activate_salvage(monkeypatch: Any) -> None:
    monkeypatch.setenv("BYTE_SALVAGE_MODE", "active")
    services.get_settings.cache_clear()


def _run_gray_zone_pair(client: TestClient, key: str, alias: str) -> tuple[Any, Any]:
    first = client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={"model": alias, "messages": [{"role": "user", "content": PROMPT_A}]},
    )
    second = client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={"model": alias, "messages": [{"role": "user", "content": PROMPT_B}]},
    )
    return first, second


def test_salvage_serves_valid_draft_for_gray_zone_paraphrase(monkeypatch: Any) -> None:
    provider = _SalvageProvider("BYTE-SALVAGE: VALID")
    monkeypatch.setattr(services, "native_complete", provider)
    _activate_salvage(monkeypatch)
    try:
        with TestClient(create_app()) as client:
            headers, _ = _signup(client)
            alias = f"byte-slv-{uuid4().hex[:8]}"
            _create_alias(client, headers, alias)
            key = _api_key(client, headers)
            first, second = _run_gray_zone_pair(client, key, alias)
            assert first.status_code == 200 and second.status_code == 200
            assert provider.generation_calls == 1, "the paraphrase must not regenerate"
            assert provider.salvage_calls == 1, "the gray-zone draft must be verified once"
            assert second.json()["choices"][0]["message"]["content"] == LEDGER_ANSWER
            detail = _latest_detail(client, headers)
            salvage = (detail.get("decision_trace") or {}).get("salvage") or {}
            assert salvage.get("state") == "accepted_valid"
            assert salvage.get("draft_source") == "semantic_gray_zone"
            assert int(salvage.get("tokens_out") or 0) == 12, "billed output must be the verdict, not the answer"
    finally:
        services.get_settings.cache_clear()


def test_salvage_applies_patch_ops_to_the_draft(monkeypatch: Any) -> None:
    patch_response = (
        "BYTE-SALVAGE: PATCH\n"
        "<<<<<<< FIND\n"
        "request group 0\n"
        "=======\n"
        "request group zero\n"
        ">>>>>>> END"
    )
    provider = _SalvageProvider(patch_response)
    monkeypatch.setattr(services, "native_complete", provider)
    _activate_salvage(monkeypatch)
    try:
        with TestClient(create_app()) as client:
            headers, _ = _signup(client)
            alias = f"byte-slv-{uuid4().hex[:8]}"
            _create_alias(client, headers, alias)
            key = _api_key(client, headers)
            _, second = _run_gray_zone_pair(client, key, alias)
            assert second.status_code == 200
            content = second.json()["choices"][0]["message"]["content"]
            assert "request group zero" in content
            assert "request group 1:" in content, "untouched draft text must survive the patch"
            assert provider.generation_calls == 1
            detail = _latest_detail(client, headers)
            salvage = (detail.get("decision_trace") or {}).get("salvage") or {}
            assert salvage.get("state") == "accepted_patched"
            assert int(salvage.get("patch_ops") or 0) == 1
    finally:
        services.get_settings.cache_clear()


def test_salvage_rejection_falls_back_with_honest_extra_cost(monkeypatch: Any) -> None:
    provider = _SalvageProvider("I cannot evaluate this draft, sorry.")
    monkeypatch.setattr(services, "native_complete", provider)
    _activate_salvage(monkeypatch)
    try:
        with TestClient(create_app()) as client:
            headers, _ = _signup(client)
            alias = f"byte-slv-{uuid4().hex[:8]}"
            _create_alias(client, headers, alias)
            key = _api_key(client, headers)
            _, second = _run_gray_zone_pair(client, key, alias)
            assert second.status_code == 200
            assert second.json()["choices"][0]["message"]["content"] == LEDGER_ANSWER
            assert provider.salvage_calls == 1
            assert provider.generation_calls == 2, "a rejected salvage must regenerate"
            detail = _latest_detail(client, headers)
            salvage = (detail.get("decision_trace") or {}).get("salvage") or {}
            assert str(salvage.get("state") or "").startswith("fallback_")
    finally:
        services.get_settings.cache_clear()


def test_salvage_shadow_mode_stamps_without_acting(monkeypatch: Any) -> None:
    provider = _SalvageProvider("BYTE-SALVAGE: VALID")
    monkeypatch.setattr(services, "native_complete", provider)
    monkeypatch.setenv("BYTE_SALVAGE_MODE", "shadow")
    services.get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            headers, _ = _signup(client)
            alias = f"byte-slv-{uuid4().hex[:8]}"
            _create_alias(client, headers, alias)
            key = _api_key(client, headers)
            _, second = _run_gray_zone_pair(client, key, alias)
            assert second.status_code == 200
            assert provider.salvage_calls == 0, "shadow mode must not spend"
            assert provider.generation_calls == 2
            detail = _latest_detail(client, headers)
            salvage = (detail.get("decision_trace") or {}).get("salvage") or {}
            assert salvage.get("state") == "shadow_would_attempt"
    finally:
        services.get_settings.cache_clear()


def test_salvage_org_toggle_governs_the_layer(monkeypatch: Any) -> None:
    provider = _SalvageProvider("BYTE-SALVAGE: VALID")
    monkeypatch.setattr(services, "native_complete", provider)
    _activate_salvage(monkeypatch)
    try:
        with TestClient(create_app()) as client:
            headers, _ = _signup(client)
            alias = f"byte-slv-{uuid4().hex[:8]}"
            _create_alias(client, headers, alias)
            patched = client.patch("/api/v1/optimizations", headers=headers, json={"answer_salvage": False})
            assert patched.status_code == 200
            assert patched.json()["settings"]["answer_salvage"] is False
            key = _api_key(client, headers)
            _, second = _run_gray_zone_pair(client, key, alias)
            assert second.status_code == 200
            assert provider.salvage_calls == 0, "org opt-out must silence the layer"
            assert provider.generation_calls == 2
            detail = _latest_detail(client, headers)
            salvage = (detail.get("decision_trace") or {}).get("salvage") or {}
            assert salvage.get("state") in {"", None}
    finally:
        services.get_settings.cache_clear()


HEDGED_PROBE_ANSWER = " ".join(
    f"I am not entirely certain, but the ledger might possibly record entry {index} as a signed delta, "
    "though it could perhaps depend on the channel split."
    for index in range(18)
)


def test_cascade_escalation_hands_the_probe_draft_to_the_strong_model(monkeypatch: Any) -> None:
    """T2: with salvage active, escalation verifies/patches the cheap probe's draft instead of
    regenerating from scratch on the strong model — the probe spend becomes a draft subsidy."""

    calls = {"eff_generations": 0, "strong_generations": 0, "strong_salvages": 0}
    strong_salvage_payloads: list[dict[str, Any]] = []
    patch_response = (
        "BYTE-SALVAGE: PATCH\n"
        "<<<<<<< FIND\n"
        "record entry 0 as a signed delta\n"
        "=======\n"
        "record entry zero as a verified signed delta\n"
        ">>>>>>> END"
    )

    async def provider(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        text = "\n".join(str(m.get("content") or "") for m in payload.get("messages", []) if isinstance(m, dict))
        endpoint_url = str(payload.get("endpoint_url") or "")
        if "BYTE-DRAFT-BEGIN" in text:
            calls["strong_salvages"] += 1
            strong_salvage_payloads.append(payload)
            return ByteNativeResult(content=patch_response, usage={"prompt_tokens": 600, "completion_tokens": 40}, finish_reason="stop")
        if "byte-eff-" in endpoint_url:
            calls["eff_generations"] += 1
            # finish_reason=length drops the probe's completion-confidence signal, forcing the
            # escalation edge deterministically.
            return ByteNativeResult(content=HEDGED_PROBE_ANSWER, usage={"prompt_tokens": 30, "completion_tokens": 380}, finish_reason="length")
        calls["strong_generations"] += 1
        return ByteNativeResult(content="Strong full regeneration answer.", usage={"prompt_tokens": 30, "completion_tokens": 200}, finish_reason="stop")

    monkeypatch.setattr(services, "native_complete", provider)
    monkeypatch.setenv("BYTE_SALVAGE_MODE", "active")
    monkeypatch.setenv("BYTE_ROUTER_CASCADE_MODE", "accuracy")
    services.get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            headers, _ = _signup(client)
            suffix = uuid4().hex[:8]
            eff_alias = f"byte-eff-{suffix}"
            strong_alias = f"byte-strong-{suffix}"
            # Distinct model_refs, mirroring reality: a cascade pair is a CHEAP model vs a STRONG
            # model. With one shared ref the two aliases are same-model channel twins, and provider
            # arbitrage (correctly, by design) best-executes the strong lane onto the cheap channel
            # once any earlier test seeds channel-health evidence — which collapses the cascade this
            # test exists to exercise.
            _create_alias(client, headers, eff_alias, input_price=0.4, output_price=1.6, model_ref=f"eff-model-{suffix}")
            _create_alias(client, headers, strong_alias, input_price=3.0, output_price=15.0, model_ref=f"strong-model-{suffix}")

            from byte_api.models import ByteAlias
            from byte_router.engine import ByteDecision
            from sqlalchemy import select as sa_select

            original_pair = services.auto_pair_status
            original_route = services.decide_auto_route

            async def fake_pair(session: Any, org_id: int, **kwargs: Any) -> dict[str, Any]:
                eff = (await session.execute(sa_select(ByteAlias).where(ByteAlias.alias == eff_alias))).scalar_one()
                strong = (await session.execute(sa_select(ByteAlias).where(ByteAlias.alias == strong_alias))).scalar_one()
                return {"ready": True, "efficiency_alias": eff, "baseline_alias": strong, "strong_alias": strong}

            async def fake_route(*args: Any, **kwargs: Any) -> Any:
                return ByteDecision(
                    profile_slug="auto",
                    router_kind="byte_matrix",
                    router_label="Byte Matrix",
                    selected_alias=strong_alias,
                    selected_lane="precision",
                    decision_score=0.7,
                    threshold=0.5,
                    prompt_tokens=24,
                    prompt_hash="salvagetesthash",
                )

            monkeypatch.setattr(services, "auto_pair_status", fake_pair)
            monkeypatch.setattr(services, "decide_auto_route", fake_route)
            try:
                key = _api_key(client, headers)
                response = client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json={
                        "model": "auto",
                        "messages": [{"role": "user", "content": "Summarize how the Byte ledger keeps signed savings entries reconciled."}],
                        "optimization_overrides": {"preset": "reliability_first"},
                    },
                )
                assert response.status_code == 200
                content = response.json()["choices"][0]["message"]["content"]
                assert "record entry zero as a verified signed delta" in content, "the strong model must patch the probe draft"
                assert calls["eff_generations"] == 1
                assert calls["strong_salvages"] == 1
                assert calls["strong_generations"] == 0, "no from-scratch strong regeneration"
                assert strong_salvage_payloads and HEDGED_PROBE_ANSWER[:60] in "\n".join(
                    str(m.get("content") or "") for m in strong_salvage_payloads[0].get("messages", [])
                ), "the handoff payload must carry the probe draft"
                detail = _latest_detail(client, headers)
                trace = detail.get("decision_trace") or {}
                assert (trace.get("salvage") or {}).get("state") == "accepted_patched"
            finally:
                monkeypatch.setattr(services, "auto_pair_status", original_pair)
                monkeypatch.setattr(services, "decide_auto_route", original_route)
    finally:
        services.get_settings.cache_clear()


BAD_ANSWER = "BAD " + " ".join(f"the draft sentence {index} fails the deterministic verification gate" for index in range(40))
GOOD_ANSWER = "GOOD " + " ".join(f"the corrected sentence {index} satisfies the deterministic verification gate" for index in range(40))


def test_salvage_micro_patch_repairs_a_failing_answer(monkeypatch: Any) -> None:
    """T3: when deterministic repair cannot fix a failing answer, one bounded salvage call
    rewrites it; the result is kept only after full re-verification and the call is booked as
    extra cost."""

    calls = {"generations": 0, "salvages": 0}

    async def provider(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        text = "\n".join(str(m.get("content") or "") for m in payload.get("messages", []) if isinstance(m, dict))
        if "BYTE-DRAFT-BEGIN" in text:
            calls["salvages"] += 1
            return ByteNativeResult(content=f"BYTE-SALVAGE: REWRITE\n{GOOD_ANSWER}", usage={"prompt_tokens": 600, "completion_tokens": 420}, finish_reason="stop")
        calls["generations"] += 1
        return ByteNativeResult(content=BAD_ANSWER, usage={"prompt_tokens": 40, "completion_tokens": 410}, finish_reason="stop")

    from byte_verifier.engine import ByteVerificationResult

    def fake_verify(*, request: Any, claims: Any, output_content: str, intent_class: str, output_contract: str) -> list[Any]:
        passed = not output_content.startswith("BAD")
        return [
            ByteVerificationResult(
                verifier_type="structure",
                claim_id="t3-claim",
                passed=passed,
                score=1.0 if passed else 0.0,
                failures=[] if passed else [{"kind": "structure_invalid", "expected": "GOOD", "actual": "BAD"}],
            )
        ]

    monkeypatch.setattr(services, "native_complete", provider)
    monkeypatch.setattr(services, "_verify_work_claims", fake_verify)
    # The triad value plan disables the work-graph for cold single-shot requests; this test
    # targets the T3 salvage wiring inside the verification block, so neutralize the triad plan.
    monkeypatch.setattr(services, "_apply_triad_plan", lambda optimizations, decision: None)
    _activate_salvage(monkeypatch)
    try:
        with TestClient(create_app()) as client:
            headers, _ = _signup(client)
            alias = f"byte-slv-{uuid4().hex[:8]}"
            _create_alias(client, headers, alias)
            enabled = client.patch("/api/v1/optimizations", headers=headers, json={"section_reuse": True, "work_graph": True, "deterministic_verifier": True})
            assert enabled.status_code == 200
            key = _api_key(client, headers)
            t3_prompt = (
                "Produce the Byte verification gate compliance summary as a json object for review. "
                + " ".join(f"Include the measured gate outcome for compliance area {index} with its evidence linkage." for index in range(14))
            )
            response = client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={"model": alias, "messages": [{"role": "user", "content": t3_prompt}]},
            )
            assert response.status_code == 200
            content = response.json()["choices"][0]["message"]["content"]
            assert content.startswith("GOOD"), "the salvage rewrite must replace the failing answer"
            assert calls["generations"] == 1, "no full retry"
            assert calls["salvages"] == 1
            detail = _latest_detail(client, headers)
            assert str(detail.get("repair_status") or "") == "repaired_salvage"
            assert str(detail.get("verification_status") or "") == "verified"
    finally:
        services.get_settings.cache_clear()


def test_salvage_burst_streams_the_verified_draft(monkeypatch: Any) -> None:
    provider = _SalvageProvider("BYTE-SALVAGE: VALID")
    monkeypatch.setattr(services, "native_complete", provider)
    _activate_salvage(monkeypatch)
    try:
        with TestClient(create_app()) as client:
            headers, _ = _signup(client)
            alias = f"byte-slv-{uuid4().hex[:8]}"
            _create_alias(client, headers, alias)
            key = _api_key(client, headers)
            first = client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={"model": alias, "messages": [{"role": "user", "content": PROMPT_A}]},
            )
            assert first.status_code == 200
            with client.stream(
                "POST",
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={"model": alias, "stream": True, "messages": [{"role": "user", "content": PROMPT_B}]},
            ) as response:
                assert response.status_code == 200
                streamed = "".join(response.iter_text())
            assert "request group 0" in streamed, "the verified draft must stream to the client"
            assert provider.salvage_calls == 1
            assert provider.generation_calls == 1, "the stream must complete without a live generation"
    finally:
        services.get_settings.cache_clear()
