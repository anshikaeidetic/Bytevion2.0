"""C2a — compare-lane evaluation honesty: executed-message judging, measured gating,
direct-aware dominance, and the cross-lane equivalence signal.

The incident: a wrong-document byte answer was branded ``dominant`` with
``accuracy_lift: 1`` because both lanes were judged against the same un-expanded
request (the verifier never saw the attachment), zero-claims prose outscored a
verified answer, and dominance never consulted the direct lane's verdict.
"""

from __future__ import annotations

from byte_api.byte_utils import byte_dominance_status, cross_lane_equivalence
from byte_api.product import CompareRequest, _evaluation_request


# ---------------------------------------------------------------------------
# Direct-aware dominance (byte_dominance_status gains direct_quality_state).
# ---------------------------------------------------------------------------
def test_dominance_capped_when_direct_passed_and_byte_unproven() -> None:
    # Old code: byte "review" + both-axes win -> "partial" already; but byte
    # quality_held was NEVER compared to direct. The new kwarg caps a would-be
    # dominant claim when the direct lane PASSED and byte did not.
    status = byte_dominance_status(-0.001, -500, "review", 100, direct_quality_state="quality_held")
    assert status == "partial"


def test_dominance_regressed_when_byte_fails_and_direct_passes() -> None:
    # The incident shape: byte failed verification (wrong document), direct passed,
    # byte was cheaper AND faster. Old code: "partial". A quality regression against
    # a passing baseline can never be outranked by a cost win.
    status = byte_dominance_status(-0.0008, -9478, "failed_verification", 5240, direct_quality_state="quality_held")
    assert status == "regressed"


def test_dominance_unchanged_when_byte_passes() -> None:
    assert byte_dominance_status(-0.001, -500, "quality_held", 0, direct_quality_state="quality_held") == "dominant"
    assert byte_dominance_status(-0.001, -500, "quality_held", 0, direct_quality_state="failed_verification") == "dominant"


def test_dominance_legacy_callers_unchanged() -> None:
    # No kwarg -> byte-only semantics exactly as before (all existing call sites).
    assert byte_dominance_status(-0.001, -500, "quality_held", 0) == "dominant"
    assert byte_dominance_status(-0.001, -500, "review", 0) == "partial"
    assert byte_dominance_status(0.001, 500, "quality_held", 0) == "regressed"
    assert byte_dominance_status(0.0, 0, "quality_held", 0) == "neutral"


# ---------------------------------------------------------------------------
# Cross-lane equivalence signal.
# ---------------------------------------------------------------------------
def test_equivalence_full_overlap_for_same_anchors() -> None:
    a = "The raise was $2.5M over 1.5 weeks, see https://docs.byte.test/terms."
    b = "Per https://docs.byte.test/terms the $2.5M raise closes in 1.5 weeks."
    result = cross_lane_equivalence(a, b)
    assert result["anchor_overlap"] == 1.0
    assert result["shared"] == result["total"] > 0


def test_equivalence_near_zero_for_divergent_documents() -> None:
    # The incident fingerprint: the byte lane summarized the RESUME ($200K ARR,
    # 9Cr) while direct answered the TERM SHEET ($1.5M raise, $8.5M pre-money).
    resume = "Scaled to $200K ARR with 30 suppliers across 20 factories."
    term_sheet = "Raise of $1,500,000 at $8,500,000 pre-money, $0.50 per share."
    result = cross_lane_equivalence(resume, term_sheet)
    assert result["anchor_overlap"] < 0.35
    assert result["total"] > 0


def test_equivalence_vacuous_for_anchor_free_prose() -> None:
    result = cross_lane_equivalence("Hello there.", "Hi.")
    assert result["anchor_overlap"] == 1.0
    assert result["total"] == 0


# ---------------------------------------------------------------------------
# Executed-message evaluation requests.
# ---------------------------------------------------------------------------
def _payload(**kwargs) -> CompareRequest:
    return CompareRequest(messages=[{"role": "user", "content": "Tell me about this in pointers."}], **kwargs)


def test_evaluation_request_prefers_executed_messages() -> None:
    executed = [
        {"role": "system", "content": "[Attached file: terms.pdf] Raise of $1.5M at $8.5M pre-money."},
        {"role": "user", "content": "Tell me about this in pointers."},
    ]
    request = _evaluation_request(_payload(), byte_side=True, executed_messages=executed)
    joined = "\n".join(str(m.content) for m in request.messages)
    # The verifier must see the EXPANDED document text the lane actually executed --
    # the old code judged against the raw client payload, hiding wrong-document answers.
    assert "$1.5M" in joined and "pre-money" in joined


def test_evaluation_request_falls_back_to_lane_messages() -> None:
    payload = _payload(
        byte_messages=[{"role": "user", "content": "byte lane history"}],
        direct_messages=[{"role": "user", "content": "direct lane history"}],
    )
    byte_request = _evaluation_request(payload, byte_side=True, executed_messages=None)
    direct_request = _evaluation_request(payload, byte_side=False, executed_messages=[])
    assert "byte lane history" in "\n".join(str(m.content) for m in byte_request.messages)
    assert "direct lane history" in "\n".join(str(m.content) for m in direct_request.messages)


def test_evaluation_request_filters_junk_entries() -> None:
    executed = [
        "not a dict",
        {"role": "assistant", "content": "   "},
        {"role": "user", "content": "real content"},
    ]
    request = _evaluation_request(_payload(), byte_side=True, executed_messages=executed)
    joined = "\n".join(str(m.content) for m in request.messages)
    assert "real content" in joined
    assert "not a dict" not in joined


# ---------------------------------------------------------------------------
# C2b — pair-basis reconciliation (the two-clocks fix), replayed on the exact
# incident metrics shape.
# ---------------------------------------------------------------------------
def _incident_panel() -> dict:
    return {
        # Request-time (billing-baseline) derived fields, frozen by _record_chat_metrics:
        "cost_reduction_pct": -4.61,
        "latency_reduction_pct": 0.0,
        "opportunity_state": "blocked",
        "savings_ledger_state": "signed_negative",
        "savings_eligible": False,
        "triad_win": True,
        "triad_state": "won",
        "triad_mode": "context_distill",
        "triad_reason": "certified context distill can reduce provider input",
        "context_distill_tokens_saved": 0,
        "optimization_layers": {"context_distill": "needs_calibration"},
        "attribution": {"active": ["compression", "payload_compiler"]},
        "actual_cost_delta_usd": -0.00084756,
        "actual_latency_delta_ms": -9478,
        "actual_tokens_saved": 5240,
        "triad_evidence": {
            "actual_cost_delta_usd": 0.0000182,
            "actual_latency_delta_ms": 0,
            "actual_tokens_saved": 66,
        },
    }


def _incident_summary() -> dict:
    return {
        "direct_model_alias": "byte-7-deepseek-v4-flash",
        "byte_model_alias": "byte-7-deepseek-v4-flash",
    }


def _reconcile_incident(panel: dict, summary: dict, **overrides) -> dict:

    kwargs = dict(
        byte_metrics=panel,
        compare_summary=summary,
        direct_cost_usd=0.00126084,
        direct_latency_ms=14235,
        byte_savings=0.00084756,
        latency_saved=9478,
        dominance_status="dominant",
        byte_gate_state="quality_held",
        compare_failed=False,
    )
    kwargs.update(overrides)
    return _reconcile_incident_call(kwargs)


def _reconcile_incident_call(kwargs: dict) -> dict:
    from byte_api.product import _reconcile_compare_pair

    return _reconcile_compare_pair(**kwargs)


def test_reconcile_recomputes_pcts_on_pair_basis() -> None:
    panel, summary = _incident_panel(), _incident_summary()
    row = _reconcile_incident(panel, summary)
    # The incident shipped -4.61% beside 67.22% savings and 0% latency beside 9.5s saved.
    assert row["cost_reduction_pct"] == 67.22
    assert row["latency_reduction_pct"] == 66.58
    assert panel["cost_reduction_pct"] == 67.22
    assert summary["savings_pct"] == 67.22
    # The request-time values survive, basis-labelled.
    assert panel["self_baseline_cost_reduction_pct"] == -4.61
    assert panel["self_baseline_latency_reduction_pct"] == 0.0
    assert summary["basis"] == "pair"


def test_reconcile_refreshes_opportunity_eligibility_and_ledger() -> None:
    panel, summary = _incident_panel(), _incident_summary()
    row = _reconcile_incident(panel, summary)
    # blocked/ineligible/signed_negative on a winning pair were request-time staleness.
    assert row["opportunity_state"] == "won"
    assert panel["savings_eligible"] is True
    assert row["savings_ledger_state"] == "signed_win"
    assert panel["self_baseline_savings_ledger_state"] == "signed_negative"


def test_reconcile_rebadges_unexecuted_triad_layer() -> None:
    panel, summary = _incident_panel(), _incident_summary()
    row = _reconcile_incident(panel, summary)
    # triad "won" on context_distill while that layer was skipped/needs_calibration:
    # the honest mode is the pair-dominance promotion itself.
    assert panel["triad_mode"] == "compare_dominance"
    assert panel["triad_reason"] == "pair dominance vs direct lane"
    assert row["triad_mode"] == "compare_dominance"


def test_reconcile_keeps_triad_mode_when_layer_measured() -> None:
    panel, summary = _incident_panel(), _incident_summary()
    panel["context_distill_tokens_saved"] = 362
    panel["optimization_layers"] = {"context_distill": "active"}
    _reconcile_incident(panel, summary)
    assert panel["triad_mode"] == "context_distill"


def test_reconcile_refreshes_triad_evidence_actuals() -> None:
    panel, summary = _incident_panel(), _incident_summary()
    row = _reconcile_incident(panel, summary)
    evidence = row["triad_evidence"]
    # The third stale basis (+0.0000182 against a -0.00084756 pair delta) dies here.
    assert evidence["actual_cost_delta_usd"] == -0.00084756
    assert evidence["actual_latency_delta_ms"] == -9478
    assert evidence["self_baseline_actual_cost_delta_usd"] == 0.0000182
    assert evidence["basis"] == "pair"


def test_reconcile_scrubs_summary_aliases() -> None:
    panel, summary = _incident_panel(), _incident_summary()
    _reconcile_incident(panel, summary)
    # One visible-ref policy: the raw provider-named alias must not leak through the
    # compare summary when the /requests surface scrubs it.
    assert summary["direct_model_alias"] == "Byte Model"
    assert summary["byte_model_alias"] == "Byte Model"


def test_reconcile_failed_pair_is_inert() -> None:
    panel, summary = _incident_panel(), _incident_summary()
    row = _reconcile_incident(
        panel,
        summary,
        byte_savings=0.0,
        latency_saved=0,
        dominance_status="failed",
        byte_gate_state="not_measured",
        compare_failed=True,
    )
    assert row["opportunity_state"] == "blocked"
    assert row["savings_ledger_state"] == "failed"
    assert panel["savings_eligible"] is False


# ---------------------------------------------------------------------------
# C2c — divergence guard + certificate scoping.
# ---------------------------------------------------------------------------
def test_divergence_flags_missing_document() -> None:
    from byte_api.product import _compare_divergence

    # The incident: the direct lane delivered the term sheet; the byte lane never did.
    result = _compare_divergence(
        byte_attachments=[{"id": "resume", "full_tokens": 2000, "delivered_tokens": 400}],
        direct_attachments=[
            {"id": "resume", "full_tokens": 2000, "delivered_tokens": 2000},
            {"id": "term-sheet", "full_tokens": 4400, "delivered_tokens": 4400},
        ],
        content_equivalence={"anchor_overlap": 0.05, "shared": 1, "total": 20},
    )
    assert result["content_divergence_risk"] is True
    assert result["content_reduced_tokens"] == 1600


def test_divergence_flags_low_overlap_with_thin_delivery() -> None:
    from byte_api.product import _compare_divergence

    result = _compare_divergence(
        byte_attachments=[{"id": "doc", "full_tokens": 5000, "delivered_tokens": 300}],
        direct_attachments=[{"id": "doc", "full_tokens": 5000, "delivered_tokens": 5000}],
        content_equivalence={"anchor_overlap": 0.1, "shared": 2, "total": 20},
    )
    assert result["content_divergence_risk"] is True


def test_divergence_clear_for_equivalent_lanes() -> None:
    from byte_api.product import _compare_divergence

    # A legitimate optimization: byte delivered a distilled-but-sufficient version and
    # the answers share their anchors -- token savings stay creditable.
    result = _compare_divergence(
        byte_attachments=[{"id": "doc", "full_tokens": 5000, "delivered_tokens": 3200}],
        direct_attachments=[{"id": "doc", "full_tokens": 5000, "delivered_tokens": 5000}],
        content_equivalence={"anchor_overlap": 0.9, "shared": 18, "total": 20},
    )
    assert result["content_divergence_risk"] is False


def test_divergence_never_fires_without_attachments() -> None:
    from byte_api.product import _compare_divergence

    result = _compare_divergence(
        byte_attachments=[],
        direct_attachments=[],
        content_equivalence={"anchor_overlap": 0.0, "shared": 0, "total": 12},
    )
    assert result["content_divergence_risk"] is False


def test_reconcile_divergence_blocks_the_ledger() -> None:
    panel, summary = _incident_panel(), _incident_summary()
    row = _reconcile_incident(panel, summary, divergence_blocked=True, byte_savings=0.0, dominance_status="neutral")
    assert row["savings_ledger_state"] == "divergence_blocked"
    assert panel["savings_eligible"] is False


def test_certificate_fallback_requires_a_scoped_win() -> None:
    import asyncio
    from uuid import uuid4

    import byte_api.services as svc
    from byte_api.db import SessionLocal, init_db
    from byte_api.models import ByteTriadLedger, Organization

    async def go() -> None:
        await init_db()
        async with SessionLocal() as session:
            org = Organization(name=f"Cert {uuid4().hex[:8]}", slug=f"cert-{uuid4().hex[:8]}")
            session.add(org)
            await session.flush()
            alias, surface = f"byte-cert-{uuid4().hex[:6]}", "byte"
            # Five unscoped wins (older, DIFFERENT content) that previously certified
            # context_distill for ANY new document via the thin-slice fallback (B14).
            for _ in range(5):
                session.add(ByteTriadLedger(
                    org_id=org.id, alias=alias, surface=surface, triad_mode="context_distill",
                    triad_state="won", triad_win=True, work_class_hash="other-work",
                    actual_cost_delta_usd=-0.01, actual_latency_delta_ms=-50, actual_tokens_saved=120,
                    accuracy_state="verified",
                ))
            await session.commit()
            fresh = await svc._triad_certificates(session, org.id, alias, surface, work_class_hash="fresh-doc-hash")
            cert = fresh["context_distill"]
            # Cross-content certification dies: zero same-work wins -> not certified,
            # and the evidence scope is labelled.
            assert cert.certified is False
            assert cert.certificate_scope == "alias_fallback"
            # One win INSIDE the work class re-arms the fallback.
            session.add(ByteTriadLedger(
                org_id=org.id, alias=alias, surface=surface, triad_mode="context_distill",
                triad_state="won", triad_win=True, work_class_hash="fresh-doc-hash",
                actual_cost_delta_usd=-0.01, actual_latency_delta_ms=-50, actual_tokens_saved=120,
                accuracy_state="verified",
            ))
            await session.commit()
            rearmed = await svc._triad_certificates(session, org.id, alias, surface, work_class_hash="fresh-doc-hash")
            assert rearmed["context_distill"].certified is True
            assert rearmed["context_distill"].certificate_scope == "alias_fallback"

    asyncio.run(go())
