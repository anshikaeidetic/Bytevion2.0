from __future__ import annotations

import os
from pathlib import Path

from byte_router import (
    calibrate_threshold,
    evaluate_samples,
    make_decision,
    parse_router_selector,
    router_runtime_status,
    scan_brand,
    score_prompt,
)
from byte_router import engine as router_engine


def test_selector_and_decision() -> None:
    assert parse_router_selector("byte-router/runtime-default") == "runtime-default"
    decision = make_decision(
        profile_slug="runtime-default",
        router_kind="byte_classifier",
        efficient_alias="byte-efficient",
        strong_alias="byte-precision",
        threshold=0.4,
        prompt="Audit a multi-step architecture workflow with latency targets.",
    )
    assert decision.selected_alias == "byte-precision"
    assert 0 <= decision.decision_score <= 1


def test_calibration_and_evaluation_metrics() -> None:
    samples = ["Short status.", "Design a benchmark workflow.", "Prove the routing threshold behavior with tests."]
    result = calibrate_threshold(samples, "byte_matrix", 0.5)
    assert result["sample_count"] == 3
    assert 0 <= result["threshold"] <= 1
    metrics = evaluate_samples(samples, "byte_matrix", result["threshold"])
    assert metrics["sample_count"] == 3
    assert 0 <= metrics["apgr"] <= 1
    assert metrics["chart"]
    assert 0 <= score_prompt("byte_reason", samples[-1]) <= 1


def test_runtime_adapter_can_select_byte_alias(monkeypatch) -> None:
    class FakeController:
        def route(self, prompt: str, router: str, threshold: float) -> str:
            return "byte-precision" if "hard" in prompt else "byte-efficient"

    monkeypatch.setenv("BYTE_ROUTER_RUNTIME_MODE", "on")
    monkeypatch.setattr(router_engine, "_runtime_controller", lambda *_args: FakeController())
    decision = make_decision(
        profile_slug="runtime-default",
        router_kind="byte_matrix",
        efficient_alias="byte-efficient",
        strong_alias="byte-precision",
        threshold=0.99,
        prompt="hard workflow",
    )
    assert decision.selected_alias == "byte-precision"
    assert decision.selected_lane == "precision"


def test_runtime_status_reports_missing_runtime(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("BYTE_ROUTER_RUNTIME_MODE", "on")
    monkeypatch.setenv("BYTE_ROUTER_SOURCE_DIR", str(tmp_path / "byte-router-source"))
    status = router_runtime_status()
    assert status["status"] in {"ready", "not_installed"}
    assert status["configured"] is (status["status"] == "ready")


def test_brand_scan_allows_legal_notice_only(tmp_path: Path) -> None:
    os.environ["BYTE_BRAND_DENYLIST"] = "private-denied-term"
    legal = tmp_path / "docs" / "legal"
    legal.mkdir(parents=True)
    denied = "private-denied-term"
    (legal / "THIRD_PARTY_NOTICES.md").write_text(denied, encoding="utf-8")
    (tmp_path / "README.md").write_text("Byte product surface", encoding="utf-8")
    assert scan_brand(tmp_path)["ok"] is True

    (tmp_path / "product.txt").write_text(denied, encoding="utf-8")
    failed = scan_brand(tmp_path)
    assert failed["ok"] is False
    assert failed["findings"][0]["path"] == "product.txt"
    os.environ.pop("BYTE_BRAND_DENYLIST", None)


def test_brand_scan_blocks_default_external_terms(tmp_path: Path) -> None:
    denied = "Chat" + "G" + "PT"
    (tmp_path / "product.txt").write_text(denied, encoding="utf-8")
    failed = scan_brand(tmp_path)
    assert failed["ok"] is False
    assert failed["findings"][0]["term"].lower() == denied.lower()


def test_brand_scan_ignores_pytest_scratch_directory(tmp_path: Path) -> None:
    scratch = tmp_path / ".pytest-tmp"
    scratch.mkdir()
    (scratch / "provider-output.txt").write_text("Chat" + "G" + "PT", encoding="utf-8")

    assert scan_brand(tmp_path)["ok"] is True
