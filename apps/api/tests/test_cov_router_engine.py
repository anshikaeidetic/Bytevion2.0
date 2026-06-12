from __future__ import annotations

import json

import byte_router.engine as engine
import pytest

# --- token / hash helpers -------------------------------------------------


def test_approx_tokens_empty_and_nonempty() -> None:
    assert engine._approx_tokens("") == 0
    assert engine._approx_tokens("abcd") == 1
    assert engine._approx_tokens("a" * 8) == 2


def test_prompt_hash_length_and_determinism() -> None:
    assert len(engine._prompt_hash("hello")) == 16
    assert engine._prompt_hash("hello", length=8) == engine._prompt_hash("hello")[:8]


# --- selector parsing -----------------------------------------------------


def test_is_router_selector() -> None:
    assert engine.is_router_selector("byte-router/x") is True
    assert engine.is_router_selector("openai/gpt") is False


def test_parse_router_selector_valid() -> None:
    assert engine.parse_router_selector("byte-router/runtime-default") == "runtime-default"


def test_parse_router_selector_not_selector() -> None:
    with pytest.raises(ValueError, match="BYTE_ROUTER_SELECTOR_REQUIRED"):
        engine.parse_router_selector("not-a-router")


def test_parse_router_selector_empty_profile() -> None:
    with pytest.raises(ValueError, match="BYTE_ROUTER_PROFILE_REQUIRED"):
        engine.parse_router_selector("byte-router/   ")


def test_parse_router_selector_invalid_profile() -> None:
    with pytest.raises(ValueError, match="BYTE_ROUTER_PROFILE_INVALID"):
        engine.parse_router_selector("byte-router/Bad Slug!")


# --- normalize_kind -------------------------------------------------------


def test_normalize_kind_valid() -> None:
    assert engine.normalize_kind("byte_matrix") == "byte_matrix"


def test_normalize_kind_invalid() -> None:
    with pytest.raises(ValueError, match="BYTE_ROUTER_KIND_INVALID"):
        engine.normalize_kind("nope")


# --- _artifact_config -----------------------------------------------------


def test_artifact_config_dict_passthrough() -> None:
    cfg = {"anchors": ["a"]}
    assert engine._artifact_config(cfg) is cfg


def test_artifact_config_none_and_empty() -> None:
    assert engine._artifact_config(None) == {}
    assert engine._artifact_config("") == {}


def test_artifact_config_valid_json() -> None:
    assert engine._artifact_config('{"k": 1}') == {"k": 1}


def test_artifact_config_invalid_json() -> None:
    assert engine._artifact_config("{not json") == {}


def test_artifact_config_json_non_dict() -> None:
    assert engine._artifact_config("[1, 2, 3]") == {}


# --- runtime helpers ------------------------------------------------------


def test_runtime_mode_default(monkeypatch) -> None:
    monkeypatch.delenv("BYTE_ROUTER_RUNTIME_MODE", raising=False)
    assert engine._runtime_mode() == "auto"


def test_runtime_enabled_toggle(monkeypatch) -> None:
    monkeypatch.setenv("BYTE_ROUTER_RUNTIME_MODE", "off")
    assert engine._runtime_enabled() is False
    monkeypatch.setenv("BYTE_ROUTER_RUNTIME_MODE", "on")
    assert engine._runtime_enabled() is True


def test_runtime_module_name_decodes() -> None:
    assert engine._runtime_module_name() == "routellm.controller"


def test_runtime_router_kind_map() -> None:
    assert engine._runtime_router_kind("byte_matrix") == "mf"
    assert engine._runtime_router_kind("byte_random") is None


def test_install_runtime_source_inserts_path(monkeypatch, tmp_path) -> None:
    src = tmp_path / "byte-router-source"
    src.mkdir()
    monkeypatch.setenv("BYTE_ROUTER_SOURCE_DIR", str(src))
    saved = list(engine.sys.path)
    try:
        engine._install_runtime_source()
        assert str(src.resolve()) in engine.sys.path
        # second call is a no-op (already present)
        engine._install_runtime_source()
    finally:
        engine.sys.path[:] = saved


def test_router_runtime_status_disabled(monkeypatch) -> None:
    monkeypatch.setenv("BYTE_ROUTER_RUNTIME_MODE", "off")
    status = engine.router_runtime_status()
    assert status["status"] == "disabled"
    assert status["configured"] is False


def test_router_runtime_status_not_installed(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("BYTE_ROUTER_RUNTIME_MODE", "on")
    monkeypatch.setenv("BYTE_ROUTER_SOURCE_DIR", str(tmp_path / "missing"))
    monkeypatch.setattr(
        engine.importlib,
        "import_module",
        lambda *_a, **_k: (_ for _ in ()).throw(ImportError("nope")),
    )
    status = engine.router_runtime_status()
    assert status["status"] == "not_installed"
    assert status["configured"] is False


def test_router_runtime_status_ready(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("BYTE_ROUTER_RUNTIME_MODE", "on")
    monkeypatch.setenv("BYTE_ROUTER_SOURCE_DIR", str(tmp_path))
    monkeypatch.setattr(engine.importlib, "import_module", lambda *_a, **_k: object())
    status = engine.router_runtime_status()
    assert status["status"] == "ready"
    assert status["configured"] is True
    assert status["source_ready"] is True


# --- _runtime_controller --------------------------------------------------


def _patch_controller(monkeypatch, recorder: dict) -> None:
    class FakeController:
        def __init__(self, **kwargs) -> None:
            recorder.update(kwargs)

        def route(self, prompt, router, threshold):
            return "byte-strong" if "hard" in prompt else "byte-weak"

    fake_module = type("M", (), {"Controller": FakeController})
    monkeypatch.setattr(engine.importlib, "import_module", lambda *_a, **_k: fake_module)


def test_runtime_controller_builds_with_runtime_config(monkeypatch) -> None:
    engine._runtime_controller.cache_clear()
    recorder: dict = {}
    _patch_controller(monkeypatch, recorder)
    cfg = json.dumps({"byte_runtime_config": {"weak_threshold": 0.3}})
    controller = engine._runtime_controller("byte_matrix", "weak", "strong", cfg)
    assert controller is not None
    assert recorder["routers"] == ["mf"]
    assert recorder["strong_model"] == "strong"
    assert recorder["config"] == {"weak_threshold": 0.3}
    engine._runtime_controller.cache_clear()


def test_runtime_controller_non_dict_runtime_config(monkeypatch) -> None:
    engine._runtime_controller.cache_clear()
    recorder: dict = {}
    _patch_controller(monkeypatch, recorder)
    cfg = json.dumps({"byte_runtime_config": "not-a-dict"})
    engine._runtime_controller("byte_rank", "weak", "strong", cfg)
    assert recorder["config"] == {}
    engine._runtime_controller.cache_clear()


def test_runtime_controller_unsupported_kind(monkeypatch) -> None:
    engine._runtime_controller.cache_clear()
    recorder: dict = {}
    _patch_controller(monkeypatch, recorder)
    with pytest.raises(RuntimeError, match="BYTE_ROUTER_RUNTIME_KIND_UNSUPPORTED"):
        engine._runtime_controller("byte_random", "weak", "strong", "{}")
    engine._runtime_controller.cache_clear()


# --- _runtime_selected_alias ----------------------------------------------


def test_runtime_selected_alias_disabled(monkeypatch) -> None:
    monkeypatch.setenv("BYTE_ROUTER_RUNTIME_MODE", "off")
    result = engine._runtime_selected_alias(
        router_kind="byte_matrix",
        efficient_alias="weak",
        strong_alias="strong",
        threshold=0.5,
        prompt="hello",
        artifact_config=None,
    )
    assert result is None


def test_runtime_selected_alias_unsupported_kind(monkeypatch) -> None:
    monkeypatch.setenv("BYTE_ROUTER_RUNTIME_MODE", "on")
    result = engine._runtime_selected_alias(
        router_kind="byte_random",
        efficient_alias="weak",
        strong_alias="strong",
        threshold=0.5,
        prompt="hello",
        artifact_config=None,
    )
    assert result is None


def test_runtime_selected_alias_returns_known(monkeypatch) -> None:
    monkeypatch.setenv("BYTE_ROUTER_RUNTIME_MODE", "on")
    engine._runtime_controller.cache_clear()
    _patch_controller(monkeypatch, {})
    result = engine._runtime_selected_alias(
        router_kind="byte_matrix",
        efficient_alias="byte-weak",
        strong_alias="byte-strong",
        threshold=0.5,
        prompt="this is hard",
        artifact_config={"a": 1},
    )
    assert result == "byte-strong"
    engine._runtime_controller.cache_clear()


def test_runtime_selected_alias_unknown_value(monkeypatch) -> None:
    monkeypatch.setenv("BYTE_ROUTER_RUNTIME_MODE", "on")
    engine._runtime_controller.cache_clear()

    class WeirdController:
        def route(self, *_a):
            return "some-other-model"

    monkeypatch.setattr(engine, "_runtime_controller", lambda *_a, **_k: WeirdController())
    result = engine._runtime_selected_alias(
        router_kind="byte_matrix",
        efficient_alias="byte-weak",
        strong_alias="byte-strong",
        threshold=0.5,
        prompt="anything",
        artifact_config=None,
    )
    assert result is None


def test_runtime_selected_alias_exception(monkeypatch) -> None:
    monkeypatch.setenv("BYTE_ROUTER_RUNTIME_MODE", "on")

    def boom(*_a, **_k):
        raise RuntimeError("controller failure")

    monkeypatch.setattr(engine, "_runtime_controller", boom)
    result = engine._runtime_selected_alias(
        router_kind="byte_matrix",
        efficient_alias="byte-weak",
        strong_alias="byte-strong",
        threshold=0.5,
        prompt="anything",
        artifact_config=None,
    )
    assert result is None


# --- scoring functions ----------------------------------------------------


def test_score_matrix_all_structure_branches() -> None:
    # Includes code fence, braces, brackets, dollar, equals, >=3 digits,
    # >=2 non-ascii chars, >=2 question marks.
    prompt = "```\nx = {a: [1]} $ 123 ?? café ñ\n```"
    score = engine._score_matrix(prompt)
    assert 0.0 <= score <= 1.0


def test_score_matrix_plain_text() -> None:
    assert 0.0 <= engine._score_matrix("just plain words here") <= 1.0


def test_score_rank_default_anchors() -> None:
    score = engine._score_rank("architecture latency optimization reliability", {})
    assert score > 0.22


def test_score_rank_custom_anchors_and_empty_anchor() -> None:
    cfg = {"anchors": ["", "alpha beta gamma"]}
    score = engine._score_rank("alpha beta delta", cfg)
    assert 0.0 <= score <= 1.0


def test_score_rank_anchors_not_list_falls_back() -> None:
    score = engine._score_rank("policy security audit compliance", {"anchors": "nope"})
    assert score > 0.0


def test_score_classifier_signal_word_and_unicode() -> None:
    prompt = "prove the theorem with eigenvalue gradient tensor and ∂ ∇ ∑ notation"
    score = engine._score_classifier(prompt)
    assert score > 0.5


def test_score_classifier_latex_branch() -> None:
    prompt = "compute the integral using \\frac and \\int and \\sum expressions"
    score = engine._score_classifier(prompt)
    assert 0.0 <= score <= 1.0


def test_score_classifier_low() -> None:
    assert 0.0 <= engine._score_classifier("hello there friend") <= 1.0


def test_score_reason_full_branches() -> None:
    prompt = (
        "Why does this fail?\n"
        "Explain the tradeoff and edge case.\n"
        "Walk the pipeline step by step. How? Workflow schema system.\n"
    )
    score = engine._score_reason(prompt)
    assert score > 0.2


def test_score_reason_minimal() -> None:
    assert 0.0 <= engine._score_reason("ok") <= 1.0


def test_score_random_deterministic() -> None:
    a = engine._score_random("abc")
    b = engine._score_random("abc")
    assert a == b
    assert 0.0 <= a <= 1.0


# --- score_prompt dispatch ------------------------------------------------


@pytest.mark.parametrize(
    "kind",
    ["byte_matrix", "byte_rank", "byte_classifier", "byte_reason", "byte_random"],
)
def test_score_prompt_dispatch(kind: str) -> None:
    val = engine.score_prompt(kind, "Design and prove an architecture benchmark workflow.")
    assert 0.0 <= val <= 1.0


def test_score_prompt_with_json_config() -> None:
    val = engine.score_prompt("byte_rank", "alpha beta", '{"anchors": ["alpha beta"]}')
    assert 0.0 <= val <= 1.0


# --- make_decision --------------------------------------------------------


def test_make_decision_score_based_strong(monkeypatch) -> None:
    monkeypatch.setenv("BYTE_ROUTER_RUNTIME_MODE", "off")
    decision = engine.make_decision(
        profile_slug="p",
        router_kind="byte_classifier",
        efficient_alias="weak",
        strong_alias="strong",
        threshold=0.0,
        prompt="Audit a multi-step architecture workflow with latency targets.",
    )
    assert decision.selected_alias == "strong"
    assert decision.selected_lane == "precision"
    assert decision.router_label == "Byte Classifier"
    dumped = decision.model_dump()
    assert dumped["profile_slug"] == "p"
    assert dumped["prompt_tokens"] >= 1


def test_make_decision_score_based_efficient(monkeypatch) -> None:
    monkeypatch.setenv("BYTE_ROUTER_RUNTIME_MODE", "off")
    decision = engine.make_decision(
        profile_slug="p",
        router_kind="byte_matrix",
        efficient_alias="weak",
        strong_alias="strong",
        threshold=1.0,
        prompt="hi",
    )
    assert decision.selected_alias == "weak"
    assert decision.selected_lane == "efficiency"


def test_make_decision_runtime_overrides(monkeypatch) -> None:
    monkeypatch.setenv("BYTE_ROUTER_RUNTIME_MODE", "on")
    monkeypatch.setattr(engine, "_runtime_selected_alias", lambda **_k: "strong")
    decision = engine.make_decision(
        profile_slug="p",
        router_kind="byte_matrix",
        efficient_alias="weak",
        strong_alias="strong",
        threshold=0.99,
        prompt="x",
    )
    assert decision.selected_alias == "strong"
    assert decision.selected_lane == "precision"


# --- calibrate_threshold --------------------------------------------------


def test_calibrate_threshold_requires_samples() -> None:
    with pytest.raises(ValueError, match="BYTE_CALIBRATION_REQUIRES_SAMPLES"):
        engine.calibrate_threshold([], "byte_matrix", 0.5)


def test_calibrate_threshold_target_zero() -> None:
    result = engine.calibrate_threshold(["a", "b"], "byte_matrix", 0.0)
    assert result["threshold"] == 1.0


def test_calibrate_threshold_target_full() -> None:
    result = engine.calibrate_threshold(["a", "b"], "byte_matrix", 1.0)
    assert result["threshold"] == 0.0


def test_calibrate_threshold_mid_target() -> None:
    samples = ["short", "Design a benchmark workflow", "Prove the theorem rigorously"]
    result = engine.calibrate_threshold(samples, "byte_classifier", 0.5)
    assert result["sample_count"] == 3
    assert 0.0 <= result["threshold"] <= 1.0
    assert "avg_score" in result


# --- evaluate_samples -----------------------------------------------------


def test_evaluate_samples_requires_samples() -> None:
    with pytest.raises(ValueError, match="BYTE_EVALUATION_REQUIRES_SAMPLES"):
        engine.evaluate_samples([], "byte_matrix", 0.5)


def test_evaluate_samples_full_metrics() -> None:
    samples = [
        "short status",
        "Design a benchmark workflow with latency targets",
        "Prove and derive the routing theorem with eigenvalue analysis",
    ]
    metrics = engine.evaluate_samples(samples, "byte_classifier", 0.5)
    for key in ("pgr", "apgr", "cpt_50", "cpt_80", "quality_index", "chart"):
        assert key in metrics
    assert len(metrics["chart"]) == 11
    assert metrics["sample_count"] == 3
    # Synthesized curve, not measured outcomes: every persisted row must carry the basis.
    assert metrics["quality_basis"] == "simulated_heuristic"


# --- helper internals -----------------------------------------------------


def test_quality_for_both_branches() -> None:
    above = engine._quality_for(0.9, 0.5)
    below = engine._quality_for(0.1, 0.5)
    assert above > below


def test_clamp_bounds() -> None:
    assert engine._clamp(-1.0) == 0.0
    assert engine._clamp(2.0) == 1.0
    assert engine._clamp(0.5) == 0.5
