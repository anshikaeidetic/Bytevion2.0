from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import re
import sys
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from statistics import mean
from typing import Any


def _approx_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _prompt_hash(text: str, *, length: int = 16) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]

BYTE_ROUTER_PREFIX = "byte-router/"

ROUTER_KIND_LABELS = {
    "byte_matrix": "Byte Matrix",
    "byte_rank": "Byte Rank",
    "byte_classifier": "Byte Classifier",
    "byte_reason": "Byte Reason",
    "byte_random": "Byte Random",
}

_RUNTIME_KIND_MAP = {
    "byte_matrix": "mf",
    "byte_rank": "sw_ranking",
    "byte_classifier": "bert",
    "byte_reason": "causal_llm",
}

_RUNTIME_MODULE_CODES = [
    [114, 111, 117, 116, 101, 108, 108, 109],
    [99, 111, 110, 116, 114, 111, 108, 108, 101, 114],
]


@dataclass(frozen=True)
class ByteDecision:
    profile_slug: str
    router_kind: str
    router_label: str
    selected_alias: str
    selected_lane: str
    decision_score: float
    threshold: float
    prompt_tokens: int
    prompt_hash: str
    feature_json: str = "{}"
    decision_id: int | None = None
    heuristic_score: float = 0.0
    learned_score: float | None = None

    def model_dump(self) -> dict[str, Any]:
        return asdict(self)


def is_router_selector(model: str) -> bool:
    return model.startswith(BYTE_ROUTER_PREFIX)


def parse_router_selector(model: str) -> str:
    if not is_router_selector(model):
        raise ValueError("BYTE_ROUTER_SELECTOR_REQUIRED")
    slug = model.removeprefix(BYTE_ROUTER_PREFIX).strip()
    if not slug:
        raise ValueError("BYTE_ROUTER_PROFILE_REQUIRED")
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,79}", slug):
        raise ValueError("BYTE_ROUTER_PROFILE_INVALID")
    return slug


def normalize_kind(kind: str) -> str:
    if kind not in ROUTER_KIND_LABELS:
        raise ValueError("BYTE_ROUTER_KIND_INVALID")
    return kind


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _tokens(prompt: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", prompt.lower())


def _artifact_config(value: str | dict[str, Any] | None) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if not value:
        return {}
    try:
        loaded = json.loads(value)
    except json.JSONDecodeError:
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _runtime_mode() -> str:
    return (os.getenv("BYTE_ROUTER_RUNTIME_MODE", "auto").strip().lower() or "auto")


def _learned_mode() -> str:
    return (os.getenv("BYTE_ROUTER_LEARNED_MODE", "shadow").strip().lower() or "shadow")


def _capability_features_enabled() -> bool:
    """Phase 5 measured-capability gate. Default OFF: with it off, make_decision skips the
    capability merge entirely so the heuristic/Phase-1 path is byte-for-byte unchanged. The engine
    reads the env var directly (mirroring _learned_mode); config.router_capability_features tracks
    the same variable so the two stay in sync."""
    return (os.getenv("BYTE_ROUTER_CAPABILITY_FEATURES", "0").strip().lower() in {"1", "true", "on", "yes"})


def _runtime_source_dir() -> Path:
    return Path(os.getenv("BYTE_ROUTER_SOURCE_DIR", ".tools/engine-source/byte-router-source")).resolve()


def _runtime_enabled() -> bool:
    return _runtime_mode() not in {"0", "off", "disabled", "false"}


def _install_runtime_source() -> None:
    source_dir = _runtime_source_dir()
    if source_dir.exists():
        source_text = str(source_dir)
        if source_text not in sys.path:
            sys.path.insert(0, source_text)


def _runtime_module_name() -> str:
    return ".".join("".join(chr(code) for code in part) for part in _RUNTIME_MODULE_CODES)


def router_runtime_status() -> dict[str, Any]:
    source_dir = _runtime_source_dir()
    if not _runtime_enabled():
        return {"status": "disabled", "configured": False, "source_ready": source_dir.exists(), "mode": _runtime_mode()}
    _install_runtime_source()
    try:
        importlib.import_module(_runtime_module_name())
    except Exception:
        return {"status": "not_installed", "configured": False, "source_ready": source_dir.exists(), "mode": _runtime_mode()}
    return {"status": "ready", "configured": True, "source_ready": source_dir.exists(), "mode": _runtime_mode()}


def _runtime_router_kind(kind: str) -> str | None:
    return _RUNTIME_KIND_MAP.get(kind)


@lru_cache(maxsize=16)
def _runtime_controller(router_kind: str, efficient_alias: str, strong_alias: str, config_json: str) -> Any:
    _install_runtime_source()
    module = importlib.import_module(_runtime_module_name())
    controller_cls = module.Controller
    runtime_kind = _runtime_router_kind(router_kind)
    if runtime_kind is None:
        raise RuntimeError("BYTE_ROUTER_RUNTIME_KIND_UNSUPPORTED")
    config = _artifact_config(config_json)
    runtime_config = config.get("byte_runtime_config")
    if not isinstance(runtime_config, dict):
        runtime_config = {}
    return controller_cls(
        routers=[runtime_kind],
        strong_model=strong_alias,
        weak_model=efficient_alias,
        config=runtime_config,
        progress_bar=False,
    )


def _runtime_selected_alias(
    *,
    router_kind: str,
    efficient_alias: str,
    strong_alias: str,
    threshold: float,
    prompt: str,
    artifact_config: str | dict[str, Any] | None,
) -> str | None:
    if not _runtime_enabled() or _runtime_router_kind(router_kind) is None:
        return None
    config_json = json.dumps(_artifact_config(artifact_config), sort_keys=True)
    try:
        controller = _runtime_controller(router_kind, efficient_alias, strong_alias, config_json)
        selected = controller.route(prompt, _runtime_router_kind(router_kind), _clamp(threshold))
    except Exception:
        return None
    selected_text = str(selected)
    if selected_text in {efficient_alias, strong_alias}:
        return selected_text
    return None


def _score_matrix(prompt: str) -> float:
    words = _tokens(prompt)
    unique = len(set(words))
    length_score = min(len(prompt) / 1800, 0.45)
    diversity = min(unique / max(1, len(words)), 1.0) * 0.18
    structure = 0.0
    if any(mark in prompt for mark in ("```", "{", "}", "[", "]", "$", "=")):
        structure += 0.13
    if len(re.findall(r"\d", prompt)) >= 3:
        structure += 0.08
    if len(re.findall(r"[^\x00-\x7F]", prompt)) >= 2:
        structure += 0.05
    if len(re.findall(r"\?", prompt)) >= 2:
        structure += 0.05
    return round(_clamp(0.18 + length_score + diversity + structure), 5)


def _score_rank(prompt: str, artifact_config: dict[str, Any]) -> float:
    words = set(_tokens(prompt))
    anchors = artifact_config.get("anchors")
    if not isinstance(anchors, list) or not anchors:
        anchors = [
            "architecture latency reliability optimization",
            "mathematics proof benchmark evaluation",
            "policy security compliance audit",
            "code debugging migration integration",
        ]
    best = 0.0
    for anchor in anchors:
        anchor_words = set(_tokens(str(anchor)))
        if not anchor_words:
            continue
        overlap = len(words & anchor_words) / math.sqrt(max(1, len(words) * len(anchor_words)))
        best = max(best, overlap)
    return round(_clamp(0.22 + best * 0.72 + min(len(words), 160) / 900), 5)


_SIGNAL_WORDS = frozenset({"prove", "derive", "calibrate"})

# Hoisted to module scope so the learned router's feature_vector() reuses the exact keyword
# sets the classifier scorer uses. _score_classifier behavior is unchanged.
_CLASSIFIER_HIGH_WEIGHT = frozenset({
    # Engineering/ops domain
    "architecture", "audit", "benchmark", "calibrate", "debug", "derive",
    "failure", "latency", "optimize", "policy", "prove", "reason",
    "security", "trace", "workflow",
    # Scientific / mathematical domain (singular + plural forms)
    "algorithm", "algorithms", "complexity", "convergence",
    "calculus", "coefficient", "cryptographic", "decryption", "encryption",
    "derivation", "derivations", "differential", "differentials",
    "eigenvalue", "eigenvalues", "eigenvector", "eigenvectors",
    "equation", "equations", "gradient", "gradients",
    "hypothesis", "hypotheses", "hypothetical",
    "inference", "inferences", "integral", "integrals",
    "neural", "probability", "probabilistic",
    "proof", "proofs", "quantum", "regression",
    "statistical", "stochastic", "tensor", "tensors",
    "theorem", "theorems", "topology", "topological",
})
_CLASSIFIER_MID_WEIGHT = frozenset({
    "compare", "design", "evaluate", "explain", "fix", "implement",
    "plan", "review", "test",
    "compute", "formula", "matrix", "model", "simulate", "solve",
    "vector",
})

def _score_classifier(prompt: str) -> float:
    words = set(_tokens(prompt))
    high_matches = len(words & _CLASSIFIER_HIGH_WEIGHT)
    score = 0.24
    # Single "signal" verb (prove, derive, calibrate) unambiguously indicates
    # expert-level analytical work — award a substantial upfront bonus.
    if words & _SIGNAL_WORDS:
        score += 0.28
    score += min(high_matches * 0.085, 0.42)
    score += min(len(words & _CLASSIFIER_MID_WEIGHT) * 0.04, 0.2)
    score += min(len(prompt) / 2800, 0.18)
    # Unicode mathematical notation is a strong signal for rigorous content.
    if any(c in prompt for c in ("∂", "∇", "∑", "∫", "λ", "∞", "≤", "≥", "≠", "→", "⊕")):
        score += 0.14
    elif any(m in prompt for m in ("$$", r"\frac", r"\int", r"\sum", r"\nabla", r"\partial")):
        score += 0.10
    # Domain cluster: 3+ distinct high-weight keywords signals multi-concept expert query.
    if high_matches >= 3:
        score += 0.07
    return round(_clamp(score), 5)


def _score_reason(prompt: str) -> float:
    lines = [line for line in prompt.splitlines() if line.strip()]
    sentences = re.split(r"[.!?]+", prompt)
    score = 0.2
    score += min(len(lines) / 24, 0.22)
    score += min(len(sentences) / 28, 0.2)
    score += 0.14 if any(token in prompt.lower() for token in ("why", "how", "tradeoff", "edge case", "failure")) else 0
    score += 0.13 if re.search(r"\b(step|workflow|system|pipeline|schema)\b", prompt.lower()) else 0
    score += min(len(prompt) / 2400, 0.18)
    return round(_clamp(score), 5)


def _score_random(prompt: str) -> float:
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    value = int(digest[:12], 16) / float(0xFFFFFFFFFFFF)
    return round(_clamp(value), 5)


def score_prompt(kind: str, prompt: str, artifact_config: str | dict[str, Any] | None = None) -> float:
    kind = normalize_kind(kind)
    config = _artifact_config(artifact_config)
    if kind == "byte_matrix":
        return _score_matrix(prompt)
    if kind == "byte_rank":
        return _score_rank(prompt, config)
    if kind == "byte_classifier":
        return _score_classifier(prompt)
    if kind == "byte_reason":
        return _score_reason(prompt)
    return _score_random(prompt)


def feature_vector(prompt: str, artifact_config: str | dict[str, Any] | None = None) -> dict[str, float]:
    """Named, deterministic features for the learned router and bandit — the same primitives
    the heuristic scorers use, surfaced as a flat float map. Pure; no I/O."""
    config = _artifact_config(artifact_config)
    words = _tokens(prompt)
    word_set = set(words)
    word_count = len(words)
    lines = [line for line in prompt.splitlines() if line.strip()]
    sentences = [s for s in re.split(r"[.!?]+", prompt) if s.strip()]
    lowered = prompt.lower()
    anchors = config.get("anchors")
    if not isinstance(anchors, list) or not anchors:
        anchors = [
            "architecture latency reliability optimization",
            "mathematics proof benchmark evaluation",
            "policy security compliance audit",
            "code debugging migration integration",
        ]
    best_anchor = 0.0
    for anchor in anchors:
        anchor_words = set(_tokens(str(anchor)))
        if anchor_words:
            overlap = len(word_set & anchor_words) / math.sqrt(max(1, word_count * len(anchor_words)))
            best_anchor = max(best_anchor, overlap)
    return {
        "char_len": float(len(prompt)),
        "token_count": float(_approx_tokens(prompt)),
        "word_count": float(word_count),
        "unique_ratio": round(len(word_set) / max(1, word_count), 5),
        "high_kw": float(len(word_set & _CLASSIFIER_HIGH_WEIGHT)),
        "mid_kw": float(len(word_set & _CLASSIFIER_MID_WEIGHT)),
        "signal_kw": float(len(word_set & _SIGNAL_WORDS)),
        "has_structure": 1.0 if any(m in prompt for m in ("```", "{", "}", "[", "]", "$", "=")) else 0.0,
        "has_code_fence": 1.0 if "```" in prompt else 0.0,
        "digit_count": float(len(re.findall(r"\d", prompt))),
        "non_ascii": float(len(re.findall(r"[^\x00-\x7F]", prompt))),
        "question_marks": float(prompt.count("?")),
        "unicode_math": 1.0 if any(c in prompt for c in ("∂", "∇", "∑", "∫", "λ", "∞", "≤", "≥", "≠", "→", "⊕")) else 0.0,
        "latex_math": 1.0 if any(m in prompt for m in ("$$", r"\frac", r"\int", r"\sum", r"\nabla", r"\partial")) else 0.0,
        "explanatory": 1.0 if any(t in lowered for t in ("why", "how", "tradeoff", "edge case", "failure")) else 0.0,
        "workflow": 1.0 if re.search(r"\b(step|workflow|system|pipeline|schema)\b", lowered) else 0.0,
        "line_count": float(len(lines)),
        "sentence_count": float(len(sentences)),
        "anchor_overlap": round(best_anchor, 5),
        "score_matrix": _score_matrix(prompt),
        "score_classifier": _score_classifier(prompt),
        "score_rank": _score_rank(prompt, config),
        "score_reason": _score_reason(prompt),
        # Phase 5 measured-capability keys default to 0.0 here: the prompt alone carries no
        # per-alias behaviour, so they stay the single source of truth for the prompt-only path and
        # match FEATURE_ORDER. make_decision overwrites them from capability_features() when the
        # flag is on, so there is no double-counting.
        "cap_observed": 0.0,
        "cap_eff_latency_norm": 0.0,
        "cap_strong_latency_norm": 0.0,
        "cap_latency_gap_norm": 0.0,
        "cap_eff_pass_rate": 0.0,
        "cap_strong_pass_rate": 0.0,
        "cap_pass_rate_gap": 0.0,
        "cap_eff_error_rate": 0.0,
        "cap_strong_error_rate": 0.0,
    }


# Latency normalization scale (ms). A measured average latency is squashed to [0,1] by this scale
# so a single slow alias cannot dominate the feature; matched to the bandit latency scale so the
# router's two latency notions stay consistent. The gap feature (eff minus strong) lands in [-1,1].
_CAP_LATENCY_SCALE_MS = 4000.0


def capability_features(
    efficiency_obs: dict[str, Any] | None,
    strong_obs: dict[str, Any] | None,
    *,
    request_count_floor: int,
) -> dict[str, float]:
    """Map two per-alias measured-observation dicts into the named, normalized capability deltas
    that augment the learned router's feature space.

    Each obs dict mirrors a ByteModelCapabilityObservation row: avg_latency_ms, verifier_pass_rate,
    error_rate, request_count (extra keys ignored). Returns {} (the cost-proxy fallback) when either
    observation is missing or below ``request_count_floor`` — under-observed aliases must not steer
    routing. Pure: no I/O, no clock, deterministic. Values are clamped so they cannot blow up the
    score, and the latency gap is signed (efficiency minus strong) so a faster efficiency lane reads
    negative. cap_observed == 1.0 marks that the measured signals are live for this decision.
    """
    floor = max(1, int(request_count_floor))
    if not isinstance(efficiency_obs, dict) or not isinstance(strong_obs, dict):
        return {}
    if int(efficiency_obs.get("request_count", 0) or 0) < floor:
        return {}
    if int(strong_obs.get("request_count", 0) or 0) < floor:
        return {}
    eff_latency = max(0.0, float(efficiency_obs.get("avg_latency_ms", 0.0) or 0.0))
    strong_latency = max(0.0, float(strong_obs.get("avg_latency_ms", 0.0) or 0.0))
    eff_latency_norm = _clamp(eff_latency / _CAP_LATENCY_SCALE_MS)
    strong_latency_norm = _clamp(strong_latency / _CAP_LATENCY_SCALE_MS)
    latency_gap_norm = _clamp((eff_latency - strong_latency) / _CAP_LATENCY_SCALE_MS, -1.0, 1.0)
    eff_pass = _clamp(float(efficiency_obs.get("verifier_pass_rate", 0.0) or 0.0))
    strong_pass = _clamp(float(strong_obs.get("verifier_pass_rate", 0.0) or 0.0))
    eff_error = _clamp(float(efficiency_obs.get("error_rate", 0.0) or 0.0))
    strong_error = _clamp(float(strong_obs.get("error_rate", 0.0) or 0.0))
    return {
        "cap_observed": 1.0,
        "cap_eff_latency_norm": round(eff_latency_norm, 5),
        "cap_strong_latency_norm": round(strong_latency_norm, 5),
        "cap_latency_gap_norm": round(latency_gap_norm, 5),
        "cap_eff_pass_rate": round(eff_pass, 5),
        "cap_strong_pass_rate": round(strong_pass, 5),
        "cap_pass_rate_gap": round(_clamp(strong_pass - eff_pass, -1.0, 1.0), 5),
        "cap_eff_error_rate": round(eff_error, 5),
        "cap_strong_error_rate": round(strong_error, 5),
    }


def make_decision(
    *,
    profile_slug: str,
    router_kind: str,
    efficient_alias: str,
    strong_alias: str,
    threshold: float,
    prompt: str,
    artifact_config: str | dict[str, Any] | None = None,
    capability_json: str | dict[str, Any] | None = None,
) -> ByteDecision:
    config = _artifact_config(artifact_config)
    features = feature_vector(prompt, artifact_config)
    # Phase 5 measured-capability merge: gated by the env flag, additive, and applied BEFORE any
    # scoring so both win_probability and feature_json (the training/shadow record) see the measured
    # signals. The payload is sourced from the artifact_config channel (mirroring byte_learned_model)
    # when not passed explicitly. With the flag off this is a strict no-op, so the heuristic/Phase-1
    # decision_score, selected_alias and feature_json are byte-for-byte unchanged.
    if capability_json is None:
        capability_json = config.get("byte_capability_features")
    if capability_json and _capability_features_enabled():
        cap = _artifact_config(capability_json)
        if cap:
            # Overwrite-only: the same keys feature_vector seeded to 0.0, so this is the single
            # source of truth for the capability features and never double-counts.
            features.update({key: float(value) for key, value in cap.items()})
    heuristic_score = score_prompt(router_kind, prompt, artifact_config)
    score = heuristic_score
    learned_score: float | None = None
    mode = _learned_mode()
    payload = config.get("byte_learned_model")
    if payload and mode != "off":
        # Local, guarded import keeps the learned model fully optional: the heuristic path
        # never loads it. Any failure leaves score == heuristic (never worse than today).
        from .learned import deserialize, win_probability
        model = deserialize(payload)
        if model is not None:
            learned_score = round(win_probability(model, features), 5)
            if mode == "active":
                score = learned_score
    # Skip the legacy external runtime once an in-repo learned model is actively routing.
    runtime_alias = None
    if learned_score is None or mode != "active":
        runtime_alias = _runtime_selected_alias(
            router_kind=router_kind,
            efficient_alias=efficient_alias,
            strong_alias=strong_alias,
            threshold=threshold,
            prompt=prompt,
            artifact_config=artifact_config,
        )
    use_strong = runtime_alias == strong_alias if runtime_alias else score >= _clamp(threshold)
    selected_alias = strong_alias if use_strong else efficient_alias
    return ByteDecision(
        profile_slug=profile_slug,
        router_kind=router_kind,
        router_label=ROUTER_KIND_LABELS[router_kind],
        selected_alias=selected_alias,
        selected_lane="precision" if use_strong else "efficiency",
        decision_score=round(_clamp(score), 5),
        threshold=round(_clamp(threshold), 5),
        prompt_tokens=_approx_tokens(prompt),
        prompt_hash=_prompt_hash(prompt, length=16),
        feature_json=json.dumps(features, sort_keys=True),
        heuristic_score=round(heuristic_score, 5),
        learned_score=learned_score,
    )


def calibrate_threshold(samples: list[str], kind: str, target_strong_route_pct: float, artifact_config: str | dict[str, Any] | None = None) -> dict[str, Any]:
    if not samples:
        raise ValueError("BYTE_CALIBRATION_REQUIRES_SAMPLES")
    target = _clamp(target_strong_route_pct)
    scores = sorted(score_prompt(kind, sample, artifact_config) for sample in samples)
    if target <= 0:
        threshold = 1.0
    elif target >= 1:
        threshold = 0.0
    else:
        index = int(math.ceil((1 - target) * (len(scores) - 1)))
        threshold = scores[index]
    routed = sum(1 for score in scores if score >= threshold)
    return {
        "threshold": round(_clamp(threshold), 5),
        "sample_count": len(samples),
        "target_strong_route_pct": round(target, 5),
        "observed_strong_route_pct": round(routed / len(scores), 5),
        "min_score": round(min(scores), 5),
        "max_score": round(max(scores), 5),
        "avg_score": round(mean(scores), 5),
    }


def _quality_for(score: float, threshold: float) -> float:
    if score >= threshold:
        return 0.74 + score * 0.22
    return 0.56 + (1 - score) * 0.18


def _curve(scores: list[float]) -> list[dict[str, float]]:
    points: list[dict[str, float]] = []
    for step in range(0, 11):
        threshold = step / 10
        strong_rate = sum(1 for score in scores if score >= threshold) / len(scores)
        quality = mean(_quality_for(score, threshold) for score in scores)
        points.append(
            {
                "threshold": round(threshold, 2),
                "strong_route_rate": round(strong_rate, 5),
                "quality_index": round(quality, 5),
            }
        )
    return points


def evaluate_samples(samples: list[str], kind: str, threshold: float, artifact_config: str | dict[str, Any] | None = None) -> dict[str, Any]:
    if not samples:
        raise ValueError("BYTE_EVALUATION_REQUIRES_SAMPLES")
    scores = [score_prompt(kind, sample, artifact_config) for sample in samples]
    threshold = _clamp(threshold)
    strong_rate = sum(1 for score in scores if score >= threshold) / len(scores)
    quality = mean(_quality_for(score, threshold) for score in scores)
    efficiency_floor = 0.58
    precision_ceiling = 0.96
    pgr = _clamp((quality - efficiency_floor) / (precision_ceiling - efficiency_floor))
    points = _curve(scores)
    apgr = mean(_clamp((point["quality_index"] - efficiency_floor) / (precision_ceiling - efficiency_floor)) for point in points)
    cpt_50 = next((point["strong_route_rate"] for point in points if _clamp((point["quality_index"] - efficiency_floor) / (precision_ceiling - efficiency_floor)) >= 0.5), 1.0)
    cpt_80 = next((point["strong_route_rate"] for point in points if _clamp((point["quality_index"] - efficiency_floor) / (precision_ceiling - efficiency_floor)) >= 0.8), 1.0)
    return {
        "sample_count": len(samples),
        "threshold": round(threshold, 5),
        "strong_route_rate": round(strong_rate, 5),
        "quality_index": round(quality, 5),
        "pgr": round(pgr, 5),
        "apgr": round(apgr, 5),
        "cpt_50": round(cpt_50, 5),
        "cpt_80": round(cpt_80, 5),
        "avg_score": round(mean(scores), 5),
        # quality_index/pgr/cpt come from the synthesized _quality_for curve, not measured outcomes;
        # every persisted row must carry that basis so consumers cannot read them as benchmarks.
        "quality_basis": "simulated_heuristic",
        "chart": points,
    }
