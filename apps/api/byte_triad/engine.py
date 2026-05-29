from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any

TRIAD_MODES = {
    "passthrough",
    "full_reuse",
    "section_reuse",
    "section_delta",
    "context_distill",
    "output_bound",
}


_URL_RE = re.compile(r"https?://\S+")
_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b")
_VERSION_RE = re.compile(r"\bv?\d+(?:\.\d+){1,4}(?:[-+][a-z0-9_.-]+)?\b", re.IGNORECASE)
_HASH_RE = re.compile(r"\b[0-9a-f]{12,}\b", re.IGNORECASE)
_PATH_RE = re.compile(r"(?:[A-Za-z]:\\|/)?(?:[\w.-]+[\\/])+[\w.-]+")
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?%?\b")
_SPACE_RE = re.compile(r"\s+")


def _sha(value: str, length: int = 64) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def _content_from_message(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(str(item["text"]))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return ""


def approx_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _canonical_work_text(text: str) -> str:
    value = text.lower()
    value = _URL_RE.sub(" <url> ", value)
    value = _PATH_RE.sub(" <path> ", value)
    value = _DATE_RE.sub(" <date> ", value)
    value = _VERSION_RE.sub(" <version> ", value)
    value = _HASH_RE.sub(" <hash> ", value)
    value = _NUMBER_RE.sub(" <num> ", value)
    value = re.sub(r"[^a-z0-9_<>#`\s.-]+", " ", value)
    return _SPACE_RE.sub(" ", value).strip()


def _determinants(text: str) -> list[str]:
    values: list[str] = []
    for label, pattern in (
        ("url", _URL_RE),
        ("path", _PATH_RE),
        ("date", _DATE_RE),
        ("version", _VERSION_RE),
        ("hash", _HASH_RE),
        ("number", _NUMBER_RE),
    ):
        for match in pattern.findall(text):
            item = match if isinstance(match, str) else "".join(match)
            item = item.strip()
            if item:
                values.append(f"{label}:{item.lower()}")
    return sorted(set(values))


def build_work_identity(
    *,
    messages: list[dict[str, Any]],
    intent_class: str,
    output_contract: str,
    alias_name: str,
    model_ref: str,
) -> dict[str, Any]:
    text = "\n".join(_content_from_message(message) for message in messages if str(message.get("role") or "") != "system")
    canonical = _canonical_work_text(text)
    determinants = _determinants(text)
    work_seed = json.dumps(
        {
            "alias": alias_name,
            "contract": _sha(output_contract or intent_class, 24),
            "intent": intent_class,
            "model": _sha(model_ref or alias_name, 24),
            "work": canonical,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    determinant_hashes = [_sha(item, 32) for item in determinants]
    return {
        "work_class_hash": _sha(work_seed, 64),
        "determinant_hashes": determinant_hashes,
        "determinant_variables": determinants,
        "output_contract_hash": _sha(output_contract or intent_class, 32),
        "canonical_tokens": approx_tokens(canonical),
    }


@dataclass(frozen=True)
class ByteTriadEvidence:
    prompt_tokens: int
    expected_output_tokens: int
    byte_added_tokens: int
    projected_tokens_saved: int
    projected_cost_delta_usd: float
    projected_latency_delta_ms: int
    cache_hit_probability: float
    verifier_coverage: float
    context_pressure_score: float
    learned_overhead_ms: int
    work_class_hash: str
    determinant_hashes: list[str] = field(default_factory=list)
    determinant_variables: list[str] = field(default_factory=list)
    output_contract_hash: str = ""
    certificate_mode: str = ""
    certificate_samples: int = 0
    certificate_reason: str = ""


@dataclass(frozen=True)
class TriadCertificate:
    mode: str
    certified: bool
    sample_count: int = 0
    win_count: int = 0
    accuracy_state: str = "not_measured"
    avg_cost_delta_usd: float = 0.0
    avg_latency_delta_ms: int = 0
    avg_tokens_saved: int = 0
    reason: str = ""


@dataclass(frozen=True)
class ByteTriadDecision:
    state: str
    mode: str
    reason: str
    accuracy_state: str
    cost_state: str
    latency_state: str
    evidence: ByteTriadEvidence
    layer_plan: dict[str, bool] = field(default_factory=dict)

    @property
    def eligible(self) -> bool:
        return self.state == "candidate" and self.mode in TRIAD_MODES

    def public_dict(self) -> dict[str, Any]:
        return {
            "triad_state": self.state,
            "triad_mode": self.mode,
            "triad_reason": self.reason,
            "accuracy_state": self.accuracy_state,
            "cost_state": self.cost_state,
            "latency_state": self.latency_state,
            "projected_tokens_saved": self.evidence.projected_tokens_saved,
            "projected_cost_delta_usd": self.evidence.projected_cost_delta_usd,
            "projected_latency_delta_ms": self.evidence.projected_latency_delta_ms,
            "byte_added_tokens": self.evidence.byte_added_tokens,
            "work_class_hash": self.evidence.work_class_hash,
            "determinant_hashes": self.evidence.determinant_hashes,
            "output_contract_hash": self.evidence.output_contract_hash,
            "triad_evidence": self.evidence.__dict__,
        }


def _decision(
    *,
    state: str,
    mode: str,
    reason: str,
    accuracy_state: str,
    prompt_tokens: int,
    expected_output_tokens: int,
    byte_added_tokens: int,
    projected_tokens_saved: int,
    projected_cost_delta_usd: float,
    projected_latency_delta_ms: int,
    cache_hit_probability: float,
    verifier_coverage: float,
    context_pressure_score: float,
    learned_overhead_ms: int,
    identity: dict[str, Any],
    layer_plan: dict[str, bool] | None = None,
    certificate: TriadCertificate | None = None,
) -> ByteTriadDecision:
    cost_state = "lower" if projected_cost_delta_usd < 0 else "same" if abs(projected_cost_delta_usd) < 0.000000001 else "higher"
    latency_state = "lower" if projected_latency_delta_ms < 0 else "same" if projected_latency_delta_ms == 0 else "higher"
    return ByteTriadDecision(
        state=state,
        mode=mode,
        reason=reason,
        accuracy_state=accuracy_state,
        cost_state=cost_state,
        latency_state=latency_state,
        evidence=ByteTriadEvidence(
            prompt_tokens=prompt_tokens,
            expected_output_tokens=expected_output_tokens,
            byte_added_tokens=byte_added_tokens,
            projected_tokens_saved=projected_tokens_saved,
            projected_cost_delta_usd=projected_cost_delta_usd,
            projected_latency_delta_ms=projected_latency_delta_ms,
            cache_hit_probability=cache_hit_probability,
            verifier_coverage=verifier_coverage,
            context_pressure_score=context_pressure_score,
            learned_overhead_ms=learned_overhead_ms,
            work_class_hash=str(identity.get("work_class_hash") or ""),
            determinant_hashes=list(identity.get("determinant_hashes") or []),
            determinant_variables=list(identity.get("determinant_variables") or []),
            output_contract_hash=str(identity.get("output_contract_hash") or ""),
            certificate_mode=str(certificate.mode if certificate else ""),
            certificate_samples=int(certificate.sample_count if certificate else 0),
            certificate_reason=str(certificate.reason if certificate else ""),
        ),
        layer_plan=dict(layer_plan or {}),
    )


def _certificate_for(mode: str, certificates: dict[str, Any] | None) -> TriadCertificate:
    raw = dict(certificates or {}).get(mode)
    if isinstance(raw, TriadCertificate):
        return raw
    if isinstance(raw, dict):
        return TriadCertificate(
            mode=str(raw.get("mode") or mode),
            certified=bool(raw.get("certified")),
            sample_count=int(raw.get("sample_count") or raw.get("samples") or 0),
            win_count=int(raw.get("win_count") or raw.get("wins") or 0),
            accuracy_state=str(raw.get("accuracy_state") or "not_measured"),
            avg_cost_delta_usd=float(raw.get("avg_cost_delta_usd") or raw.get("cost_delta_usd") or 0.0),
            avg_latency_delta_ms=int(raw.get("avg_latency_delta_ms") or raw.get("latency_delta_ms") or 0),
            avg_tokens_saved=int(raw.get("avg_tokens_saved") or raw.get("tokens_saved") or 0),
            reason=str(raw.get("reason") or ""),
        )
    return TriadCertificate(mode=mode, certified=False, reason="needs calibration")


def estimate_triad_decision(
    *,
    messages: list[dict[str, Any]],
    surface: str,
    intent_class: str,
    output_contract: str,
    alias_name: str,
    model_ref: str,
    input_price_per_million: float,
    output_price_per_million: float,
    enabled_layers: dict[str, Any],
    existing_verified_claims: int = 0,
    exact_cache_candidate: bool = False,
    learned_overhead_ms: int = 0,
    same_model: bool = True,
    certificates: dict[str, Any] | None = None,
) -> ByteTriadDecision:
    identity = build_work_identity(
        messages=messages,
        intent_class=intent_class,
        output_contract=output_contract,
        alias_name=alias_name,
        model_ref=model_ref,
    )
    prompt_tokens = sum(approx_tokens(_content_from_message(message)) for message in messages)
    expected_output_tokens = 0
    for message in reversed(messages):
        content = _content_from_message(message)
        if content:
            expected_output_tokens = max(96, min(2048, int(approx_tokens(content) * 0.65)))
            break
    byte_added_tokens = 0
    avg_price = max(0.0, (float(input_price_per_million or 0.0) + float(output_price_per_million or 0.0)) / 2.0)
    overhead_ms = max(0, int(learned_overhead_ms or 0))

    if "direct" in surface:
        return _decision(
            state="baseline",
            mode="passthrough",
            reason="direct baseline",
            accuracy_state="not_measured",
            prompt_tokens=prompt_tokens,
            expected_output_tokens=expected_output_tokens,
            byte_added_tokens=0,
            projected_tokens_saved=0,
            projected_cost_delta_usd=0.0,
            projected_latency_delta_ms=0,
            cache_hit_probability=0.0,
            verifier_coverage=0.0,
            context_pressure_score=0.0,
            learned_overhead_ms=overhead_ms,
            identity=identity,
        )

    if exact_cache_candidate:
        saved = prompt_tokens + expected_output_tokens
        cost_delta = -((prompt_tokens * float(input_price_per_million or 0.0) + expected_output_tokens * float(output_price_per_million or 0.0)) / 1_000_000.0)
        return _decision(
            state="candidate",
            mode="full_reuse",
            reason="verified repeat available",
            accuracy_state="verified",
            prompt_tokens=prompt_tokens,
            expected_output_tokens=expected_output_tokens,
            byte_added_tokens=0,
            projected_tokens_saved=saved,
            projected_cost_delta_usd=cost_delta,
            projected_latency_delta_ms=-max(25, prompt_tokens * 2 + expected_output_tokens),
            cache_hit_probability=1.0,
            verifier_coverage=1.0,
            context_pressure_score=min(1.0, prompt_tokens / 4096.0),
            learned_overhead_ms=overhead_ms,
            identity=identity,
            layer_plan={"response_cache": True, "verified_reuse": True, "quality_guard": True},
        )

    if not same_model:
        return _decision(
            state="candidate",
            mode="passthrough",
            reason="routing path keeps model selection controls",
            accuracy_state="held",
            prompt_tokens=prompt_tokens,
            expected_output_tokens=expected_output_tokens,
            byte_added_tokens=0,
            projected_tokens_saved=0,
            projected_cost_delta_usd=0.0,
            projected_latency_delta_ms=0,
            cache_hit_probability=0.0,
            verifier_coverage=0.5,
            context_pressure_score=min(1.0, prompt_tokens / 4096.0),
            learned_overhead_ms=overhead_ms,
            identity=identity,
        )

    context_pressure = min(1.0, prompt_tokens / 4096.0)
    verifier_enabled = bool(enabled_layers.get("deterministic_verifier") or enabled_layers.get("quality_guard"))
    work_enabled = bool(enabled_layers.get("work_graph") and enabled_layers.get("answer_change_detector"))

    candidates: list[tuple[str, int, int, float, str, dict[str, bool], TriadCertificate | None]] = []
    section_cert = _certificate_for("section_delta", certificates)
    if work_enabled and existing_verified_claims > 0 and prompt_tokens >= 96 and section_cert.certified:
        byte_added = min(320, 48 + existing_verified_claims * 8)
        saved = min(int(prompt_tokens * 0.45), max(section_cert.avg_tokens_saved, min(int(prompt_tokens * 0.45), existing_verified_claims * 72) - byte_added))
        candidates.append((
            "section_delta",
            byte_added,
            max(0, saved),
            0.85,
            "certified section delta can reuse verified work",
            {
                "work_graph": True,
                "answer_change_detector": True,
                "deterministic_verifier": verifier_enabled,
                "response_cache": True,
                "verified_reuse": True,
                "quality_guard": True,
            },
            section_cert,
        ))
    context_cert = _certificate_for("context_distill", certificates)
    deterministic_distill = (
        bool(enabled_layers.get("context_distill"))
        and verifier_enabled
        and intent_class not in {"full_generation", "code_example", "code_edit", "creative"}
        and prompt_tokens >= 512
    )
    if prompt_tokens >= 512 and bool(enabled_layers.get("context_distill")) and (context_cert.certified or deterministic_distill):
        if not context_cert.certified:
            context_cert = TriadCertificate(
                mode="context_distill",
                certified=True,
                sample_count=1,
                win_count=1,
                accuracy_state="verified",
                avg_cost_delta_usd=0.0,
                avg_latency_delta_ms=0,
                avg_tokens_saved=0,
                reason="deterministic request proof",
            )
        byte_added = 0
        saved = max(context_cert.avg_tokens_saved, int(prompt_tokens * (0.20 if prompt_tokens < 4096 else 0.32)))
        candidates.append((
            "context_distill",
            byte_added,
            max(0, saved),
            0.65,
            "certified context distill can reduce provider input",
            {
                "context_distill": True,
                "context_reuse": bool(enabled_layers.get("context_reuse")),
                "provider_cache_signals": bool(enabled_layers.get("provider_cache_signals")),
                "deterministic_verifier": verifier_enabled,
                "quality_guard": True,
            },
            context_cert,
        ))
    output_cert = _certificate_for("output_bound", certificates)
    if bool(enabled_layers.get("output_bound")) and intent_class in {"short_answer", "explanation", "structured_output"} and expected_output_tokens >= 160 and output_cert.certified:
        byte_added = 0
        saved = max(output_cert.avg_tokens_saved, int(expected_output_tokens * 0.22))
        candidates.append((
            "output_bound",
            byte_added,
            max(0, saved),
            0.6,
            "certified output bound can remove excess generation",
            {"output_bound": True, "quality_guard": True, "deterministic_verifier": verifier_enabled},
            output_cert,
        ))

    if not candidates or prompt_tokens < 128:
        return _decision(
            state="no_opportunity",
            mode="passthrough",
            reason="no verified same-model saving before generation",
            accuracy_state="held",
            prompt_tokens=prompt_tokens,
            expected_output_tokens=expected_output_tokens,
            byte_added_tokens=0,
            projected_tokens_saved=0,
            projected_cost_delta_usd=0.0,
            projected_latency_delta_ms=0,
            cache_hit_probability=0.0,
            verifier_coverage=1.0 if verifier_enabled else 0.0,
            context_pressure_score=context_pressure,
            learned_overhead_ms=overhead_ms,
            identity=identity,
            layer_plan={
                "response_cache": bool(enabled_layers.get("response_cache")),
                "verified_reuse": bool(enabled_layers.get("verified_reuse")),
                "quality_guard": bool(enabled_layers.get("quality_guard")),
                "prefix_cache": bool(enabled_layers.get("prefix_cache")),
                "work_graph": bool(enabled_layers.get("work_graph")),
                "answer_change_detector": bool(enabled_layers.get("answer_change_detector")),
                "deterministic_verifier": bool(enabled_layers.get("deterministic_verifier")),
            },
        )

    mode, byte_added_tokens, projected_tokens_saved, cache_probability, reason, layer_plan, certificate = max(candidates, key=lambda item: item[2])
    cost_delta = ((byte_added_tokens - projected_tokens_saved) * avg_price) / 1_000_000.0
    latency_delta = overhead_ms + byte_added_tokens - max(1, int(projected_tokens_saved * 1.8))
    if certificate and certificate.avg_cost_delta_usd < 0:
        cost_delta = min(cost_delta, float(certificate.avg_cost_delta_usd))
    if certificate and certificate.avg_latency_delta_ms < 0:
        latency_delta = min(latency_delta, int(certificate.avg_latency_delta_ms))
    if cost_delta < 0 and latency_delta < 0 and verifier_enabled:
        return _decision(
            state="candidate",
            mode=mode,
            reason=reason,
            accuracy_state="verified" if verifier_enabled else "held",
            prompt_tokens=prompt_tokens,
            expected_output_tokens=expected_output_tokens,
            byte_added_tokens=byte_added_tokens,
            projected_tokens_saved=projected_tokens_saved,
            projected_cost_delta_usd=cost_delta,
            projected_latency_delta_ms=latency_delta,
            cache_hit_probability=cache_probability,
            verifier_coverage=1.0 if verifier_enabled else 0.5,
            context_pressure_score=context_pressure,
            learned_overhead_ms=overhead_ms,
            identity=identity,
            layer_plan=layer_plan,
            certificate=certificate,
        )

    return _decision(
        state="no_opportunity",
        mode="passthrough",
        reason="projected same-model triad was not positive",
        accuracy_state="held",
        prompt_tokens=prompt_tokens,
        expected_output_tokens=expected_output_tokens,
        byte_added_tokens=byte_added_tokens,
        projected_tokens_saved=projected_tokens_saved,
        projected_cost_delta_usd=cost_delta,
        projected_latency_delta_ms=latency_delta,
        cache_hit_probability=cache_probability,
        verifier_coverage=1.0 if verifier_enabled else 0.0,
        context_pressure_score=context_pressure,
        learned_overhead_ms=overhead_ms,
        identity=identity,
        layer_plan={
            "response_cache": bool(enabled_layers.get("response_cache")),
            "verified_reuse": bool(enabled_layers.get("verified_reuse")),
            "quality_guard": bool(enabled_layers.get("quality_guard")),
            "prefix_cache": bool(enabled_layers.get("prefix_cache")),
            "work_graph": bool(enabled_layers.get("work_graph")),
            "answer_change_detector": bool(enabled_layers.get("answer_change_detector")),
            "deterministic_verifier": bool(enabled_layers.get("deterministic_verifier")),
        },
    )
