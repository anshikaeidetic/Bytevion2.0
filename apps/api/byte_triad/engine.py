from __future__ import annotations

import contextlib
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
# Bounded, possessive segments ({1,256}+) so a long run of word-chars with no separator
# (a big token, base64 blob, minified line) fails in O(256) at each start instead of
# grabbing O(n) chars and catastrophically backtracking -- the prior unbounded greedy form
# was O(n^2) and blocked the worker for minutes on large prompts. Real path segments are
# well under 256 chars, so matching is unchanged for genuine paths.
_PATH_RE = re.compile(r"(?:[A-Za-z]:\\|/)?(?:[\w.-]{1,256}+[\\/])++[\w.-]{1,256}+")
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?%?\b")
_SPACE_RE = re.compile(r"\s+")

# The work-identity fingerprint scans the prompt with several regex passes (canonicalization +
# determinant extraction), and build_work_identity is called multiple times per request. The cost
# is linear (~9s/MB) but unbounded, so a single valid multi-MB prompt within the gateway's body cap
# could monopolize a worker for over a minute (a trivial DoS). A fingerprint does not need the whole
# body: bound the scanned text to a head+tail sample. A prompt under the cap is processed verbatim,
# so its work_class_hash is byte-identical to before (no cache/calibration churn); only oversized
# prompts (the DoS vector) get the bounded sample, which is still deterministic and discriminative.
_WORK_TEXT_CAP = 200_000


def _bounded_work_text(text: str) -> str:
    if len(text) <= _WORK_TEXT_CAP:
        return text
    half = _WORK_TEXT_CAP // 2
    return text[:half] + "\n<byte-work-identity-elided>\n" + text[-half:]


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


# Constants pinned into the alias/model slots of the ROUTE-class seed so the hash identifies the
# WORK regardless of which alias/model served it. Routing attribution needs an alias-invariant key:
# the same prompt routed to two different aliases must accrue under ONE class, or the baseline
# mixture P(r | class) can never form. The triad work_class_hash (alias-bound) is unchanged.
_ROUTE_CLASS_ALIAS = "byte-route-class"


def build_work_identity(
    *,
    messages: list[dict[str, Any]],
    intent_class: str,
    output_contract: str,
    alias_name: str,
    model_ref: str,
) -> dict[str, Any]:
    text = "\n".join(_content_from_message(message) for message in messages if str(message.get("role") or "") != "system")
    text = _bounded_work_text(text)
    canonical = _canonical_work_text(text)
    determinants = _determinants(text)

    def _seed(alias_value: str, model_value: str) -> str:
        return json.dumps(
            {
                "alias": alias_value,
                "contract": _sha(output_contract or intent_class, 24),
                "intent": intent_class,
                "model": _sha(model_value, 24),
                "work": canonical,
            },
            sort_keys=True,
            separators=(",", ":"),
        )

    work_seed = _seed(alias_name, model_ref or alias_name)
    # Alias-invariant routing class: the same seed with the alias/model slots pinned to constants,
    # so ByteTriadLedger/ByteWorkClaim consumers of work_class_hash are untouched while the router
    # decision/baseline accounting gets a key that survives rerouting.
    route_seed = _seed(_ROUTE_CLASS_ALIAS, _ROUTE_CLASS_ALIAS)
    determinant_hashes = [_sha(item, 32) for item in determinants]
    return {
        "work_class_hash": _sha(work_seed, 64),
        "route_class_hash": _sha(route_seed, 64),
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
    # Evidence-scope label (B14): "scoped" same-work-class history, "alias_fallback"
    # thin-slice fallback (requires a same-work win to certify), "unscoped" no hash.
    certificate_scope: str = ""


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
    # Evidence scope: "scoped" = same work-class history; "alias_fallback" = the
    # (alias, surface) history because the scoped slice was too thin (the certificate
    # may rest on DIFFERENT content than this request); "unscoped" = no work-class
    # hash existed at all; "deterministic" = admitted on the request shape alone, zero
    # measured history. Consumers decay confidence on non-scoped certificates.
    certificate_scope: str = "scoped"
    # Honest sample label: sample_count counts rows CONSIDERED, not wins.
    sample_basis: str = "rows_considered"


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
            certificate_scope=str(getattr(certificate, "certificate_scope", "") if certificate else ""),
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
            certificate_scope=str(raw.get("certificate_scope") or "scoped"),
            sample_basis=str(raw.get("sample_basis") or "rows_considered"),
        )
    return TriadCertificate(mode=mode, certified=False, reason="needs calibration")


# Model-agnostic triad modes — modes whose saving comes from input/output shaping (not from holding
# a specific model's selection controls), so they remain valid even on a routed request where Byte
# picked the model. ``same_model`` is relaxed for these when a learned value model is in play (the
# learned path scores them honestly; the cold path keeps today's conservative full zero-out).
_MODEL_AGNOSTIC_MODES = {"context_distill", "output_bound"}

# How wide an expected-utility margin the softened gate requires before admitting a candidate that
# is NOT both strictly cost- and latency-negative. The margin is a fraction of the candidate's own
# projected cost magnitude (uncertainty band from the regression), so a larger projected saving can
# clear the bar on a slightly-positive latency, while a marginal saving still needs the strict
# double-negative. Cold path never reaches this (it uses the original hard AND-gate).
_GATE_UTILITY_MARGIN = 0.25


def _expected_utility(cost_delta: float, latency_delta: int, avg_price: float) -> float:
    """A single scalar trading projected cost saving against projected latency saving, on a common
    cost scale (latency monetized at ``avg_price`` per million-token-equivalent ms). Lower (more
    negative) is better; admitted when below the never-worse margin. Used ONLY on the learned path."""
    # Cost delta is already in USD (negative == saving). Convert latency ms to the same scale at the
    # token price so the two are comparable; latency is the secondary axis (0.001 weight keeps cost
    # dominant, matching the engine's cost-first intent).
    return float(cost_delta) + (float(latency_delta) * max(0.0, avg_price) / 1_000_000.0) * 0.001


def _triad_feature_dict(
    *,
    prompt_tokens: int,
    expected_output_tokens: int,
    approx_output_tokens: int,
    existing_verified_claims: int,
    overhead_ms: int,
    avg_price: float,
    messages: list[dict[str, Any]],
    intent_class: str,
    cache_hit_probability: float = 0.0,
    verifier_coverage: float = 0.0,
) -> dict[str, Any]:
    """Build the feature dict the learned value/output models consume: the triad-evidence numerics
    plus the canonical difficulty primitives (from byte_reasoning, lazily imported so the cold path
    never pays for it). Mirrors byte_triad.learned.FEATURE_ORDER's keys; a missing key pads to 0.0 in
    the model, so this stays robust if the featurizer is unavailable."""
    features: dict[str, Any] = {
        "prompt_tokens": prompt_tokens,
        "expected_output_tokens": expected_output_tokens,
        "approx_output_tokens": approx_output_tokens,
        "existing_verified_claims": existing_verified_claims,
        "cache_hit_probability": cache_hit_probability,
        "verifier_coverage": verifier_coverage,
        "context_pressure_score": min(1.0, prompt_tokens / 4096.0),
        "learned_overhead_ms": overhead_ms,
        "avg_price_per_million": avg_price,
    }
    try:
        from byte_reasoning.engine import byte_reasoning_difficulty

        _score, diff = byte_reasoning_difficulty(messages, intent_class)
        for key, value in diff.items():
            if key in {"intent_class", "score"}:
                continue
            features[key] = value
    except Exception:
        pass
    return features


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
    value_model: Any | None = None,
    output_model: Any | None = None,
    explore: Any | None = None,
) -> ByteTriadDecision:
    # NEVER-WORSE CONTRACT: when value_model AND output_model AND explore are ALL None this function
    # is byte-identical to the pre-learned coefficient path (cold path). The learned path activates
    # only when at least one is supplied; it swaps the per-candidate savings to the value model's
    # predictions, the expected-output guess to the P90 head, adds composite candidates, relaxes the
    # same_model zero-out for model-agnostic modes, and replaces the hard cost<0 AND latency<0 gate
    # with an expected-utility-minus-margin threshold that can also admit a bandit-explore candidate.
    learned = value_model is not None or output_model is not None or explore is not None
    identity = build_work_identity(
        messages=messages,
        intent_class=intent_class,
        output_contract=output_contract,
        alias_name=alias_name,
        model_ref=model_ref,
    )
    prompt_tokens = sum(approx_tokens(_content_from_message(message)) for message in messages)
    expected_output_tokens = 0
    approx_output_tokens = 0
    for message in reversed(messages):
        content = _content_from_message(message)
        if content:
            approx_output_tokens = approx_tokens(content)
            expected_output_tokens = max(96, min(2048, int(approx_output_tokens * 0.65)))
            break
    # Difficulty + triad-evidence feature dict shared by the value model and the P90 output head.
    avg_price = max(0.0, (float(input_price_per_million or 0.0) + float(output_price_per_million or 0.0)) / 2.0)
    overhead_ms = max(0, int(learned_overhead_ms or 0))
    if learned and output_model is not None:
        # P90 expected-output ceiling replaces the 0.65 point guess (still clamped to [96, 2048] by
        # the head). Falls back to the point estimate when the model is cold-start.
        with contextlib.suppress(Exception):
            expected_output_tokens = int(output_model.predict_output_p90(
                _triad_feature_dict(
                    prompt_tokens=prompt_tokens, expected_output_tokens=expected_output_tokens,
                    approx_output_tokens=approx_output_tokens, existing_verified_claims=existing_verified_claims,
                    overhead_ms=overhead_ms, avg_price=avg_price, messages=messages, intent_class=intent_class,
                )
            ))
    byte_added_tokens = 0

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

    # On a routed (model-agnostic) request the cold path zeroes ALL triad savings. The learned path
    # relaxes this for input/output-shaping modes (context_distill / output_bound) whose saving does
    # not depend on holding the caller's model — model-selecting modes (section_delta full reuse)
    # still hard-stop. With no learned model in play this stays byte-identical to today.
    if not same_model and not learned:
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
    # On the learned routed path, only the model-agnostic modes may be considered (section reuse
    # requires the same model). This filter is applied to candidate eligibility below.
    routed_learned = learned and not same_model

    # Feature dict + a per-mode savings selector. On the cold path ``_learned_saved`` returns the
    # heuristic numbers unchanged (it is never called); on the learned path it lets the value model
    # override the coefficient saving while keeping the structural byte_added. The model's own
    # cold-start short-circuits to the coefficient, so a freshly-bootstrapped model is never worse.
    _features = _triad_feature_dict(
        prompt_tokens=prompt_tokens, expected_output_tokens=expected_output_tokens,
        approx_output_tokens=approx_output_tokens, existing_verified_claims=existing_verified_claims,
        overhead_ms=overhead_ms, avg_price=avg_price, messages=messages, intent_class=intent_class,
    ) if learned and value_model is not None else {}

    def _learned_saved(mode: str, heuristic_byte_added: int, heuristic_saved: int) -> tuple[int, int]:
        """``(byte_added, saved)`` for a mode: the value model's prediction when present, else the
        heuristic pair passed in. The value model returns byte_added byte-identical to the coefficient
        (structural), so only the saving moves."""
        if not (learned and value_model is not None):
            return heuristic_byte_added, heuristic_saved
        try:
            ba, saved, _latency = value_model.predict_savings(mode, _features)
            return int(ba), max(0, int(saved))
        except Exception:
            return heuristic_byte_added, heuristic_saved

    candidates: list[tuple[str, int, int, float, str, dict[str, bool], TriadCertificate | None]] = []
    section_cert = _certificate_for("section_delta", certificates)
    if work_enabled and existing_verified_claims > 0 and prompt_tokens >= 96 and section_cert.certified and not routed_learned:
        byte_added = min(320, 48 + existing_verified_claims * 8)
        saved = min(int(prompt_tokens * 0.45), max(section_cert.avg_tokens_saved, min(int(prompt_tokens * 0.45), existing_verified_claims * 72) - byte_added))
        byte_added, saved = _learned_saved("section_delta", byte_added, max(0, saved))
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
            # Admission rests on the deterministic request shape, NOT on measured history: the
            # certificate must say so, never fabricate a sample/win or a verified state.
            context_cert = TriadCertificate(
                mode="context_distill",
                certified=True,
                sample_count=0,
                win_count=0,
                accuracy_state="not_measured",
                avg_cost_delta_usd=0.0,
                avg_latency_delta_ms=0,
                avg_tokens_saved=0,
                reason="deterministic request proof",
                certificate_scope="deterministic",
            )
        byte_added = 0
        saved = max(context_cert.avg_tokens_saved, int(prompt_tokens * (0.20 if prompt_tokens < 4096 else 0.32)))
        byte_added, saved = _learned_saved("context_distill", byte_added, max(0, saved))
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
        byte_added, saved = _learned_saved("output_bound", byte_added, max(0, saved))
        candidates.append((
            "output_bound",
            byte_added,
            max(0, saved),
            0.6,
            "certified output bound can remove excess generation",
            {"output_bound": True, "quality_guard": True, "deterministic_verifier": verifier_enabled},
            output_cert,
        ))

    # Composite plan (R4): distill∘output_bound — apply BOTH input-distillation and output-bounding
    # in one plan, scored by the SUMMED predicted saving of its constituents (disjoint token streams).
    # Only on the learned path, only when BOTH constituents are independently CERTIFIED — the composite
    # has no measured history of its own, so it must rest on the conjunction of its parts, never a
    # single part's proof. Its certificate is composite-scoped: deltas are the additive combination of
    # the two certified constituents (cost/latency/tokens summed), sample/win counts the MIN (joint
    # evidence is bounded by the weaker leg), so the cost/latency clamp below uses composite-scoped
    # evidence rather than one constituent's. ≤3 search: at most this one composite is added.
    if learned and value_model is not None:
        present = {c[0]: c for c in candidates}
        if "context_distill" in present and "output_bound" in present:
            dist, outc = present["context_distill"], present["output_bound"]
            dist_cert, outc_cert = dist[6], outc[6]
            if dist_cert and outc_cert and dist_cert.certified and outc_cert.certified:
                composite_cert = TriadCertificate(
                    mode="context_distill",
                    certified=True,
                    sample_count=min(int(dist_cert.sample_count), int(outc_cert.sample_count)),
                    win_count=min(int(dist_cert.win_count), int(outc_cert.win_count)),
                    accuracy_state="verified" if (dist_cert.accuracy_state == "verified" and outc_cert.accuracy_state == "verified") else "not_measured",
                    avg_cost_delta_usd=float(dist_cert.avg_cost_delta_usd) + float(outc_cert.avg_cost_delta_usd),
                    avg_latency_delta_ms=int(dist_cert.avg_latency_delta_ms) + int(outc_cert.avg_latency_delta_ms),
                    avg_tokens_saved=int(dist_cert.avg_tokens_saved) + int(outc_cert.avg_tokens_saved),
                    reason="composite distill+output_bound (additive evidence of both certified legs)",
                    # Scope is the weaker leg's: a deterministic leg makes the composite deterministic,
                    # else the non-scoped state propagates so consumers decay confidence accordingly.
                    certificate_scope=dist_cert.certificate_scope if dist_cert.certificate_scope == outc_cert.certificate_scope else "alias_fallback",
                )
                candidates.append((
                    "context_distill",  # the applied lead mode is distillation; output bound layers on
                    max(int(dist[1]), int(outc[1])),
                    max(0, int(dist[2]) + int(outc[2])),
                    min(float(dist[3]), float(outc[3])),
                    "composite distill and output bound can stack input and output savings",
                    {**dist[5], **outc[5]},
                    composite_cert,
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

    # GATE. Cold path: today's hard AND-gate (cost<0 AND latency<0 AND verifier) — byte-identical.
    # Learned path: an expected-utility-minus-margin threshold (R5) — a large enough projected saving
    # clears the bar even on a slightly-positive latency, while a marginal saving still needs the
    # strict double-negative. The bandit (R2) can ALSO admit an unproven mode, but only above the
    # never-worse explore floor (projected_cost_delta <= 0), so an explore can never cost more.
    if not learned:
        admit = cost_delta < 0 and latency_delta < 0 and verifier_enabled
    else:
        margin = _GATE_UTILITY_MARGIN * abs(cost_delta)
        utility_ok = verifier_enabled and _expected_utility(cost_delta, latency_delta, avg_price) < -margin
        explore_ok = False
        if explore is not None and not utility_ok and cost_delta <= 0.0:
            try:
                from byte_triad.learned import thompson_should_explore

                explore_ok = bool(thompson_should_explore(explore, intent_class, mode, cost_delta))
            except Exception:
                explore_ok = False
        admit = bool(utility_ok or explore_ok)
        if explore_ok and not utility_ok:
            reason = f"{reason} (bandit explore above cost floor)"
    if admit:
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
