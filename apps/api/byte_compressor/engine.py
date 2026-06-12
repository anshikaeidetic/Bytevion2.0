from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass
from typing import Any, Protocol

from byte_api.byte_tokenizer import count_text_tokens
from byte_api.byte_utils import prompt_hash

from .guard import faithfulness
from .scorer import compress_prose
from .segmenter import recompose, segment

DEFAULT_PROFILE_SLUG = "default"
DEFAULT_FORCE_TOKENS = ("\n", "?")
# Lowest share of a prose span Byte will keep before the faithfulness guard must clear it. The old
# engine clamped this at 0.62 (a hard ~36% reduction ceiling regardless of content); the guard now
# lets compression go to ~35% keep on prose and backs off only when meaning is actually at risk.
_PROSE_KEEP_FLOOR = 0.35


@dataclass(frozen=True)
class ByteCompressionConfig:
    profile_slug: str = DEFAULT_PROFILE_SLUG
    enabled: bool = True
    target_rate: float = 0.5
    force_tokens: tuple[str, ...] = DEFAULT_FORCE_TOKENS
    backend_mode: str = "auto"
    model_ref: str = ""


@dataclass(frozen=True)
class ByteCompressionResult:
    profile_slug: str
    status: str
    original_text: str
    compressed_text: str
    original_tokens: int
    compressed_tokens: int
    compression_ratio: float
    saved_tokens: int
    latency_ms: int
    # P2-3 (D9): anchors the SERVED compression lost within the guard's allowance —
    # surfaced as content_risk so a lossy-but-passing compression is never invisible.
    guard_missing: tuple[str, ...] = ()

    def model_dump(self) -> dict[str, Any]:
        return asdict(self)

    def metrics(self) -> dict[str, Any]:
        body = asdict(self)
        body.pop("original_text", None)
        body.pop("compressed_text", None)
        return body


class ByteCompressionAdapter(Protocol):
    def compress(self, text: str, config: ByteCompressionConfig) -> str:
        ...


def normalize_config(config: ByteCompressionConfig) -> ByteCompressionConfig:
    return ByteCompressionConfig(
        profile_slug=config.profile_slug or DEFAULT_PROFILE_SLUG,
        enabled=config.enabled,
        target_rate=_clamp_rate(config.target_rate),
        force_tokens=tuple(str(item) for item in config.force_tokens if str(item)),
        backend_mode=config.backend_mode if config.backend_mode in {"auto", "byte_model", "byte_fallback"} else "auto",
        model_ref=config.model_ref,
    )


def _count(text: str, config: ByteCompressionConfig) -> int:
    return count_text_tokens(text, model_ref=config.model_ref)


def compress_text(
    text: str,
    config: ByteCompressionConfig,
    adapter: ByteCompressionAdapter | None = None,
    *,
    query_terms: tuple[str, ...] = (),
    model: Any | None = None,
    decision_sink: list[dict[str, Any]] | None = None,
    use_pruner: bool = True,
) -> ByteCompressionResult:
    config = normalize_config(config)
    started = time.perf_counter()
    original_tokens = _count(text, config)
    if not config.enabled:
        return _result(config.profile_slug, "disabled", text, text, original_tokens, started, config)
    if not text.strip() or original_tokens <= 8:
        return _result(config.profile_slug, "passthrough", text, text, original_tokens, started, config)

    # A caller may pass an explicit adapter (e.g. a vendored local model in a later phase); trust
    # its output only when it still carries the prompt's meaning. Default path uses no adapter.
    if adapter is not None and config.backend_mode in {"auto", "byte_model"}:
        try:
            candidate = adapter.compress(text, config).strip()
            if candidate:
                verdict = faithfulness(text, candidate, min_keep_ratio=_PROSE_KEEP_FLOOR, count_tokens=lambda s: _count(s, config))
                if verdict.ok:
                    return _result(config.profile_slug, "byte_model", text, candidate, original_tokens, started, config, guard_missing=tuple(verdict.missing))
        except Exception:
            pass

    compressed, guard_missing = _structured_compress(text, config, query_terms, model=model, decision_sink=decision_sink, use_pruner=use_pruner)
    if _count(compressed, config) < original_tokens:
        return _result(config.profile_slug, "byte_fallback", text, compressed, original_tokens, started, config, guard_missing=guard_missing)
    # A guard-passing candidate that did not shrink is NOT served: passthrough means the
    # text is untouched, never a same-size rewrite.
    return _result(config.profile_slug, "passthrough", text, text, original_tokens, started, config)


# Roles whose content is free-form context safe to compress (the structure-aware segmenter +
# faithfulness guard still protect code/JSON and revert any lossy result). The system prompt and
# tool results are left intact in this phase — instructions and structured tool output are the
# riskiest to touch and carry the least redundancy.
_COMPRESSIBLE_ROLES = frozenset({"user", "assistant"})


def compress_message_list(
    messages: list[dict[str, str]],
    config: ByteCompressionConfig,
    adapter: ByteCompressionAdapter | None = None,
    *,
    query_terms: tuple[str, ...] = (),
    model: Any | None = None,
    decisions: list[dict[str, Any]] | None = None,
    use_pruner: bool = True,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    results: list[ByteCompressionResult] = []
    compressed_messages: list[dict[str, str]] = []
    # P2-3 (D9): the FINAL user message IS the live question — it is never compressed.
    # Every token of it is what the model is being asked right now; pruning it is how
    # "Tell me about this in pointers" loses its referent.
    last_user_index = -1
    for index, message in enumerate(messages):
        if str(message.get("role", "user")) == "user" and str(message.get("content", "")).strip():
            last_user_index = index
    for index, message in enumerate(messages):
        content = str(message.get("content", ""))
        role = str(message.get("role", "user"))
        if index == last_user_index:
            tokens = _count(content, config)
            results.append(_result(config.profile_slug, "final_message_protected", content, content, tokens, time.perf_counter(), config))
            compressed_messages.append(dict(message))
        elif role in _COMPRESSIBLE_ROLES and content.strip():
            result = compress_text(content, config, adapter, query_terms=query_terms, model=model, decision_sink=decisions, use_pruner=use_pruner)
            results.append(result)
            compressed_messages.append({**message, "content": result.compressed_text})
        else:
            tokens = _count(content, config)
            results.append(_result(config.profile_slug, "passthrough", content, content, tokens, time.perf_counter(), config))
            compressed_messages.append(dict(message))
    original_tokens = sum(item.original_tokens for item in results)
    compressed_tokens = sum(item.compressed_tokens for item in results)
    statuses = {item.status for item in results}
    status = "byte_model" if "byte_model" in statuses else "byte_fallback" if "byte_fallback" in statuses else "disabled" if "disabled" in statuses else "passthrough"
    guard_missing_anchors: list[str] = []
    for item in results:
        for anchor in item.guard_missing:
            if anchor not in guard_missing_anchors:
                guard_missing_anchors.append(anchor)
    metrics = {
        "profile_slug": config.profile_slug,
        "status": status,
        "original_tokens": original_tokens,
        "compressed_tokens": compressed_tokens,
        "compression_ratio": _ratio(original_tokens, compressed_tokens),
        "saved_tokens": max(0, original_tokens - compressed_tokens),
        "latency_ms": sum(item.latency_ms for item in results),
        "prompt_hash": prompt_hash("\n".join(str(message.get("content", "")) for message in messages)),
        # P2-3 (D9): anchors the served compression lost (within the guard allowance) —
        # the caller persists these as content_risk so the loss is never silent.
        "guard_missing_anchors": guard_missing_anchors[:16],
    }
    return compressed_messages, metrics


def _keep_schedule(target_rate: float) -> list[float]:
    """Keep-ratios to try, from the configured (possibly aggressive) target up toward near-1.0.
    The guard rejects a step that loses meaning, so we back off (keep more) and retry."""
    start = max(_PROSE_KEEP_FLOOR, min(0.95, target_rate))
    steps: list[float] = []
    keep = start
    while keep < 0.95:
        steps.append(round(keep, 3))
        keep += 0.15
    steps.append(0.95)
    return steps


def _structured_compress(
    text: str,
    config: ByteCompressionConfig,
    query_terms: tuple[str, ...],
    *,
    model: Any | None = None,
    decision_sink: list[dict[str, Any]] | None = None,
    use_pruner: bool = True,
) -> tuple[str, tuple[str, ...]]:
    """Compress only the natural-language spans (code/JSON/tables/URLs are protected by the
    segmenter and re-emitted verbatim in place), validating each attempt with the faithfulness
    guard and backing off until it holds. Falls back to the original if nothing clears.

    A learned keep/drop model (C3), when supplied, ranks sentences by ``1 - P(drop)``; otherwise the
    pure-Python heuristic ranks them. When ``decision_sink`` is given, the per-sentence features and
    keep/drop outcome of the WINNING (guard-passing) attempt are appended for training telemetry."""
    spans = segment(text)
    force = tuple(config.force_tokens)

    def counter(value: str) -> int:
        return _count(value, config)

    # C4: optional local ONNX pruner (vendored Byte asset, lazy import). When present it prunes the
    # prose span; otherwise it returns None and we use the pure-Python extractive scorer. The
    # faithfulness guard below validates either result, so on-by-default stays safe with no model.
    from .local import prune as _local_prune

    score_fn = None
    if model is not None:
        from .learned import drop_probability

        def score_fn(feats: dict[str, float]) -> float:  # learned keep-value: lower drop => keep
            return 1.0 - drop_probability(model, feats)

    for keep in _keep_schedule(config.target_rate):
        # Decisions are collected per attempt and only committed to the sink once an attempt clears
        # the faithfulness guard, so telemetry reflects what was actually served, not a backed-off try.
        iter_decisions: list[dict[str, Any]] | None = [] if decision_sink is not None else None

        def _compress_span(prose: str, _keep: float = keep, _dec: list[dict[str, Any]] | None = iter_decisions) -> str:
            normalized = re.sub(r"\n{3,}", "\n\n", prose)  # collapse runaway blank lines (prose only)
            pruned = _local_prune(normalized, target_keep=_keep, model_ref=config.model_ref) if use_pruner else None
            if pruned is not None:
                return pruned
            return compress_prose(normalized, query_terms=query_terms, force_terms=force, target_keep=_keep, count_tokens=counter, score_fn=score_fn, decisions=_dec)

        candidate = recompose(spans, _compress_span)
        verdict = faithfulness(text, candidate, min_keep_ratio=_PROSE_KEEP_FLOOR, count_tokens=counter)
        if verdict.ok:
            if decision_sink is not None and iter_decisions:
                decision_sink.extend(iter_decisions)
            return candidate, tuple(verdict.missing)
    return text, ()  # no faithful compression found — keep the original rather than risk meaning loss


def _clamp_rate(value: float) -> float:
    return max(0.05, min(1.0, float(value)))


def _ratio(original: int, compressed: int) -> float:
    if compressed <= 0:
        return 1.0
    return round(max(1.0, original / compressed), 5)


def _result(profile_slug: str, status: str, original: str, compressed: str, original_tokens: int, started: float, config: ByteCompressionConfig, *, guard_missing: tuple[str, ...] = ()) -> ByteCompressionResult:
    compressed_tokens = _count(compressed, config)
    return ByteCompressionResult(
        profile_slug=profile_slug,
        status=status,
        original_text=original,
        compressed_text=compressed,
        original_tokens=original_tokens,
        compressed_tokens=compressed_tokens,
        compression_ratio=_ratio(original_tokens, compressed_tokens),
        saved_tokens=max(0, original_tokens - compressed_tokens),
        latency_ms=int((time.perf_counter() - started) * 1000),
        guard_missing=guard_missing,
    )
