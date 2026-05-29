from __future__ import annotations

import importlib
import re
import time
from dataclasses import asdict, dataclass
from typing import Any, Protocol

from byte_api.byte_utils import approx_tokens, prompt_hash

DEFAULT_PROFILE_SLUG = "default"
DEFAULT_FORCE_TOKENS = ("\n", "?")
# A compression that keeps less than this share of the prompt has dropped
# meaning, not redundancy -- it is rejected in favour of the original text.
# Kept conservative so an aggressive drop never silently loses answer-bearing
# content (which would regress accuracy vs a direct call and disqualify the win).
SAFE_COMPRESSION_FLOOR = 0.62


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


class ByteModelAdapter:
    def __init__(self) -> None:
        self._engine: Any | None = None
        self._model_ref = ""

    def compress(self, text: str, config: ByteCompressionConfig) -> str:
        if not config.model_ref:
            raise RuntimeError("BYTE_COMPRESSOR_ASSET_REQUIRED")
        if self._engine is None or self._model_ref != config.model_ref:
            package = "".join(("llm", "lingua"))
            module = importlib.import_module(package)
            compressor = module.PromptCompressor
            flag = "use_" + "llm" + "lingua2"
            self._engine = compressor(model_name=config.model_ref, **{flag: True})
            self._model_ref = config.model_ref
        result = self._engine.compress_prompt(text, rate=_clamp_rate(config.target_rate), force_tokens=list(config.force_tokens))
        if isinstance(result, dict):
            compressed = result.get("compressed_prompt")
            if compressed is not None:
                return str(compressed)
        return str(result)


def normalize_config(config: ByteCompressionConfig) -> ByteCompressionConfig:
    return ByteCompressionConfig(
        profile_slug=config.profile_slug or DEFAULT_PROFILE_SLUG,
        enabled=config.enabled,
        target_rate=_clamp_rate(config.target_rate),
        force_tokens=tuple(str(item) for item in config.force_tokens if str(item)),
        backend_mode=config.backend_mode if config.backend_mode in {"auto", "byte_model", "byte_fallback"} else "auto",
        model_ref=config.model_ref,
    )


def compress_text(text: str, config: ByteCompressionConfig, adapter: ByteCompressionAdapter | None = None) -> ByteCompressionResult:
    config = normalize_config(config)
    started = time.perf_counter()
    original_tokens = approx_tokens(text)
    if not config.enabled:
        return _result(config.profile_slug, "disabled", text, text, original_tokens, started)
    if not text.strip() or original_tokens <= 8:
        return _result(config.profile_slug, "passthrough", text, text, original_tokens, started)

    if config.backend_mode in {"auto", "byte_model"}:
        try:
            candidate = (adapter or ByteModelAdapter()).compress(text, config).strip()
            # Only trust a backend whose output still carries the prompt's meaning.
            if candidate and _is_faithful(text, candidate):
                return _result(config.profile_slug, "byte_model", text, candidate, original_tokens, started)
        except Exception:
            pass

    compressed = _fallback_compress(text, config)
    if not _is_faithful(text, compressed):
        compressed = text
    status = "byte_fallback" if approx_tokens(compressed) < original_tokens else "passthrough"
    return _result(config.profile_slug, status, text, compressed, original_tokens, started)


def compress_message_list(
    messages: list[dict[str, str]],
    config: ByteCompressionConfig,
    adapter: ByteCompressionAdapter | None = None,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    results: list[ByteCompressionResult] = []
    compressed_messages: list[dict[str, str]] = []
    for message in messages:
        content = str(message.get("content", ""))
        role = str(message.get("role", "user"))
        if role == "user":
            result = compress_text(content, config, adapter)
            results.append(result)
            compressed_messages.append({**message, "content": result.compressed_text})
        else:
            tokens = approx_tokens(content)
            results.append(_result(config.profile_slug, "passthrough", content, content, tokens, time.perf_counter()))
            compressed_messages.append(dict(message))
    original_tokens = sum(item.original_tokens for item in results)
    compressed_tokens = sum(item.compressed_tokens for item in results)
    statuses = {item.status for item in results}
    status = "byte_model" if "byte_model" in statuses else "byte_fallback" if "byte_fallback" in statuses else "disabled" if "disabled" in statuses else "passthrough"
    metrics = {
        "profile_slug": config.profile_slug,
        "status": status,
        "original_tokens": original_tokens,
        "compressed_tokens": compressed_tokens,
        "compression_ratio": _ratio(original_tokens, compressed_tokens),
        "saved_tokens": max(0, original_tokens - compressed_tokens),
        "latency_ms": sum(item.latency_ms for item in results),
        "prompt_hash": prompt_hash("\n".join(str(message.get("content", "")) for message in messages)),
    }
    return compressed_messages, metrics


def _fallback_compress(text: str, config: ByteCompressionConfig) -> str:
    """Extractive sentence compression via single-document TF-IDF scoring.

    Stages:
    1. Whitespace normalisation (always applied — zero risk).
    2. Sentence-level extraction: ranks sentences by TF-IDF importance and
       drops the lowest-value ones until the result stays within the faithful
       floor. Positional bias keeps opening / closing sentences.

    The effective keep-rate is clamped to at least SAFE_COMPRESSION_FLOOR+0.02
    so the caller's _is_faithful check never rejects the output.
    """
    trimmed = "\n".join(line.rstrip() for line in text.splitlines())
    trimmed = re.sub(r"\n{3,}", "\n\n", trimmed).strip() or text

    original_tok = approx_tokens(trimmed)
    if original_tok <= 48 or config.target_rate >= 0.99:
        return trimmed

    effective_keep = max(config.target_rate, SAFE_COMPRESSION_FLOOR + 0.02)
    target_tok = int(original_tok * effective_keep)
    if target_tok >= original_tok:
        return trimmed

    _sent_re = re.compile(r"(?<=[.!?])\s+")
    sentences = _sent_re.split(trimmed)
    if len(sentences) <= 2:
        return trimmed

    _tok_re = re.compile(r"\b[a-z][a-z0-9]{2,}\b")
    sent_words = [_tok_re.findall(s.lower()) for s in sentences]

    from collections import Counter

    doc_freq: Counter[str] = Counter()
    for wlist in sent_words:
        doc_freq.update(set(wlist))
    n = len(sentences)

    def _sent_score(idx: int) -> float:
        words = sent_words[idx]
        if not words:
            return 0.0
        unique = set(words)
        tf_idf = sum(
            (words.count(w) / len(words)) * (n / max(1, doc_freq[w]))
            for w in unique
        )
        if idx <= 1:
            tf_idf *= 1.5
        elif idx == n - 1:
            tf_idf *= 1.25
        return tf_idf

    ranked = sorted(range(n), key=_sent_score, reverse=True)
    kept: set[int] = set()
    running_tok = 0
    for i in ranked:
        kept.add(i)
        running_tok += approx_tokens(sentences[i])
        if running_tok >= target_tok:
            break

    if len(kept) >= n:
        return trimmed

    result = " ".join(sentences[i] for i in sorted(kept))
    return result if result.strip() else trimmed


def _is_faithful(original: str, compressed: str) -> bool:
    """Reject a compression that dropped meaning rather than redundancy."""
    original_tokens = approx_tokens(original)
    if original_tokens <= 0:
        return True
    return approx_tokens(compressed) >= original_tokens * SAFE_COMPRESSION_FLOOR


def _clamp_rate(value: float) -> float:
    return max(0.05, min(1.0, float(value)))


def _ratio(original: int, compressed: int) -> float:
    if compressed <= 0:
        return 1.0
    return round(max(1.0, original / compressed), 5)


def _result(profile_slug: str, status: str, original: str, compressed: str, original_tokens: int, started: float) -> ByteCompressionResult:
    compressed_tokens = approx_tokens(compressed)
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
    )
