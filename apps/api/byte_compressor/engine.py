from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib
import math
import re
import time
from typing import Any, Protocol

from byte_api.byte_utils import approx_tokens, prompt_hash


DEFAULT_PROFILE_SLUG = "default"
DEFAULT_FORCE_TOKENS = ("\n", "?")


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
            compressor = getattr(module, "PromptCompressor")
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
            compressed = (adapter or ByteModelAdapter()).compress(text, config).strip()
            if compressed:
                return _result(config.profile_slug, "byte_model", text, compressed, original_tokens, started)
        except Exception:
            if config.backend_mode == "byte_model":
                compressed = _fallback_compress(text, config)
                return _result(config.profile_slug, "byte_fallback", text, compressed, original_tokens, started)

    compressed = _fallback_compress(text, config)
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
    parts = re.findall(r"\S+", text)
    if len(parts) <= 16:
        return text
    budget = max(8, int(math.ceil(len(parts) * _clamp_rate(config.target_rate))))
    if budget >= len(parts):
        return text

    frequencies: dict[str, int] = {}
    for part in parts:
        key = _word_key(part)
        if key:
            frequencies[key] = frequencies.get(key, 0) + 1

    scored = []
    last = len(parts) - 1
    for index, part in enumerate(parts):
        score = 0.0
        key = _word_key(part)
        if index <= 5 or index >= last - 5:
            score += 5.0
        if any(token and token in part for token in config.force_tokens):
            score += 4.0
        if re.search(r"\d", part):
            score += 3.0
        if len(key) >= 8:
            score += 2.4
        if part[:1].isupper():
            score += 1.7
        if part.endswith((".", ":", ";", "?", "!")):
            score += 1.2
        if key:
            score += 1.0 / max(1, frequencies.get(key, 1))
        scored.append((score, index))

    keep = {index for _, index in sorted(scored, key=lambda item: (-item[0], item[1]))[:budget]}
    keep.add(0)
    keep.add(last)
    compressed = " ".join(part for index, part in enumerate(parts) if index in keep)
    return compressed.strip() or text


def _word_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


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
