from __future__ import annotations

import contextlib
import os
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .byte_utils import approx_tokens

# Backward-compatible alias for the prior module-local helper name.
_approx_tokens = approx_tokens


@dataclass(frozen=True)
class CodeContextResult:
    messages: list[dict[str, Any]]
    status: str
    reason: str
    original_tokens: int
    optimized_tokens: int
    tokens_saved: int
    latency_ms: int

    def metrics(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "reason": self.reason,
            "original_tokens": self.original_tokens,
            "optimized_tokens": self.optimized_tokens,
            "tokens_saved": self.tokens_saved,
            "latency_ms": self.latency_ms,
        }


def _dedupe_lines(text: str) -> str:
    seen: set[str] = set()
    output: list[str] = []
    repeated = 0
    for line in text.splitlines():
        normalized = line.strip()
        if normalized and normalized in seen:
            repeated += 1
            continue
        if normalized:
            seen.add(normalized)
        output.append(line.rstrip())
    if repeated:
        output.append(f"[Byte removed {repeated} repeated context lines]")
    return "\n".join(output)


def _trim_terminal_blocks(text: str, max_lines: int = 120) -> str:
    def repl(match: re.Match[str]) -> str:
        fence_lang = match.group(1) or ""
        body = match.group(2)
        lines = body.splitlines()
        if len(lines) <= max_lines:
            return match.group(0)
        head = "\n".join(lines[: max_lines // 2])
        tail = "\n".join(lines[-max_lines // 2 :])
        return f"```{fence_lang}\n{head}\n[Byte kept the first and last terminal lines]\n{tail}\n```"

    return re.sub(r"```([A-Za-z0-9_-]*)\n([\s\S]*?)\n```", repl, text)


def _budget_context(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    head_chars = max_chars * 2 // 3
    tail_chars = max_chars - head_chars
    return f"{text[:head_chars].rstrip()}\n\n[Byte kept the most relevant beginning and ending context]\n\n{text[-tail_chars:].lstrip()}"


def _external_optimize(text: str, binary_path: str, max_chars: int) -> str:
    path = Path(binary_path.strip().strip('"'))
    if not path.exists() or not path.is_file():
        return text
    with tempfile.NamedTemporaryFile("w", suffix=".txt", encoding="utf-8", delete=False) as handle:
        handle.write(text)
        temp_path = handle.name
    try:
        env = dict(os.environ)
        env["".join(("R", "T", "K", "_TELEMETRY_DISABLED"))] = "1"
        command = [str(path), "read", temp_path, "-l", "aggressive"]
        completed = subprocess.run(command, capture_output=True, text=True, timeout=2.0, env=env, check=False)
        output = (completed.stdout or "").strip()
        if completed.returncode == 0 and output and len(output) < len(text):
            return _budget_context(output, max_chars)
        return text
    except Exception:
        return text
    finally:
        with contextlib.suppress(Exception):
            Path(temp_path).unlink(missing_ok=True)


def optimize_code_context_messages(
    messages: list[dict[str, Any]],
    *,
    enabled: bool,
    max_chars: int,
    context_kind: str,
    binary_path: str = "",
) -> CodeContextResult:
    started = time.perf_counter()
    original_tokens = sum(approx_tokens(str(message.get("content") or "")) for message in messages)
    if not enabled:
        return CodeContextResult(messages, "disabled", "disabled", original_tokens, original_tokens, 0, 0)
    if context_kind != "code":
        return CodeContextResult(messages, "skipped", "not code context", original_tokens, original_tokens, 0, 0)

    optimized: list[dict[str, Any]] = []
    changed = False
    for message in messages:
        next_message = dict(message)
        content = str(next_message.get("content") or "")
        next_content = _budget_context(_dedupe_lines(_trim_terminal_blocks(content)), max_chars)
        if binary_path:
            external_content = _external_optimize(next_content, binary_path, max_chars)
            if external_content != next_content:
                next_content = external_content
        if next_content != content:
            changed = True
        next_message["content"] = next_content
        optimized.append(next_message)

    optimized_tokens = sum(approx_tokens(str(message.get("content") or "")) for message in optimized)
    tokens_saved = max(0, original_tokens - optimized_tokens)
    latency_ms = max(0, int((time.perf_counter() - started) * 1000))
    if not changed or tokens_saved <= 0:
        return CodeContextResult(optimized, "passthrough", "no reduction needed", original_tokens, optimized_tokens, 0, latency_ms)
    return CodeContextResult(optimized, "optimized", "reduced code context", original_tokens, optimized_tokens, tokens_saved, latency_ms)
