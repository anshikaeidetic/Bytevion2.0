from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class SkeletonPolicy:
    enabled: bool
    reason: str = ""

    @staticmethod
    def for_request(*, intent_class: str, preset: str, is_stream: bool, prompt_tokens: int, estimated_output: int) -> SkeletonPolicy:
        if is_stream:
            return SkeletonPolicy(False, "streaming")
        if preset == "reliability_first":
            return SkeletonPolicy(False, "reliability_first")
        if intent_class not in {"full_generation", "analysis"}:
            return SkeletonPolicy(False, f"intent_{intent_class}")
        if estimated_output < 1000:
            return SkeletonPolicy(False, "output_too_short")
        return SkeletonPolicy(True)

    def as_dict(self) -> dict[str, Any]:
        return {"enabled": self.enabled, "reason": self.reason}


_SKELETON_PROMPT = "List only the section headings (numbered, no content) for a comprehensive answer to the user's question. Output ONLY the numbered list, nothing else."


def _parse_skeleton(text: str) -> list[str]:
    sections: list[str] = []
    for line in text.strip().splitlines():
        cleaned = re.sub(r"^\d+[\.\)]\s*", "", line.strip())
        if cleaned and len(cleaned) < 200:
            sections.append(cleaned)
    return sections[:12] if sections else []


def _section_prompt(original_prompt: str, section: str, section_index: int, total: int) -> str:
    return f"Write section {section_index + 1}/{total}: \"{section}\"\n\nOriginal question: {original_prompt}\n\nWrite ONLY the content for this section. Do not include the section heading."


async def generate_skeleton(
    prompt: str,
    messages: list[dict[str, Any]],
    payload: dict[str, Any],
    complete_fn: Callable[[dict[str, Any], float], Awaitable[Any]],
    timeout: float = 30.0,
) -> list[str]:
    skeleton_payload = {**payload, "messages": [*messages, {"role": "user", "content": _SKELETON_PROMPT}], "max_tokens": 256, "temperature": 0.3, "stream": False}
    result = await complete_fn(skeleton_payload, timeout)
    return _parse_skeleton(result.content)


async def generate_sections(
    prompt: str,
    sections: list[str],
    payload: dict[str, Any],
    complete_fn: Callable[[dict[str, Any], float], Awaitable[Any]],
    *,
    max_tokens_per_section: int = 800,
    timeout: float = 45.0,
) -> list[tuple[str, str, dict[str, Any]]]:
    async def _gen(idx: int, section: str) -> tuple[str, str, dict[str, Any]]:
        section_payload = {**payload, "messages": [{"role": "user", "content": _section_prompt(prompt, section, idx, len(sections))}], "max_tokens": max_tokens_per_section, "stream": False}
        result = await complete_fn(section_payload, timeout)
        return section, result.content, dict(result.usage)
    results = await asyncio.gather(*[_gen(i, s) for i, s in enumerate(sections)], return_exceptions=True)
    completed = [r for r in results if isinstance(r, tuple)]
    if len(completed) != len(sections):
        return []
    return completed


def assemble_response(sections: list[tuple[str, str, dict[str, Any]]]) -> tuple[str, dict[str, Any]]:
    parts: list[str] = []
    total_in, total_out = 0, 0
    for heading, content, usage in sections:
        parts.append(f"## {heading}\n\n{content.strip()}")
        total_in += int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        total_out += int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    return "\n\n".join(parts), {"prompt_tokens": total_in, "completion_tokens": total_out, "tokens_in": total_in, "tokens_out": total_out, "finish_reason": "stop"}


def estimated_output_tokens(intent_class: str, prompt_tokens: int, preset: str) -> int:
    if intent_class == "full_generation":
        base = max(800, min(4096, int(prompt_tokens * 1.5)))
        return base if preset not in {"max_savings", "maximum"} else int(base * 0.6)
    if intent_class == "analysis":
        return max(600, min(2048, int(prompt_tokens * 0.8)))
    return max(200, min(1024, int(prompt_tokens * 0.5)))
