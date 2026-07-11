from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any


def _message_value(message: Any, key: str, default: Any = None) -> Any:
    if isinstance(message, dict):
        return message.get(key, default)
    return getattr(message, key, default)


def has_tool_history(messages: Sequence[Any]) -> bool:
    return any(
        str(_message_value(message, "role", "") or "") == "tool"
        or bool(_message_value(message, "tool_calls"))
        for message in messages
    )


def _request_text_and_modality(messages: Sequence[Any]) -> tuple[str, str]:
    text_parts: list[str] = []
    modality = "text"
    for message in messages:
        text_parts.append(str(_message_value(message, "content", "") or ""))
        if getattr(message, "_byte_images", None):
            modality = "image"
    return "\n".join(text_parts).lower(), modality


def classify_workload(request: Any, *, api_surface: str) -> tuple[str, str]:
    if api_surface == "embeddings":
        return "embeddings", "text"
    metadata = getattr(request, "metadata", None) or {}
    messages = getattr(request, "messages", None) or []
    tools = getattr(request, "tools", None) or []
    text, modality = _request_text_and_modality(messages)
    if metadata.get("byte_video_frames"):
        modality = "video"
    elif metadata.get("byte_audio") or metadata.get("audio_attachment"):
        modality = "audio"
    if tools or has_tool_history(messages):
        return "agent_tools", modality
    if metadata.get("rag_chunks") or re.search(r"\bcitation|sources?|retriev|rag\b", text):
        return "rag", modality
    if getattr(request, "response_format", None):
        return "structured_output", modality
    if re.search(r"\b(diff|patch|compile|tests?|function|class|repository|code)\b", text):
        return "coding", modality
    if re.search(r"\b(calculate|equation|numeric|percentage|sum|average)\b", text):
        return "numeric", modality
    if modality != "text":
        return f"{modality}_understanding", modality
    return "general", modality


def canonical_api_surface(surface: str, *, stream: bool = False) -> str:
    _ = stream
    value = str(surface or "").lower()
    if "embedding" in value:
        return "embeddings"
    if "response" in value:
        return "responses"
    if "message" in value:
        return "messages"
    if "batch" in value:
        return "batch"
    if "completion" in value and "chat" not in value and "compatible" not in value:
        return "completions"
    return "chat"


def context_size_bucket(tokens: int) -> str:
    value = max(0, int(tokens))
    if value < 2_048:
        return "context_lt2k"
    if value < 8_192:
        return "context_2k_8k"
    if value < 32_768:
        return "context_8k_32k"
    if value < 131_072:
        return "context_32k_128k"
    return "context_gte128k"
