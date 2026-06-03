from __future__ import annotations

import os

import byte_api.services as svc
from byte_api.config import get_settings


def _set_mode(mode: str) -> None:
    os.environ["BYTE_OUTPUT_STRUCTURED_DECODING_MODE"] = mode
    get_settings.cache_clear()


def test_structured_decoding_active_shapeless_schema_falls_back_to_json_object() -> None:
    """A structured intent with no caller schema yields the shapeless Byte default ({"type":"object"}).
    On a strict-capable OpenAI model the active emit must NOT send it as a strict json_schema (OpenAI
    rejects a non-strict-shaped schema with a 400) but fall back to the json_object floor -- valid JSON,
    no 400. This is the never-worse guard on the active enforcement path."""
    _set_mode("active")
    try:
        payload: dict = {"model_ref": "gpt-4o", "adapter_profile": "byte_compatible",
                         "messages": [{"role": "user", "content": "give me the structured data"}]}
        capability = {"family": "compatible", "supports_json_schema_strict": True, "supports_json_object": True}
        optimizations: dict = {}
        svc._apply_structured_decoding(payload, capability, optimizations, "structured_output")
        rf = payload.get("response_format")
        assert isinstance(rf, dict) and rf.get("type") == "json_object", rf
        assert optimizations["constrained_decoding_metrics"]["enforcement"] == "json_object"
    finally:
        _set_mode("shadow")


def test_structured_decoding_active_strict_shaped_schema_emits_strict() -> None:
    """A strict-shaped schema (object + properties + additionalProperties:false + all-required), supplied
    via a single tool's parameters, IS emitted as a strict json_schema on a strict-capable model."""
    _set_mode("active")
    try:
        strict_schema = {"type": "object", "properties": {"label": {"type": "string"}},
                         "required": ["label"], "additionalProperties": False}
        payload: dict = {"model_ref": "gpt-4o", "adapter_profile": "byte_compatible",
                         "messages": [{"role": "user", "content": "classify"}],
                         "tools": [{"type": "function", "function": {"name": "x", "parameters": strict_schema}}]}
        capability = {"family": "compatible", "supports_json_schema_strict": True, "supports_json_object": True}
        optimizations: dict = {}
        svc._apply_structured_decoding(payload, capability, optimizations, "structured_output")
        rf = payload.get("response_format")
        assert isinstance(rf, dict) and rf.get("type") == "json_schema", rf
        assert rf["json_schema"]["strict"] is True
    finally:
        _set_mode("shadow")


def test_structured_decoding_active_free_text_intent_untouched() -> None:
    """Never-worse: a free-text intent with no caller response_format is NOT touched in active mode."""
    _set_mode("active")
    try:
        payload: dict = {"model_ref": "gpt-4o", "adapter_profile": "byte_compatible",
                         "messages": [{"role": "user", "content": "explain recursion"}]}
        before = dict(payload)
        svc._apply_structured_decoding(payload, {"family": "compatible", "supports_json_schema_strict": True}, {}, "explanation")
        assert payload == before
    finally:
        _set_mode("shadow")
