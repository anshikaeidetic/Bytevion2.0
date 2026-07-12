from __future__ import annotations

import copy
import time
from collections import Counter
from typing import Any

from .content_identity import canonical_digest, canonical_json
from .exact_optimization import MethodEffect, estimated_tokens


def _schema_nodes(value: Any) -> Counter[str]:
    counts: Counter[str] = Counter()

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            counts[canonical_digest(node)] += 1
            for child in node.values():
                walk(child)
        elif isinstance(node, list):
            for child in node:
                walk(child)

    walk(value)
    return counts


def _factor_schema(schema: dict[str, Any]) -> tuple[dict[str, Any], int, bool]:
    original = copy.deepcopy(schema)
    counts = _schema_nodes(original)
    candidates: dict[str, dict[str, Any]] = {}

    def collect(node: Any, *, root: bool = False) -> None:
        if isinstance(node, dict):
            digest = canonical_digest(node)
            if (
                not root
                and counts[digest] > 1
                and "$ref" not in node
                and len(canonical_json(node)) >= 48
            ):
                candidates[digest] = copy.deepcopy(node)
            for value in node.values():
                collect(value)
        elif isinstance(node, list):
            for value in node:
                collect(value)

    collect(original, root=True)
    if not candidates:
        return original, 0, True

    names = {digest: f"byte_{digest[:12]}" for digest in sorted(candidates)}

    def replace(node: Any, *, protected_digest: str = "") -> Any:
        if isinstance(node, dict):
            digest = canonical_digest(node)
            if digest in names and digest != protected_digest:
                return {"$ref": f"#/$defs/{names[digest]}"}
            return {
                key: replace(value, protected_digest=protected_digest)
                for key, value in node.items()
            }
        if isinstance(node, list):
            return [replace(value, protected_digest=protected_digest) for value in node]
        return node

    factored = replace(original)
    defs = dict(factored.get("$defs") or {})
    for digest, value in candidates.items():
        defs[names[digest]] = replace(value, protected_digest=digest)
    factored["$defs"] = defs

    def resolve(node: Any, root: dict[str, Any]) -> Any:
        if isinstance(node, dict) and set(node) == {"$ref"}:
            ref = str(node["$ref"])
            prefix = "#/$defs/"
            if not ref.startswith(prefix):
                return node
            target = root.get("$defs", {}).get(ref[len(prefix) :])
            return resolve(target, root)
        if isinstance(node, dict):
            return {
                key: resolve(value, root)
                for key, value in node.items()
                if key != "$defs"
            }
        if isinstance(node, list):
            return [resolve(value, root) for value in node]
        return node

    reconstructed = resolve(factored, factored)
    verified = canonical_json(reconstructed) == canonical_json(original)
    saved = max(0, estimated_tokens(original) - estimated_tokens(factored))
    return (factored if verified and saved > 0 else original), saved, verified


def _tool_function(tool: dict[str, Any]) -> dict[str, Any] | None:
    if isinstance(tool.get("function"), dict):
        return tool["function"]
    if tool.get("name"):
        return tool
    return None


def apply_tool_graph(
    payload: dict[str, Any],
    effect: MethodEffect,
    *,
    api_surface: str,
    capabilities: dict[str, Any],
) -> bool:
    started = time.perf_counter()
    tools = payload.get("tools")
    if not isinstance(tools, list) or len(tools) < 2:
        effect.reason = "tool_graph_requires_multiple_tools"
        effect.overhead_ms = (time.perf_counter() - started) * 1000.0
        return False

    direct = copy.deepcopy(tools)
    nodes = _schema_nodes(direct)
    schema_tokens_removed = 0
    verified_reconstructions = 0
    if capabilities.get("schema_ref_support"):
        for tool in tools:
            function = _tool_function(tool) if isinstance(tool, dict) else None
            if function is None or not isinstance(function.get("parameters"), dict):
                continue
            factored, saved, verified = _factor_schema(function["parameters"])
            if verified:
                verified_reconstructions += 1
            if saved > 0:
                function["parameters"] = factored
                schema_tokens_removed += saved
    deferred = 0
    native_search = bool(capabilities.get("native_tool_search"))
    if native_search:
        hot_count = min(5, max(1, int(capabilities.get("eager_tool_count") or 3)))
        for index, tool in enumerate(tools):
            function = _tool_function(tool) if isinstance(tool, dict) else None
            if function is None or index < hot_count:
                continue
            function["defer_loading"] = True
            deferred += 1
        payload["byte_tool_search_enabled"] = deferred > 0

    effect.applied = deferred > 0 or schema_tokens_removed > 0
    effect.reason = (
        "schema_dag_and_native_deferred_loading"
        if deferred > 0 and schema_tokens_removed > 0
        else "schema_dag_factoring"
        if schema_tokens_removed > 0
        else "native_deferred_tool_loading"
        if effect.applied
        else "no_certified_tool_graph_opportunity"
    )
    effect.measurement_basis = "paired_certified" if effect.applied else "none"
    before_tokens = estimated_tokens(direct)
    after_tokens = estimated_tokens(tools)
    effect.physical_input_tokens_removed = max(
        schema_tokens_removed,
        before_tokens - after_tokens,
    )
    effect.overhead_ms = (time.perf_counter() - started) * 1000.0
    effect.telemetry = {
        "api_surface": api_surface,
        "schema_nodes": len(nodes),
        "repeated_schema_nodes": sum(1 for count in nodes.values() if count > 1),
        "tool_count": len(tools),
        "deferred_tools": deferred,
        "schema_tokens_removed": effect.physical_input_tokens_removed,
        "verified_reconstructions": verified_reconstructions,
        "direct_schema_digest": canonical_digest(direct),
        "tool_names_preserved": [
            str((_tool_function(tool) or {}).get("name") or "")
            for tool in tools
            if isinstance(tool, dict)
        ]
        == [
            str((_tool_function(tool) or {}).get("name") or "")
            for tool in direct
            if isinstance(tool, dict)
        ],
    }
    return effect.applied
