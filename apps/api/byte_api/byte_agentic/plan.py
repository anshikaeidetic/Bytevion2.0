"""Turn-level call planning for the Byte agentic loop.

A single model turn can emit several tool calls. Most are independent and already run as
one parallel batch. Some, though, are *chained*: a later call wants a value produced by an
earlier call in the same turn, referenced as ``$<call_id>`` or ``${<call_id>}`` inside its
JSON arguments. ``build_call_dag`` reads those references and groups the turn's calls into
ordered dependency layers so the loop can run each layer, feed results forward, then run the
next layer.

This module is pure and deterministic: no I/O, no awaits, and it never raises. Any input it
cannot reason about safely — malformed references, cycles, self-references, or a dependency
chain deeper than a small cap — collapses to a single flat layer ``[list(tool_calls)]``,
which is exactly what the loop does today (run everything in one batch). That makes the
planner strictly never-worse: enabling it can only *add* ordering, never lose a call.
"""

from __future__ import annotations

import json
import re
from typing import Any

# References look like ``$c1`` or ``${c1}``. A bare ``$id`` id is word characters only
# (letters, digits, underscore) so it can't accidentally swallow surrounding punctuation
# such as the hyphen in ``prefix-$c1-suffix``; the braced ``${id}`` form additionally
# allows ``-`` because its boundary is explicit. These line up with the call ids providers
# actually mint. A bare ``$`` with no id, or anything else, simply yields no reference.
_REF_RE = re.compile(r"\$\{([\w-]+)\}|\$(\w+)")

# Hard cap on dependency depth. A turn realistically chains a couple of calls; anything
# deeper is almost certainly a mistake (or an attempt to make the planner loop), so we bail
# to the flat layer instead of trying to honour it.
_MAX_DEPTH = 6


def _arg_obj(call: dict[str, Any]) -> Any:
    """Pull a call's arguments as a Python object. Arguments arrive as a JSON string or an
    already-decoded dict; anything unparseable becomes ``None`` (no references found)."""
    fn = call.get("function") if isinstance(call.get("function"), dict) else {}
    raw = fn.get("arguments")
    if isinstance(raw, dict | list):
        return raw
    if isinstance(raw, str):
        try:
            return json.loads(raw or "null")
        except Exception:
            return None
    return None


def _scan_refs(node: Any, into: set[str]) -> None:
    """Recursively collect every ``$id`` / ``${id}`` reference found in string *values* of a
    decoded arguments object. Keys are not scanned — only the data a tool would consume."""
    if isinstance(node, str):
        for braced, bare in _REF_RE.findall(node):
            ref = braced or bare
            if ref:
                into.add(ref)
    elif isinstance(node, dict):
        for value in node.values():
            _scan_refs(value, into)
    elif isinstance(node, list | tuple):
        for value in node:
            _scan_refs(value, into)


def _flat(tool_calls: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """The never-worse fallback: one layer holding every call, in original order."""
    return [list(tool_calls)]


def build_call_dag(tool_calls: list[dict]) -> list[list[dict]]:
    """Group one turn's ``tool_calls`` into ordered dependency layers.

    Each call's ``function.arguments`` is parsed (JSON string or dict) and scanned for
    ``$<call_id>`` / ``${<call_id>}`` references to *other* calls in the same turn. Layer 0
    holds calls that reference nothing in-turn; every later layer holds calls whose
    in-turn references all resolve to calls in strictly earlier layers. Calls within a
    layer are mutually independent and safe to run concurrently. Original order is
    preserved within each layer.

    Falls back to a single flat layer ``[list(tool_calls)]`` whenever the references are
    malformed, cyclic, self-referential, point at an unknown id, or would push the
    dependency depth past a small cap. Pure, deterministic, no I/O; never raises.
    """
    try:
        calls = [c for c in tool_calls if isinstance(c, dict)]
        # If filtering dropped anything, the turn is shaped oddly — don't try to plan it.
        if len(calls) != len(tool_calls):
            return _flat(tool_calls)
        if len(calls) <= 1:
            return _flat(tool_calls)

        # Map each call id to its call. Missing or duplicate ids make dependency resolution
        # ambiguous, so we decline to plan and fall back.
        ids: list[str] = []
        for call in calls:
            cid = call.get("id")
            if not isinstance(cid, str) or not cid:
                return _flat(tool_calls)
            ids.append(cid)
        id_set = set(ids)
        if len(id_set) != len(ids):
            return _flat(tool_calls)

        # Build the in-turn dependency set for each call. References that don't name another
        # call in *this* turn (e.g. external placeholders) are ignored — they aren't our
        # ordering concern. A self-reference is nonsensical, so we fall back on it.
        deps: dict[str, set[str]] = {}
        for call in calls:
            cid = str(call["id"])
            found: set[str] = set()
            _scan_refs(_arg_obj(call), found)
            in_turn = {ref for ref in found if ref in id_set}
            if cid in in_turn:
                return _flat(tool_calls)
            deps[cid] = in_turn

        # Kahn-style layering: each round emits the calls whose dependencies are all already
        # placed. If a round places nothing while calls remain, there's a cycle -> fall back.
        # The depth cap guards against pathological chains.
        placed: set[str] = set()
        layers: list[list[dict[str, Any]]] = []
        remaining = list(calls)
        depth = 0
        while remaining:
            depth += 1
            if depth > _MAX_DEPTH:
                return _flat(tool_calls)
            ready = [c for c in remaining if deps[str(c["id"])] <= placed]
            if not ready:
                # Nothing newly satisfiable but work remains => cycle or dangling dep.
                return _flat(tool_calls)
            layers.append(ready)
            placed.update(str(c["id"]) for c in ready)
            ready_ids = {id(c) for c in ready}
            remaining = [c for c in remaining if id(c) not in ready_ids]
        return layers
    except Exception:
        # Absolute backstop: any unforeseen shape collapses to today's behaviour.
        return _flat(tool_calls)
