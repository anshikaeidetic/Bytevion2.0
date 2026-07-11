from __future__ import annotations

import difflib
import hashlib
import json
import re
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

_HUNK_HEADER = re.compile(
    r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@"
)
_PATH_ARGUMENTS = (
    "path",
    "file_path",
    "filepath",
    "absolute_path",
    "filename",
    "file",
    "uri",
    "directory",
    "cwd",
)
_COMMAND_ARGUMENTS = ("command", "cmd", "query", "pattern")
_STATEFUL_TOOL_MARKERS = (
    "read",
    "file",
    "list",
    "search",
    "grep",
    "shell",
    "command",
    "terminal",
    "diagnostic",
    "test",
    "build",
    "compile",
)
_INVARIANT_ATOM = re.compile(
    r"(?:[A-Za-z_][A-Za-z0-9_.$:/\\-]{2,}|0x[0-9A-Fa-f]+|\b\d+(?:\.\d+)?\b)"
)


@dataclass(slots=True)
class _Checkpoint:
    content: str
    digest: str
    occurrence: int


@dataclass(frozen=True, slots=True)
class _DeltaDecision:
    encoded: str | None
    target_digest: str
    reason: str
    checkpoint: bool
    candidate_tokens: int = 0
    encoded_tokens: int = 0


@dataclass(frozen=True, slots=True)
class _AnchorEncoding:
    encoded: str
    chunks: list[str]
    anchor_count: int
    verified: bool
    profitable: bool
    full_tokens: int
    encoded_tokens: int
    collisions: int


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _estimated_tokens(value: str) -> int:
    return max(0, (len(value.encode("utf-8")) + 3) // 4)


def _message_dict(message: Any) -> dict[str, Any]:
    if isinstance(message, dict):
        return dict(message)
    if hasattr(message, "model_dump"):
        return message.model_dump(exclude_none=True)
    return {
        "role": str(getattr(message, "role", "")),
        "content": getattr(message, "content", ""),
    }


def _decoded_arguments(value: Any) -> dict[str, Any] | None:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        return None
    try:
        decoded = json.loads(value)
    except json.JSONDecodeError:
        return None
    return decoded if isinstance(decoded, dict) else None


def _resource_identity(name: str, arguments: Any) -> str | None:
    lowered_name = str(name or "").strip().lower()
    if not lowered_name:
        return None
    decoded = _decoded_arguments(arguments)
    if decoded is None:
        return None

    selected: dict[str, Any] = {}
    for key in _PATH_ARGUMENTS:
        value = decoded.get(key)
        if value not in (None, "", [], {}):
            selected[key] = value
    if not selected and any(marker in lowered_name for marker in _STATEFUL_TOOL_MARKERS):
        for key in _COMMAND_ARGUMENTS:
            value = decoded.get(key)
            if value not in (None, "", [], {}):
                selected[key] = value
    if not selected:
        return None

    identity = _canonical_json({"tool": lowered_name, "arguments": decoded})
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def _tool_resources(messages: Sequence[dict[str, Any]]) -> dict[str, str]:
    resources: dict[str, str] = {}
    for message in messages:
        if str(message.get("role") or "") != "assistant":
            continue
        calls = message.get("tool_calls")
        if not isinstance(calls, list):
            continue
        for call in calls:
            if not isinstance(call, dict) or not call.get("id"):
                continue
            function = call.get("function")
            if not isinstance(function, dict):
                continue
            identity = _resource_identity(
                str(function.get("name") or ""), function.get("arguments")
            )
            if identity:
                resources[str(call["id"])] = identity
    return resources


def _line_similarity(first: str, second: str) -> float:
    first_lines = first.split("\n")
    second_lines = second.split("\n")
    if not first_lines or not second_lines:
        return 0.0
    shared = sum((Counter(first_lines) & Counter(second_lines)).values())
    return (2.0 * shared) / (len(first_lines) + len(second_lines))


def _unified_patch(base: str, target: str, *, base_digest: str, target_digest: str) -> str:
    return "\n".join(
        difflib.unified_diff(
            base.split("\n"),
            target.split("\n"),
            fromfile=f"byte-base:{base_digest}",
            tofile=f"byte-target:{target_digest}",
            n=3,
            lineterm="",
        )
    )


def apply_byte_unified_patch(base: str, patch: str) -> str:
    """Apply the exact LF-preserving unified patch emitted by this module."""
    source = base.split("\n")
    patch_lines = patch.split("\n")
    output: list[str] = []
    source_index = 0
    index = 0
    while index < len(patch_lines) and not patch_lines[index].startswith("@@ "):
        index += 1

    while index < len(patch_lines):
        match = _HUNK_HEADER.match(patch_lines[index])
        if match is None:
            raise ValueError("BYTE_STATE_PATCH_INVALID_HUNK")
        old_start = int(match.group(1))
        hunk_source_index = max(0, old_start - 1)
        if hunk_source_index < source_index:
            raise ValueError("BYTE_STATE_PATCH_OVERLAP")
        output.extend(source[source_index:hunk_source_index])
        source_index = hunk_source_index
        index += 1

        while index < len(patch_lines) and not patch_lines[index].startswith("@@ "):
            line = patch_lines[index]
            if not line:
                raise ValueError("BYTE_STATE_PATCH_MISSING_PREFIX")
            marker = line[0]
            value = line[1:]
            if marker == " ":
                if source_index >= len(source) or source[source_index] != value:
                    raise ValueError("BYTE_STATE_PATCH_CONTEXT_MISMATCH")
                output.append(value)
                source_index += 1
            elif marker == "-":
                if source_index >= len(source) or source[source_index] != value:
                    raise ValueError("BYTE_STATE_PATCH_DELETE_MISMATCH")
                source_index += 1
            elif marker == "+":
                output.append(value)
            else:
                raise ValueError("BYTE_STATE_PATCH_INVALID_LINE")
            index += 1

    output.extend(source[source_index:])
    return "\n".join(output)


def _encoded_delta(base: str, target: str, resource: str) -> tuple[str, str, str]:
    base_digest = _digest(base)
    target_digest = _digest(target)
    patch = _unified_patch(
        base,
        target,
        base_digest=base_digest,
        target_digest=target_digest,
    )
    encoded = (
        "[Byte exact state delta v1]\n"
        f"resource={resource[:20]} base_sha256={base_digest} "
        f"target_sha256={target_digest}\n"
        "Reconstruct this tool result by applying the unified diff to the most recent "
        "earlier full result for the same tool and arguments. The target digest above "
        "must match after reconstruction.\n"
        f"{patch}\n"
        "[/Byte exact state delta]"
    )
    return encoded, patch, target_digest


def _invariant_atoms_preserved(base: str, target: str, encoded: str) -> bool:
    available = set(_INVARIANT_ATOM.findall(base)) | set(
        _INVARIANT_ATOM.findall(encoded)
    )
    return set(_INVARIANT_ATOM.findall(target)).issubset(available)


def _choose_delta(
    checkpoint: _Checkpoint,
    content: str,
    resource: str,
    *,
    full_tokens: int,
    min_saved_tokens: int,
    max_encoded_ratio: float,
    min_line_similarity: float,
) -> _DeltaDecision:
    target_digest = _digest(content)
    if "\x00" in content or "\x00" in checkpoint.content:
        return _DeltaDecision(None, target_digest, "binary_content", False)
    if _line_similarity(checkpoint.content, content) < min_line_similarity:
        return _DeltaDecision(None, target_digest, "state_similarity_low", True)
    encoded, patch, target_digest = _encoded_delta(
        checkpoint.content, content, resource
    )
    encoded_tokens = _estimated_tokens(encoded)
    profitable = (
        encoded_tokens <= int(full_tokens * max_encoded_ratio)
        and full_tokens - encoded_tokens >= min_saved_tokens
    )
    if not profitable:
        return _DeltaDecision(
            None,
            target_digest,
            "delta_not_profitable",
            True,
            full_tokens,
            encoded_tokens,
        )
    try:
        reconstructed = apply_byte_unified_patch(checkpoint.content, patch)
    except ValueError:
        return _DeltaDecision(None, target_digest, "local_reconstruction_failed", False)
    if reconstructed != content or _digest(reconstructed) != target_digest:
        return _DeltaDecision(None, target_digest, "local_reconstruction_failed", False)
    if not _invariant_atoms_preserved(checkpoint.content, content, encoded):
        return _DeltaDecision(None, target_digest, "invariant_atom_missing", False)
    return _DeltaDecision(
        encoded,
        target_digest,
        "applied",
        False,
        full_tokens,
        encoded_tokens,
    )


def optimize_context_state_graph(
    messages: Sequence[Any],
    *,
    min_state_tokens: int = 256,
    min_saved_tokens: int = 96,
    max_encoded_ratio: float = 0.72,
    min_line_similarity: float = 0.55,
    checkpoint_interval: int = 6,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Encode evolving tool results as verified one-hop state transitions.

    Each resource retains a full checkpoint. Later states may reference only that
    checkpoint, so reconstruction depth is bounded and an existing transformed
    prefix never changes when a harness appends new turns.
    """
    started = time.perf_counter()
    normalized = [_message_dict(message) for message in messages]
    resources = _tool_resources(normalized)
    checkpoints: dict[str, _Checkpoint] = {}
    occurrences: Counter[str] = Counter()
    output: list[dict[str, Any]] = []
    state_nodes = 0
    delta_nodes = 0
    checkpoint_nodes = 0
    verified = 0
    removed_tokens = 0
    candidate_tokens = 0
    encoded_tokens = 0
    skipped: Counter[str] = Counter()

    for raw_message in normalized:
        message = dict(raw_message)
        if str(message.get("role") or "") != "tool":
            output.append(message)
            continue
        call_id = str(message.get("tool_call_id") or "")
        resource = resources.get(call_id)
        content = message.get("content")
        if resource is None or not isinstance(content, str):
            skipped["resource_identity_unavailable"] += 1
            output.append(message)
            continue
        full_tokens = _estimated_tokens(content)
        if full_tokens < min_state_tokens:
            skipped["state_below_floor"] += 1
            output.append(message)
            continue

        state_nodes += 1
        occurrences[resource] += 1
        occurrence = int(occurrences[resource])
        checkpoint = checkpoints.get(resource)
        if checkpoint is None:
            checkpoints[resource] = _Checkpoint(content, _digest(content), occurrence)
            checkpoint_nodes += 1
            output.append(message)
            continue
        if checkpoint.content == content:
            skipped["exact_duplicate_delegated"] += 1
            output.append(message)
            continue
        if occurrence - checkpoint.occurrence >= checkpoint_interval:
            checkpoints[resource] = _Checkpoint(content, _digest(content), occurrence)
            checkpoint_nodes += 1
            skipped["checkpoint_interval"] += 1
            output.append(message)
            continue
        decision = _choose_delta(
            checkpoint,
            content,
            resource,
            full_tokens=full_tokens,
            min_saved_tokens=min_saved_tokens,
            max_encoded_ratio=max_encoded_ratio,
            min_line_similarity=min_line_similarity,
        )
        candidate_tokens += decision.candidate_tokens
        encoded_tokens += decision.encoded_tokens
        if decision.checkpoint:
            checkpoints[resource] = _Checkpoint(
                content, decision.target_digest, occurrence
            )
            checkpoint_nodes += 1
        if decision.encoded is None:
            skipped[decision.reason] += 1
            output.append(message)
            continue

        verified += 1
        delta_nodes += 1
        removed_tokens += full_tokens - decision.encoded_tokens
        message["content"] = decision.encoded
        output.append(message)

    overhead_ms = (time.perf_counter() - started) * 1000.0
    return output, {
        "status": "applied" if delta_nodes else "no_safe_opportunity",
        "codec": "byte_context_state_graph_v1",
        "state_nodes": state_nodes,
        "delta_nodes": delta_nodes,
        "checkpoint_nodes": checkpoint_nodes,
        "verified_reconstructions": verified,
        "max_reconstruction_depth": 1 if delta_nodes else 0,
        "prefix_stable": True,
        "invariant_atoms_preserved": verified == delta_nodes,
        "candidate_input_tokens": candidate_tokens,
        "encoded_input_tokens": encoded_tokens,
        "physical_input_tokens_removed": removed_tokens,
        "skipped": dict(sorted(skipped.items())),
        "overhead_ms": overhead_ms,
    }


def _content_defined_chunks(
    content: str,
    *,
    min_chars: int = 512,
    max_chars: int = 2_048,
) -> list[str]:
    lines = content.splitlines(keepends=True)
    if not lines and content:
        lines = [content]
    chunks: list[str] = []
    buffer: list[str] = []
    size = 0
    rolling = 0
    for line in lines:
        buffer.append(line)
        size += len(line)
        line_hash = int(hashlib.sha256(line.encode("utf-8")).hexdigest()[:8], 16)
        rolling = ((rolling << 5) - rolling + line_hash) & 0xFFFFFFFF
        if size >= min_chars and ((rolling & 0x07) == 0 or size >= max_chars):
            chunks.append("".join(buffer))
            buffer = []
            size = 0
            rolling = 0
    if buffer:
        tail = "".join(buffer)
        if chunks and len(tail) < min_chars:
            chunks[-1] += tail
        else:
            chunks.append(tail)
    return chunks


def _encode_anchor_message(
    content: str,
    seen: dict[str, str],
    seen_atoms: set[str],
    *,
    min_anchor_tokens: int,
    min_saved_tokens: int,
    max_encoded_ratio: float,
) -> _AnchorEncoding:
    chunks = _content_defined_chunks(content)
    encoded_parts: list[str] = []
    reconstructed_parts: list[str] = []
    anchors = 0
    collisions = 0
    for chunk in chunks:
        digest = _digest(chunk)
        known = seen.get(digest)
        if known is not None and known != chunk:
            collisions += 1
            known = None
        if known is not None and _estimated_tokens(chunk) >= min_anchor_tokens:
            encoded_parts.append(
                "[Byte exact block recall "
                f"byte_block:{digest[:20]}; insert the byte-identical block from "
                "an earlier tool result here.]"
            )
            reconstructed_parts.append(known)
            anchors += 1
        else:
            encoded_parts.append(chunk)
            reconstructed_parts.append(chunk)
    encoded = "".join(encoded_parts)
    reconstructed = "".join(reconstructed_parts)
    full_tokens = _estimated_tokens(content)
    encoded_tokens = _estimated_tokens(encoded)
    profitable = (
        anchors > 0
        and encoded_tokens <= int(full_tokens * max_encoded_ratio)
        and full_tokens - encoded_tokens >= min_saved_tokens
    )
    target_atoms = set(_INVARIANT_ATOM.findall(content))
    verified = (
        reconstructed == content
        and _digest(reconstructed) == _digest(content)
        and target_atoms.issubset(
            seen_atoms | set(_INVARIANT_ATOM.findall(encoded))
        )
    )
    return _AnchorEncoding(
        encoded,
        chunks,
        anchors,
        verified,
        profitable,
        full_tokens,
        encoded_tokens,
        collisions,
    )


def _index_anchor_chunks(
    chunks: list[str],
    seen: dict[str, str],
    seen_atoms: set[str],
    *,
    max_anchors: int,
) -> tuple[int, bool]:
    collisions = 0
    for chunk in chunks:
        if len(seen) >= max_anchors:
            return collisions, True
        digest = _digest(chunk)
        existing = seen.get(digest)
        if existing is None:
            seen[digest] = chunk
            seen_atoms.update(_INVARIANT_ATOM.findall(chunk))
        elif existing != chunk:
            collisions += 1
    return collisions, False


def _anchor_skip_reason(encoding: _AnchorEncoding) -> str:
    if encoding.anchor_count == 0:
        return "no_prior_exact_block"
    if not encoding.profitable:
        return "anchors_not_profitable"
    return "local_reconstruction_failed"


def optimize_exact_block_anchors(
    messages: Sequence[Any],
    *,
    min_content_tokens: int = 256,
    min_anchor_tokens: int = 96,
    min_saved_tokens: int = 96,
    max_encoded_ratio: float = 0.75,
    max_anchors: int = 4_096,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Reference exact content-defined blocks that appeared in earlier tool output."""
    started = time.perf_counter()
    normalized = [_message_dict(message) for message in messages]
    seen: dict[str, str] = {}
    seen_atoms: set[str] = set()
    output: list[dict[str, Any]] = []
    candidate_messages = 0
    anchored_messages = 0
    anchored_blocks = 0
    verified = 0
    removed_tokens = 0
    collisions = 0
    skipped: Counter[str] = Counter()

    for raw_message in normalized:
        message = dict(raw_message)
        content = message.get("content")
        if (
            str(message.get("role") or "") != "tool"
            or not isinstance(content, str)
            or _estimated_tokens(content) < min_content_tokens
        ):
            output.append(message)
            continue

        candidate_messages += 1
        encoding = _encode_anchor_message(
            content,
            seen,
            seen_atoms,
            min_anchor_tokens=min_anchor_tokens,
            min_saved_tokens=min_saved_tokens,
            max_encoded_ratio=max_encoded_ratio,
        )
        collisions += encoding.collisions
        if encoding.profitable and encoding.verified:
            message["content"] = encoding.encoded
            anchored_messages += 1
            anchored_blocks += encoding.anchor_count
            verified += 1
            removed_tokens += encoding.full_tokens - encoding.encoded_tokens
        else:
            skipped[_anchor_skip_reason(encoding)] += 1
        output.append(message)
        new_collisions, index_full = _index_anchor_chunks(
            encoding.chunks,
            seen,
            seen_atoms,
            max_anchors=max_anchors,
        )
        collisions += new_collisions
        skipped["anchor_index_full"] += int(index_full)

    return output, {
        "status": "applied" if anchored_messages else "no_safe_opportunity",
        "codec": "byte_exact_block_anchors_v1",
        "candidate_messages": candidate_messages,
        "anchored_messages": anchored_messages,
        "anchored_blocks": anchored_blocks,
        "verified_reconstructions": verified,
        "prefix_stable": True,
        "hash_collisions": collisions,
        "physical_input_tokens_removed": removed_tokens,
        "skipped": dict(sorted(skipped.items())),
        "overhead_ms": (time.perf_counter() - started) * 1000.0,
    }
