from __future__ import annotations

import hashlib
import json
import random
import string
from typing import Any

import pytest
from byte_api import context_state_graph
from byte_api.context_state_graph import (
    apply_byte_unified_patch,
    optimize_context_state_graph,
    optimize_exact_block_anchors,
)
from byte_api.exact_optimization import (
    MethodEffect,
    deduplicate_embedding_inputs,
    deduplicate_exact_media,
    restore_embedding_order,
)
from byte_api.tool_graph import apply_tool_graph
from byte_api.verbatim_rail import apply_verbatim_rail, extract_verbatim_atoms


def _turn(call_id: str, path: str, content: str) -> list[dict[str, Any]]:
    return [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": json.dumps({"path": path}),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": call_id, "content": content},
    ]


def _patch_from_encoded(encoded: str) -> str:
    start = encoded.index("--- byte-base:")
    end = encoded.rindex("\n[/Byte exact state delta]")
    return encoded[start:end]


@pytest.mark.parametrize("seed", range(20))
def test_randomized_code_json_and_log_states_reconstruct_exactly(seed: int) -> None:
    rng = random.Random(seed)
    lines = [
        json.dumps(
            {
                "line": index,
                "path": f"C:/repo/src/module_{index % 17}.py",
                "value": "".join(rng.choices(string.ascii_letters + string.digits, k=28)),
                "status": "BYTE_NATIVE_UNAVAILABLE" if index % 53 == 0 else "ok",
            },
            sort_keys=True,
        )
        for index in range(700)
    ]
    base = "\n".join(lines)
    changed = list(lines)
    for index in rng.sample(range(30, 670), 5):
        changed[index] = changed[index].replace('"status": "ok"', '"status": "fixed"')
    target = "\n".join(changed)
    messages = [*_turn("base", "C:/repo/state.jsonl", base), *_turn("next", "C:/repo/state.jsonl", target)]

    optimized, metrics = optimize_context_state_graph(messages)

    assert metrics["verified_reconstructions"] == 1
    encoded = str(optimized[-1]["content"])
    reconstructed = apply_byte_unified_patch(base, _patch_from_encoded(encoded))
    assert reconstructed == target
    assert hashlib.sha256(reconstructed.encode()).digest() == hashlib.sha256(target.encode()).digest()


@pytest.mark.parametrize(
    "patch",
    [
        "@@ malformed @@\n-x\n+y",
        "@@ -1,1 +1,1 @@\n x\n?invalid",
        "@@ -1,1 +1,1 @@\n-wrong\n+new",
        "@@ -1,1 +1,1 @@\n",
    ],
)
def test_malformed_state_patches_fail_closed(patch: str) -> None:
    with pytest.raises(ValueError, match="BYTE_STATE_PATCH"):
        apply_byte_unified_patch("original", patch)


def test_content_hash_collision_never_reuses_wrong_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(context_state_graph, "_digest", lambda _value: "0" * 64)
    shared = "\n".join(f"shared line {index}" for index in range(800))
    messages = [
        {"role": "tool", "tool_call_id": "one", "content": f"{shared}\nfirst"},
        {"role": "tool", "tool_call_id": "two", "content": f"{shared}\nsecond"},
    ]
    optimized, metrics = optimize_exact_block_anchors(messages)
    assert optimized == messages
    assert metrics["hash_collisions"] > 0
    assert metrics["verified_reconstructions"] == 0


@pytest.mark.parametrize("seed", range(12))
def test_schema_factoring_preserves_names_and_reconstructs(seed: int) -> None:
    rng = random.Random(seed)
    shared = {
        "type": "object",
        "description": "Stable provider resource descriptor. " * 20,
        "properties": {
            "path": {
                "type": "string",
                "pattern": r"^[A-Za-z]:\\",
                "description": "Exact absolute workspace resource path. " * 12,
            },
            "flags": {
                "type": "array",
                "items": {"type": "string", "enum": ["read", "write", "execute"]},
            },
        },
        "required": ["path"],
    }
    tools = [
        {
            "type": "function",
            "function": {
                "name": f"tool_{index}_{rng.randrange(10_000)}",
                "parameters": {
                    "type": "object",
                    "properties": {
                        f"resource_{position}": shared for position in range(6)
                    },
                },
            },
        }
        for index in range(7)
    ]
    payload = {"tools": json.loads(json.dumps(tools))}
    effect = MethodEffect(method_id="byte_tool_graph", eligible=True, certification_id="certified")
    assert apply_tool_graph(
        payload,
        effect,
        api_surface="responses",
        capabilities={"schema_ref_support": True, "native_tool_search": False},
    )
    assert effect.telemetry["verified_reconstructions"] == len(tools)
    assert effect.telemetry["tool_names_preserved"] is True
    assert [row["function"]["name"] for row in payload["tools"]] == [
        row["function"]["name"] for row in tools
    ]


@pytest.mark.parametrize("seed", range(20))
def test_embedding_dedup_restores_random_batch_order(seed: int) -> None:
    rng = random.Random(seed)
    values = [f"asset-{rng.randrange(8)}" for _ in range(100)]
    unique, expansion, metrics = deduplicate_embedding_inputs(values)
    vectors = [[float(index), float(index * index)] for index in range(len(unique))]
    restored = restore_embedding_order(vectors, expansion)
    assert len(restored) == len(values)
    assert [unique[int(vector[0])] for vector in restored] == values
    assert metrics["duplicate_items_removed"] == len(values) - len(set(values))


def test_duplicate_media_occurrences_and_order_are_invariant() -> None:
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Compare both positions."},
                image,
                {"type": "text", "text": "against"},
                image,
            ],
        }
    ]
    transformed, media, metrics = deduplicate_exact_media(messages, [image, image])
    assert transformed == messages
    assert media == [image, image]
    assert metrics["duplicate_media_observed"] == 3
    assert metrics["duplicate_media_removed"] == 0
    assert metrics["status"] == "no_safe_opportunity"


def test_verbatim_rail_keeps_every_risky_atom_in_authoritative_text() -> None:
    body = "\n".join(
        [
            "Must preserve C:\\repo\\src\\main.py and `pytest -q` without renaming build_42.",
            "SHA256 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef only.",
        ]
        + [f"Implementation paragraph {index} has stable context value {index}." for index in range(180)]
    )
    transformed, metrics = apply_verbatim_rail([{"role": "user", "content": body}])
    assert metrics["status"] == "applied"
    content = transformed[0]["content"]
    assert isinstance(content, list)
    rail = str(content[0]["text"])
    for atom in extract_verbatim_atoms(body):
        assert str(atom["text"]) in rail
    assert metrics["source_sha256"] == hashlib.sha256(body.encode()).hexdigest()
    assert all(str(part.get("image_url", {}).get("url", "")).startswith("data:image/png;base64,") for part in content[1:])
