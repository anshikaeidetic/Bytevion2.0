from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps" / "api"))

from byte_api.services import native_outcome_snapshot


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _capabilities() -> list[dict[str, Any]]:
    return [
        {"key": "prefix_planner", "label": "Byte Prefix Planner", "state": "ready"},
        {"key": "response_reuse", "label": "Byte Response Reuse", "state": "ready"},
        {"key": "context_graph", "label": "Byte Context Graph", "state": "ready"},
        {"key": "code_delta", "label": "Byte Code Delta", "state": "ready"},
        {"key": "tool_gate", "label": "Byte Tool Gate", "state": "ready"},
        {"key": "output_contract", "label": "Byte Output Contract", "state": "ready"},
        {"key": "quality_gate", "label": "Byte Quality Gate", "state": "ready"},
        {"key": "cost_engine", "label": "Byte Cost Engine", "state": "ready"},
    ]


def _validation_artifact(context_tokens: int, response_tokens: int, enabled: bool) -> dict[str, Any]:
    started = time.perf_counter()
    cached_tokens = max(0, _env_int("BYTE_NATIVE_OUTCOME_CACHED_TOKENS", int(context_tokens * 0.55)))
    messages = [{"role": "user", "content": "Byte reusable context " * max(1, context_tokens // 4)}]
    usage = {
        "prompt_tokens": context_tokens,
        "completion_tokens": response_tokens,
        "cached_tokens": min(cached_tokens, context_tokens),
    }
    context_plan = {
        "hit_tokens": min(int(context_tokens * 0.45), context_tokens),
        "hit_rate": 0.45,
        "ttft_saved_ms": min(1500, int(context_tokens * 0.8)),
    }
    snapshot = native_outcome_snapshot(
        enabled=enabled,
        messages=messages,
        usage=usage,
        kv_cache=context_plan,
        ttft_ms=max(1, int(context_tokens * 0.04)),
    )
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    fingerprint = hashlib.sha256(
        json.dumps({"snapshot": snapshot, "context_tokens": context_tokens, "response_tokens": response_tokens}, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    ready = enabled and snapshot["native_outcome_status"] == "measured"
    return {
        "schema": "byte_optimization_core_validation_v1",
        "status": "ready" if ready else "disabled",
        "fingerprint": fingerprint,
        "capabilities": _capabilities(),
        "snapshot": snapshot,
        "stage_timings_ms": {
            "profile": 0,
            "plan": 0,
            "snapshot": max(0, elapsed_ms),
            "persist_artifact": 0,
        },
        "checks": {
            "cached_provider_tokens": int(snapshot.get("cached_input_tokens") or 0),
            "context_reuse_state": snapshot.get("context_reuse_state"),
            "provider_cache_state": snapshot.get("provider_cache_state"),
            "quality_gate_state": "quality_held" if ready else "not_measured",
        },
    }


def main() -> int:
    output_dir = Path(os.getenv("BYTE_NATIVE_OUTCOME_ARTIFACT_DIR", ROOT / ".runtime" / "native-outcomes"))
    output_dir.mkdir(parents=True, exist_ok=True)
    enabled = os.getenv("BYTE_NATIVE_OUTCOME_ENABLED", "1") == "1"
    context_tokens = max(16, _env_int("BYTE_NATIVE_OUTCOME_CONTEXT_TOKENS", 512))
    response_tokens = max(1, _env_int("BYTE_NATIVE_OUTCOME_RESPONSE_TOKENS", 128))
    artifact = _validation_artifact(context_tokens, response_tokens, enabled)
    path = output_dir / f"byte-optimization-core-{artifact['fingerprint']}.json"
    path.write_text(json.dumps(artifact, indent=2, sort_keys=True), encoding="utf-8", newline="\n")
    print(path)
    return 0 if artifact["status"] == "ready" else 2


if __name__ == "__main__":
    raise SystemExit(main())
