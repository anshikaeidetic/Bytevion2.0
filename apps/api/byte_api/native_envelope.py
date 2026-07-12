from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )

def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class NativeRequestEnvelope:
    inbound_surface: str
    outbound_surface: str
    raw_payload: dict[str, Any]
    normalized_ir: dict[str, Any]
    endpoint_contract_hash: str
    semantic_proof_hash: str
    capability_signature: str

    def public_payload(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("raw_payload", None)
        payload.pop("normalized_ir", None)
        return payload


def endpoint_contract_hash(
    *,
    endpoint_identity: str,
    inbound_surface: str,
    outbound_surface: str,
    model_ref: str,
    generation: dict[str, Any],
) -> str:
    return _digest(
        {
            "endpoint_identity": endpoint_identity,
            "inbound_surface": inbound_surface,
            "outbound_surface": outbound_surface,
            "model_ref": model_ref,
            "generation": generation,
        }
    )


def semantic_proof_hash(
    direct_payload: dict[str, Any],
    byte_payload: dict[str, Any],
    transform_proofs: list[dict[str, Any]],
) -> str:
    return _digest(
        {
            "direct": direct_payload,
            "byte": byte_payload,
            "transform_proofs": transform_proofs,
        }
    )


def capability_signature(
    *,
    adapter_profile: str,
    model_ref: str,
    outbound_surface: str,
    capabilities: dict[str, Any],
) -> str:
    return _digest(
        {
            "adapter_profile": adapter_profile,
            "model_ref": model_ref,
            "outbound_surface": outbound_surface,
            "capabilities": capabilities,
        }
    )
