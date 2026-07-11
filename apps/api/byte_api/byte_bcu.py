from __future__ import annotations

import json
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from . import money

SKU_GATEWAY_MICRO_BCU = 20_000
SKU_INPUT_MICRO_BCU_PER_1K = 40_000
SKU_OUTPUT_MICRO_BCU_PER_1K = 60_000
SKU_CACHE_READ_MICRO_BCU_PER_1K = 10_000
SKU_CACHE_WRITE_MICRO_BCU_PER_1K = 25_000
SKU_PROOF_MICRO_BCU_PER_1K = 200_000

PROVIDER_MODE_BYOK = "byok"
PROVIDER_MODE_MANAGED = "managed"

PER_BCU_RATE_USD = {
    "list": Decimal("0.010"),
    "growth": Decimal("0.008"),
    "enterprise": Decimal("0.006"),
}
DEFAULT_PER_BCU_RATE_USD = PER_BCU_RATE_USD["list"]


def normalize_provider_mode(mode: str | None) -> str:
    value = str(mode or "").strip().lower()
    return value if value in {PROVIDER_MODE_BYOK, PROVIDER_MODE_MANAGED} else PROVIDER_MODE_BYOK


def tier_for_plan(plan: str) -> str:
    value = str(plan or "").strip().lower()
    return value if value in PER_BCU_RATE_USD else "list"


def per_bcu_rate_usd_for_plan(plan: str) -> Decimal:
    return PER_BCU_RATE_USD[tier_for_plan(plan)]


def normalize_tier(tier: str | None) -> str:
    value = str(tier or "").strip().lower()
    return value if value in PER_BCU_RATE_USD else ""


def per_bcu_rate_usd_for_tier(tier: str) -> Decimal:
    return PER_BCU_RATE_USD.get(normalize_tier(tier) or "list", DEFAULT_PER_BCU_RATE_USD)


def _per_1k(rate_micro_bcu: int, tokens: int) -> int:
    count = max(0, int(tokens))
    return (rate_micro_bcu * count + 999) // 1000 if count else 0


@dataclass(frozen=True)
class BcuMeterResult:
    billable: bool
    service_class: str
    breakdown: dict[str, int]
    bcu_total_micro: int
    per_bcu_rate_usd: Decimal
    bcu_fee_micro_usd: int
    pass_through_micro_usd: int
    premium_micro_usd: int
    value_share_micro_usd: int
    customer_bill_micro_usd: int
    provider_mode: str = PROVIDER_MODE_BYOK
    request_type: str = "normal"
    notes: dict[str, Any] = field(default_factory=dict)

    def as_record_fields(self) -> dict[str, Any]:
        return {
            "bcu_total_micro": int(self.bcu_total_micro),
            "bcu_breakdown_json": json.dumps(self.breakdown, sort_keys=True),
            "bcu_fee_micro_usd": int(self.bcu_fee_micro_usd),
            "customer_bill_micro_usd": int(self.customer_bill_micro_usd),
            "pass_through_micro_usd": int(self.pass_through_micro_usd),
            "premium_micro_usd": int(self.premium_micro_usd),
            "value_share_micro_usd": int(self.value_share_micro_usd),
            "billable": bool(self.billable),
        }


def _zero_result(rate: Decimal, request_type: str, service_class: str, provider_mode: str) -> BcuMeterResult:
    return BcuMeterResult(
        billable=False,
        service_class=service_class,
        breakdown={},
        bcu_total_micro=0,
        per_bcu_rate_usd=rate,
        bcu_fee_micro_usd=0,
        pass_through_micro_usd=0,
        premium_micro_usd=0,
        value_share_micro_usd=0,
        customer_bill_micro_usd=0,
        provider_mode=normalize_provider_mode(provider_mode),
        request_type=request_type,
    )


def meter_request(
    *,
    plan: str = "free",
    per_bcu_rate_usd: Decimal | None = None,
    service_class: str = "exact_endpoint",
    input_tokens: int = 0,
    output_tokens: int = 0,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    proof_tokens: int = 0,
    provider_supplier_cost_micro_usd: int = 0,
    provider_mode: str = PROVIDER_MODE_BYOK,
    margin_pct: Decimal | float | int | str = 0,
    request_type: str = "normal",
    billable: bool = True,
    has_provider_work: bool = True,
    notes: dict[str, Any] | None = None,
) -> BcuMeterResult:
    rate = per_bcu_rate_usd or per_bcu_rate_usd_for_plan(plan)
    if not billable or (
        not has_provider_work
        and not any((input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, proof_tokens))
    ):
        return _zero_result(rate, request_type, service_class, provider_mode)

    breakdown = {"gateway": SKU_GATEWAY_MICRO_BCU}
    units = {
        "input": _per_1k(SKU_INPUT_MICRO_BCU_PER_1K, input_tokens),
        "output": _per_1k(SKU_OUTPUT_MICRO_BCU_PER_1K, output_tokens),
        "cache_read": _per_1k(SKU_CACHE_READ_MICRO_BCU_PER_1K, cache_read_tokens),
        "cache_write": _per_1k(SKU_CACHE_WRITE_MICRO_BCU_PER_1K, cache_write_tokens),
        "proof": _per_1k(SKU_PROOF_MICRO_BCU_PER_1K, proof_tokens),
    }
    breakdown.update({key: value for key, value in units.items() if value})
    total = sum(breakdown.values())
    fee = money.micro_usd_mul(total, rate)
    supplier = max(0, int(provider_supplier_cost_micro_usd))
    mode = normalize_provider_mode(provider_mode)
    pass_through = supplier if mode == PROVIDER_MODE_MANAGED else 0
    premium = money.micro_usd_mul(supplier, margin_pct) if pass_through else 0
    customer_bill = pass_through + premium + fee
    return BcuMeterResult(
        billable=True,
        service_class=service_class,
        breakdown=breakdown,
        bcu_total_micro=total,
        per_bcu_rate_usd=rate,
        bcu_fee_micro_usd=fee,
        pass_through_micro_usd=pass_through,
        premium_micro_usd=premium,
        value_share_micro_usd=0,
        customer_bill_micro_usd=customer_bill,
        provider_mode=mode,
        request_type=request_type,
        notes=dict(notes or {}),
    )


def meter_embedding(
    *,
    plan: str = "free",
    per_bcu_rate_usd: Decimal | None = None,
    input_tokens: int = 0,
    cache_read_tokens: int = 0,
    provider_supplier_cost_micro_usd: int = 0,
    provider_mode: str = PROVIDER_MODE_BYOK,
    margin_pct: Decimal | float | int | str = 0,
    billable: bool = True,
) -> BcuMeterResult:
    return meter_request(
        plan=plan,
        per_bcu_rate_usd=per_bcu_rate_usd,
        service_class="embeddings",
        input_tokens=max(0, input_tokens),
        cache_read_tokens=max(0, cache_read_tokens),
        provider_supplier_cost_micro_usd=provider_supplier_cost_micro_usd,
        provider_mode=provider_mode,
        margin_pct=margin_pct,
        request_type="embedding",
        billable=billable,
        has_provider_work=input_tokens > 0,
    )


MEDIA_UNITS_PER_AUDIO_SECOND = 25
MEDIA_UNITS_PER_VIDEO_SECOND = 50
MEDIA_UNITS_PER_FRAME = 85


def meter_media(
    *,
    plan: str = "free",
    per_bcu_rate_usd: Decimal | None = None,
    modality: str = "audio",
    duration_ms: int = 0,
    frames: int = 0,
    provider_supplier_cost_micro_usd: int = 0,
    provider_mode: str = PROVIDER_MODE_BYOK,
    margin_pct: Decimal | float | int | str = 0,
    billable: bool = True,
) -> BcuMeterResult:
    seconds = max(0, duration_ms) / 1000.0
    per_second = MEDIA_UNITS_PER_VIDEO_SECOND if modality == "video" else MEDIA_UNITS_PER_AUDIO_SECOND
    duration_units = round(seconds * per_second) if modality in {"video", "audio", "voice"} else 0
    if duration_ms > 0 and not duration_units:
        duration_units = 1
    processed = duration_units + max(0, frames) * MEDIA_UNITS_PER_FRAME
    return meter_request(
        plan=plan,
        per_bcu_rate_usd=per_bcu_rate_usd,
        service_class=modality or "media",
        input_tokens=processed,
        provider_supplier_cost_micro_usd=provider_supplier_cost_micro_usd,
        provider_mode=provider_mode,
        margin_pct=margin_pct,
        request_type="media",
        billable=billable,
        has_provider_work=processed > 0,
        notes={"modality": modality, "duration_ms": max(0, duration_ms), "frames": max(0, frames)},
    )
