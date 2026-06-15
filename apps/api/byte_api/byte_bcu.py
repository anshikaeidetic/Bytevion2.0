"""Byte Compute Unit (BCU) meter - the PURE, SKU-itemized usage meter (Wave 2).

WHAT A BCU IS: the unit Byte bills its compute work in, independent of any one provider's token price. A
request's BCU total is the SUM of per-SKU charges, each a fixed micro-BCU rate times the realised signal
the optimizer already computed at finalize (route class, optimized token counts, cache read/write tokens,
compression input, eval tokens). This module takes those signals as PLAIN inputs (no ORM, no DB, no
provider) and returns the itemized micro-BCU breakdown plus the resolved fee + the customer bill. Because it
is pure, the memo's example economics are reproduced in tests by feeding the documented signals.

SKU RATES (micro-BCU; 1 BCU = 1_000_000 micro-BCU):
  * gateway                0.020 / request           - every billable request pays the gateway SKU.
  * route, simple          0.030 / request           - a single deterministic route (one capable model).
  * route, quality         0.120 / request           - a quality/confidence/workload-scored route.
  * route, multi-candidate 0.300 / request           - a multi-candidate compare/select route.
  * optimization-input     0.040 / 1K optimized input tokens (the tokens that actually reached the model).
  * optimization-output    0.060 / 1K output tokens.
  * cache-read             0.010 / 1K cache-read tokens (context reused, not re-optimized).
  * cache-write            0.025 / 1K cache-write tokens (context stored for later reuse).
  * compression            0.080 / 1K raw input tokens ENTERING the compressor.
  * shadow / eval          0.200 / 1K evaluated tokens (an eval/shadow scoring pass).

ROUTE CLASS is EXCLUSIVE: gateway is always charged; exactly one of {simple, quality, multi} is charged
when Byte actually routed/optimized. A cheap pass-through that Byte left already-optimal pays GATEWAY ONLY
(``route_class="none"``) - no route SKU, no optimization SKUs - which is the memo's -32% cheap-passthrough
case (0.020 BCU).

PER-REQUEST-TYPE rules (the edge cases, every type gets an explicit, honest BCU):
  * NORMAL            : the full SKU mix from the realised signals.
  * FULL-RESPONSE CACHE REUSE (provider_call_skipped + a stored answer served whole) : a REUSE BCU - the
    served answer is billed as a cache-READ on the reused tokens, NOT a full per-token generation. No
    optimization-input/output, no route premium beyond gateway.
  * CANCELLED / TRUNCATED STREAM : BCU on the PARTIAL tokens actually generated (the cancelled output
    tokens), never the full intended output.
  * ERRORED with NO provider tokens : 0 BCU (nothing was computed downstream).
  * FREE / DEV / INTERNAL : ``billable=False`` -> 0 BCU and 0 customer bill (excluded from the invoice).
  * IS_COMPARISON PROBES (both sides) : 0 BCU, ``billable=False`` - a probe is measurement, never charged.
  * EMBEDDINGS        : an embedding BCU - optimization-input on the input tokens, output 0, simple route.
  * MEDIA (audio/video/image) : a media BCU on the duration/units actually processed.

The fee math: ``bcu_fee_micro_usd = round(bcu_total_micro * per_bcu_rate_usd)`` via the money module's
integer path (a float never reaches a stored column). ``pass_through`` is Byte's provider supply cost in
micro-USD. All money values returned are INTEGER micro-units.

PROVIDER-MODE SPLIT (Wave 3) - the invoice composition depends on the org's ``provider_mode``:
  * BYOK (the org brings its own provider keys): Byte never bills the provider cost, so
    ``pass_through_micro_usd = 0`` and ``premium = 0``; ``customer_bill = bcu_fee`` (the provider supply cost
    is informational only - it stays on the savings/proof ledger via ``byte_supplier_cost``, never billed).
  * MANAGED (Byte procures + resells the provider supply): ``pass_through = byte_supplier_cost`` and a
    procurement spread ``premium = round(byte_supplier_cost * margin_pct)`` (the ``margin_pct`` config,
    Decimal per request) are billed on top, so ``customer_bill = pass_through + premium + bcu_fee``.
``value_share`` (a negative discount rider) is layered by the caller AFTER metering; the meter keeps it 0.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from . import money

# --- SKU micro-BCU rates (per request, or per 1K of the named token signal) -------------------------------
SKU_GATEWAY_MICRO_BCU = 20_000  # 0.020 BCU
SKU_ROUTE_SIMPLE_MICRO_BCU = 30_000  # 0.030 BCU
SKU_ROUTE_QUALITY_MICRO_BCU = 120_000  # 0.120 BCU
SKU_ROUTE_MULTI_MICRO_BCU = 300_000  # 0.300 BCU
SKU_OPT_INPUT_MICRO_BCU_PER_1K = 40_000  # 0.040 BCU / 1K optimized input tokens
SKU_OPT_OUTPUT_MICRO_BCU_PER_1K = 60_000  # 0.060 BCU / 1K output tokens
SKU_CACHE_READ_MICRO_BCU_PER_1K = 10_000  # 0.010 BCU / 1K cache-read tokens
SKU_CACHE_WRITE_MICRO_BCU_PER_1K = 25_000  # 0.025 BCU / 1K cache-write tokens
SKU_COMPRESSION_MICRO_BCU_PER_1K = 80_000  # 0.080 BCU / 1K raw input tokens entering the compressor
SKU_EVAL_MICRO_BCU_PER_1K = 200_000  # 0.200 BCU / 1K evaluated tokens (shadow/eval)

# Route-class vocabulary (the single charged route band, or "none" for gateway-only pass-through).
ROUTE_CLASS_NONE = "none"
ROUTE_CLASS_SIMPLE = "simple"
ROUTE_CLASS_QUALITY = "quality"
ROUTE_CLASS_MULTI = "multi"

# Provider supply mode (Wave 3). BYOK -> the provider cost is NOT billed (pass_through = premium = 0).
# MANAGED -> Byte resells the supply, so pass_through + a procurement premium are billed.
PROVIDER_MODE_BYOK = "byok"
PROVIDER_MODE_MANAGED = "managed"


def normalize_provider_mode(mode: str | None) -> str:
    """Coerce a provider-mode string to a known mode. Unknown/blank -> BYOK (never bill provider cost by
    default - the additive, never-charge-more default)."""
    return PROVIDER_MODE_MANAGED if str(mode or "").strip().lower() == PROVIDER_MODE_MANAGED else PROVIDER_MODE_BYOK

_ROUTE_CLASS_RATE = {
    ROUTE_CLASS_NONE: 0,
    ROUTE_CLASS_SIMPLE: SKU_ROUTE_SIMPLE_MICRO_BCU,
    ROUTE_CLASS_QUALITY: SKU_ROUTE_QUALITY_MICRO_BCU,
    ROUTE_CLASS_MULTI: SKU_ROUTE_MULTI_MICRO_BCU,
}

# Per-BCU price tiers (USD per 1 BCU), resolved by the org plan. The default tier is the list price.
PER_BCU_RATE_USD = {
    "list": Decimal("0.010"),
    "growth": Decimal("0.008"),
    "enterprise": Decimal("0.006"),
}
DEFAULT_PER_BCU_RATE_USD = PER_BCU_RATE_USD["list"]

# Plan -> tier mapping. Unknown/free plans fall back to the list tier (the most expensive, never undercharge).
_PLAN_TIER = {
    "free": "list",
    "list": "list",
    "starter": "list",
    "pro": "growth",
    "growth": "growth",
    "team": "growth",
    "business": "growth",
    "enterprise": "enterprise",
    "scale": "enterprise",
}


def tier_for_plan(plan: str) -> str:
    """The per-BCU rate TIER for an org plan slug. Unknown -> ``list`` (never undercharge a cold plan)."""
    return _PLAN_TIER.get((plan or "").strip().lower(), "list")


def per_bcu_rate_usd_for_plan(plan: str) -> Decimal:
    """The per-BCU USD rate for an org plan slug (Decimal). Default list price when the plan is unknown."""
    return PER_BCU_RATE_USD.get(tier_for_plan(plan), DEFAULT_PER_BCU_RATE_USD)


def normalize_tier(tier: str | None) -> str:
    """A stored plan tier normalized to a known rate tier, or '' when it is not one.

    The contracted ``BytePlan.bcu_tier`` column is authoritative over the slug map, but only a
    recognized tier may set a rate; anything else falls back to the slug-derived tier so a
    corrupted value can never invent a price."""
    candidate = (tier or "").strip().lower()
    return candidate if candidate in PER_BCU_RATE_USD else ""


def per_bcu_rate_usd_for_tier(tier: str) -> Decimal:
    """The per-BCU USD rate for a resolved tier name. Default list price when the tier is unknown."""
    return PER_BCU_RATE_USD.get(normalize_tier(tier) or "list", DEFAULT_PER_BCU_RATE_USD)


def _per_1k(rate_micro_bcu: int, tokens: int) -> int:
    """A per-1K-token SKU charge in integer micro-BCU, ROUND_HALF_UP. Pure integer-via-Decimal."""
    if tokens <= 0 or rate_micro_bcu <= 0:
        return 0
    return money.micro_usd_mul(rate_micro_bcu, Decimal(int(tokens)) / Decimal(1000))


def resolve_route_class(
    *,
    routed: bool,
    multi_candidate: bool = False,
    quality_constrained: bool = False,
    optimized: bool = True,
) -> str:
    """Derive the EXCLUSIVE route class from the route decision.

    * ``routed=False`` (or ``optimized=False`` with nothing routed) -> ``none``: gateway-only pass-through
      (the request was already optimal / Byte added no route or optimization). This is the cheap-passthrough
      memo case.
    * ``multi_candidate`` -> ``multi``: a multi-candidate compare/select route.
    * ``quality_constrained`` -> ``quality``: a confidence/workload/quality-scored route.
    * otherwise -> ``simple``: a single deterministic route to one capable model.
    """
    if not routed and not optimized:
        return ROUTE_CLASS_NONE
    if multi_candidate:
        return ROUTE_CLASS_MULTI
    if quality_constrained:
        return ROUTE_CLASS_QUALITY
    if not routed:
        return ROUTE_CLASS_NONE
    return ROUTE_CLASS_SIMPLE


@dataclass(frozen=True)
class BcuMeterResult:
    """The itemized BCU meter + the invoice-grade micro-USD economics for ONE request. Integer micro-units.

    ``breakdown`` is the per-SKU micro-BCU map (only non-zero SKUs appear). ``bcu_total_micro`` is their sum.
    ``bcu_fee_micro_usd`` = round(bcu_total_micro * per-BCU rate). ``customer_bill_micro_usd`` =
    ``pass_through_micro_usd`` + ``bcu_fee_micro_usd`` (Wave 2; premium/value_share are 0 here). ``billable``
    is False for free/dev/internal/probe rows, which force every money/BCU field to 0.
    """

    billable: bool
    route_class: str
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
        """The subset persisted on a ByteRequest (the invoice columns added in migration 0097)."""
        import json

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


def _zero_result(*, request_type: str, per_bcu_rate_usd: Decimal, route_class: str = ROUTE_CLASS_NONE, provider_mode: str = PROVIDER_MODE_BYOK, notes: dict[str, Any] | None = None) -> BcuMeterResult:
    """A fully-zeroed, NON-billable meter result (free/dev/internal/probe/errored-no-tokens)."""
    return BcuMeterResult(
        billable=False,
        route_class=route_class,
        breakdown={},
        bcu_total_micro=0,
        per_bcu_rate_usd=per_bcu_rate_usd,
        bcu_fee_micro_usd=0,
        pass_through_micro_usd=0,
        premium_micro_usd=0,
        value_share_micro_usd=0,
        customer_bill_micro_usd=0,
        provider_mode=normalize_provider_mode(provider_mode),
        request_type=request_type,
        notes=dict(notes or {}),
    )


def meter_request(
    *,
    plan: str = "free",
    per_bcu_rate_usd: Decimal | None = None,
    route_class: str = ROUTE_CLASS_SIMPLE,
    optimized_input_tokens: int = 0,
    output_tokens: int = 0,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    compression_input_tokens: int = 0,
    eval_tokens: int = 0,
    reuse_tokens: int = 0,
    provider_supplier_cost_micro_usd: int = 0,
    provider_mode: str = PROVIDER_MODE_BYOK,
    margin_pct: Decimal | float | int | str = 0,
    request_type: str = "normal",
    billable: bool = True,
    has_provider_tokens: bool = True,
    notes: dict[str, Any] | None = None,
) -> BcuMeterResult:
    """Meter ONE request from its realised signals. PURE. Returns the itemized micro-BCU + economics.

    The caller resolves the realised signals at finalize and passes them as plain integers. The per-BCU
    rate is taken from ``per_bcu_rate_usd`` if given, else resolved from ``plan``.

    Edge-case handling (folded in here so every construction site gets uniform metering):
      * ``billable=False`` (free/dev/internal/probe) -> a fully zeroed, non-billable result.
      * ``has_provider_tokens=False`` AND nothing was generated/processed (an errored request that never
        reached a provider) -> 0 BCU (only the SKUs with a non-zero signal can ever charge, so an all-zero
        signal naturally yields gateway-only; an errored-no-token request passes ``request_type="error"``
        and ``has_provider_tokens=False`` to suppress even the gateway SKU -> 0 BCU).
      * ``request_type="reuse"`` -> the ``reuse_tokens`` are billed as a cache-READ (the full-response reuse
        BCU), independent of the route premium; the caller sets ``route_class="none"`` so only gateway +
        the reuse cache-read charge.
      * ``request_type="cancelled"`` -> the caller passes only the PARTIAL ``output_tokens`` actually
        generated; the meter does the rest normally.
    """
    resolved_rate = per_bcu_rate_usd if per_bcu_rate_usd is not None else per_bcu_rate_usd_for_plan(plan)

    if not billable:
        return _zero_result(request_type=request_type, per_bcu_rate_usd=resolved_rate, route_class=route_class, provider_mode=provider_mode, notes=notes)

    # Errored with no provider tokens (and no work done) -> 0 BCU. Nothing was computed downstream, so even
    # the gateway SKU is suppressed. (A request that DID generate partial tokens is "cancelled", not this.)
    no_work = (
        max(0, optimized_input_tokens) == 0
        and max(0, output_tokens) == 0
        and max(0, cache_read_tokens) == 0
        and max(0, cache_write_tokens) == 0
        and max(0, compression_input_tokens) == 0
        and max(0, eval_tokens) == 0
        and max(0, reuse_tokens) == 0
    )
    if not has_provider_tokens and (request_type in {"error", "errored"} or no_work):
        return _zero_result(request_type=request_type or "error", per_bcu_rate_usd=resolved_rate, route_class=ROUTE_CLASS_NONE, provider_mode=provider_mode, notes=notes)

    route_class = route_class if route_class in _ROUTE_CLASS_RATE else ROUTE_CLASS_SIMPLE
    breakdown: dict[str, int] = {}

    # Gateway: every billable, computed request pays it.
    breakdown["gateway"] = SKU_GATEWAY_MICRO_BCU

    route_rate = _ROUTE_CLASS_RATE[route_class]
    if route_rate > 0:
        breakdown[f"route_{route_class}"] = route_rate

    opt_in = _per_1k(SKU_OPT_INPUT_MICRO_BCU_PER_1K, optimized_input_tokens)
    if opt_in:
        breakdown["optimization_input"] = opt_in
    opt_out = _per_1k(SKU_OPT_OUTPUT_MICRO_BCU_PER_1K, output_tokens)
    if opt_out:
        breakdown["optimization_output"] = opt_out

    # A full-response reuse bills the reused tokens as a cache-read (the reuse BCU). Fold it into the
    # cache-read signal so the meter has one cache-read channel.
    total_cache_read = max(0, cache_read_tokens) + (max(0, reuse_tokens) if request_type == "reuse" else 0)
    cache_read = _per_1k(SKU_CACHE_READ_MICRO_BCU_PER_1K, total_cache_read)
    if cache_read:
        breakdown["cache_read"] = cache_read
    cache_write = _per_1k(SKU_CACHE_WRITE_MICRO_BCU_PER_1K, cache_write_tokens)
    if cache_write:
        breakdown["cache_write"] = cache_write

    compression = _per_1k(SKU_COMPRESSION_MICRO_BCU_PER_1K, compression_input_tokens)
    if compression:
        breakdown["compression"] = compression
    evaluation = _per_1k(SKU_EVAL_MICRO_BCU_PER_1K, eval_tokens)
    if evaluation:
        breakdown["shadow_eval"] = evaluation

    bcu_total_micro = sum(breakdown.values())

    # Fee = bcu_total (micro-BCU) * per-BCU USD rate. micro-BCU and micro-USD share the same 1e6 scale, so
    # multiplying a micro-BCU integer by the dollars-per-BCU rate yields micro-USD directly. Integer path.
    bcu_fee_micro_usd = money.micro_usd_mul(bcu_total_micro, resolved_rate)

    # Provider-mode split (Wave 3). The supplier cost is Byte's provider supply cost in micro-USD.
    #  * BYOK   -> pass_through = 0, premium = 0 (the provider cost is informational, NOT billed).
    #  * MANAGED -> pass_through = supplier cost, premium = round(supplier_cost * margin_pct) (the
    #    procurement spread), both billed on top of the BCU fee.
    supplier_micro = max(0, int(provider_supplier_cost_micro_usd))
    mode = normalize_provider_mode(provider_mode)
    if mode == PROVIDER_MODE_MANAGED:
        pass_through = supplier_micro
        premium = money.micro_usd_mul(supplier_micro, margin_pct) if supplier_micro > 0 else 0
    else:
        pass_through = 0
        premium = 0
    # The value-share rider is layered by the caller AFTER metering (gated on confidence). The meter
    # never suppresses same-model SKUs (cache_read/compression/optimization_input) on a no_baseline row,
    # so the caller's floor can admit them when served-alias pricing is verified; only routing is gated
    # on dual verification, caller-side.
    value_share = 0
    customer_bill = pass_through + bcu_fee_micro_usd + premium + value_share

    return BcuMeterResult(
        billable=True,
        route_class=route_class,
        breakdown=breakdown,
        bcu_total_micro=bcu_total_micro,
        per_bcu_rate_usd=resolved_rate,
        bcu_fee_micro_usd=bcu_fee_micro_usd,
        pass_through_micro_usd=pass_through,
        premium_micro_usd=premium,
        value_share_micro_usd=value_share,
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
    """An embedding request's BCU: optimization-input on embedded tokens, cache-read on cache-served tokens.

    Embeddings have no generated output and no multi-candidate routing. Tokens served from the embedding
    cache skipped the provider, so they bill at the cache-read SKU, not optimization-input; a request that is
    entirely cache hits pays gateway + cache-read only (no route premium), mirroring full-response reuse.
    Pass ``billable=False`` for free/dev keys.
    """
    embedded = max(0, input_tokens)
    return meter_request(
        plan=plan,
        per_bcu_rate_usd=per_bcu_rate_usd,
        route_class=ROUTE_CLASS_SIMPLE if embedded > 0 else ROUTE_CLASS_NONE,
        optimized_input_tokens=embedded,
        output_tokens=0,
        cache_read_tokens=max(0, cache_read_tokens),
        provider_supplier_cost_micro_usd=provider_supplier_cost_micro_usd,
        provider_mode=provider_mode,
        margin_pct=margin_pct,
        request_type="embedding",
        billable=billable,
        has_provider_tokens=embedded > 0,
    )


# Media unit -> evaluated-token-equivalent factors, so the media BCU rides the same SKU table as text. A
# second of audio/video carries this many "processed units" charged at the optimization-input rate; a
# routed frame carries the per-frame factor. Coarse-but-honest server-side units (the caller-supplied media
# cost is recomputed, never trusted), refined per modality in a later wave.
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
    multi_candidate: bool = False,
    provider_supplier_cost_micro_usd: int = 0,
    provider_mode: str = PROVIDER_MODE_BYOK,
    margin_pct: Decimal | float | int | str = 0,
    billable: bool = True,
) -> BcuMeterResult:
    """A media request's BCU on the duration/units actually processed. PURE.

    Audio/video bill on duration (seconds * the per-second unit factor); image/frame work bills on the
    frame count. The processed units are charged at the optimization-input SKU so media shares one rate
    table with text. Route class is multi when a multi-candidate media compare ran, else simple.
    """
    seconds = max(0, duration_ms) / 1000.0
    if modality == "video":
        duration_units = int(round(seconds * MEDIA_UNITS_PER_VIDEO_SECOND))
    elif modality in {"audio", "voice"}:
        duration_units = int(round(seconds * MEDIA_UNITS_PER_AUDIO_SECOND))
    else:
        duration_units = 0
    # A real sub-second clip must never round to 0 units (it would meter as no-provider-work
    # and bill nothing for a paid call); floor a positive duration to at least the gateway unit.
    if duration_ms > 0 and duration_units == 0 and modality in {"video", "audio", "voice"}:
        duration_units = 1
    frame_units = max(0, frames) * MEDIA_UNITS_PER_FRAME
    processed_units = duration_units + frame_units
    return meter_request(
        plan=plan,
        per_bcu_rate_usd=per_bcu_rate_usd,
        route_class=ROUTE_CLASS_MULTI if multi_candidate else ROUTE_CLASS_SIMPLE,
        optimized_input_tokens=processed_units,
        output_tokens=0,
        provider_supplier_cost_micro_usd=provider_supplier_cost_micro_usd,
        provider_mode=provider_mode,
        margin_pct=margin_pct,
        request_type="media",
        billable=billable,
        has_provider_tokens=processed_units > 0,
        notes={"modality": modality, "duration_ms": int(max(0, duration_ms)), "frames": int(max(0, frames))},
    )
