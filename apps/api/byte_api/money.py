"""Byte money - the ONE integer-minor-unit money module (Wave 2).

THE INVARIANT this module exists to enforce: a float NEVER reaches a stored money column. Every money
value persisted on a ByteRequest (or rolled into an invoice) is an INTEGER in a fixed minor unit, and every
conversion that produces one runs through a single fixed ``Decimal`` context with ``ROUND_HALF_UP``. Callers
do money math in ``Decimal`` and persist the integer micro-units these helpers return; the reverse helpers
reconstitute an exact ``Decimal`` for display/aggregation. The round trip ``from_x(to_x(value)) == value`` is
exact for any value representable at the unit's resolution (asserted in tests).

Units:
  * micro-USD   : 1 USD = 1_000_000 micro-USD. The per-request revenue/cost columns.
  * micro-BCU   : 1 BCU = 1_000_000 micro-BCU. The per-request metered Byte Compute Unit columns.
  * cents       : the invoice boundary. ``to_cents`` converts an integer micro-USD amount (already in the
                  invoice currency) to the currency's integer minor unit (paise for INR, cents for USD,
                  and the zero-decimal currencies stay whole units). This conversion + rounding happens
                  ONCE, at the invoice boundary, never per request.

Nothing here touches the DB or any provider; it is pure arithmetic so tests seed exact values and assert the
round trip and the ROUND_HALF_UP behaviour deterministically.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Context, Decimal, localcontext

# A fixed, generous precision so an intermediate product (a per-million price times a token count, or a
# per-BCU rate times a micro-BCU count) never loses significant digits before we quantize to the integer
# minor unit. 34 sig digits == IEEE 754-2008 decimal128; ROUND_HALF_UP is the documented money rounding.
_MONEY_CONTEXT = Context(prec=34, rounding=ROUND_HALF_UP)

# Minor-unit scales.
MICRO_PER_USD = 1_000_000
MICRO_PER_BCU = 1_000_000

# Currencies whose smallest unit is the whole unit (no minor unit). For these ``to_cents`` returns whole
# units, never multiplying by 100. INR/USD/EUR/GBP are 2-decimal; this set is the common zero-decimal set.
_ZERO_DECIMAL_CURRENCIES = frozenset({"JPY", "KRW", "VND", "CLP", "ISK", "HUF", "TWD", "UGX", "XAF", "XOF"})

# Three-decimal (millime) currencies, included for completeness so a Razorpay/international invoice never
# silently truncates a 3-decimal currency to cents.
_THREE_DECIMAL_CURRENCIES = frozenset({"BHD", "KWD", "OMR", "JOD", "TND", "IQD", "LYD"})


def _to_decimal(value: Decimal | float | int | str) -> Decimal:
    """Coerce an input to ``Decimal`` inside the fixed money context.

    A ``float`` is routed through ``str`` first so the binary-float artefact (e.g. ``0.1`` -> the exact
    ``Decimal('0.1')``, not ``0.1000000000000000055...``) never poisons the rounding. ``Decimal``/``int``/
    ``str`` pass straight through. This is the ONLY place a float is allowed to enter money math.
    """
    if isinstance(value, Decimal):
        return value
    if isinstance(value, float):
        return Decimal(str(value))
    return Decimal(value)


def to_micro_usd(value: Decimal | float | int | str) -> int:
    """USD (as Decimal/float/int) -> integer micro-USD, ROUND_HALF_UP. The stored-column gateway."""
    with localcontext(_MONEY_CONTEXT):
        scaled = _to_decimal(value) * MICRO_PER_USD
        return int(scaled.quantize(Decimal(1), rounding=ROUND_HALF_UP))


def from_micro_usd(micro_usd: int) -> Decimal:
    """Integer micro-USD -> exact USD ``Decimal`` (6 dp). Inverse of ``to_micro_usd`` at micro resolution."""
    with localcontext(_MONEY_CONTEXT):
        return (Decimal(int(micro_usd)) / MICRO_PER_USD).quantize(Decimal("0.000001"))


def to_micro_bcu(value: Decimal | float | int | str) -> int:
    """BCU (as Decimal/float/int) -> integer micro-BCU, ROUND_HALF_UP."""
    with localcontext(_MONEY_CONTEXT):
        scaled = _to_decimal(value) * MICRO_PER_BCU
        return int(scaled.quantize(Decimal(1), rounding=ROUND_HALF_UP))


def from_micro_bcu(micro_bcu: int) -> Decimal:
    """Integer micro-BCU -> exact BCU ``Decimal`` (6 dp). Inverse of ``to_micro_bcu``."""
    with localcontext(_MONEY_CONTEXT):
        return (Decimal(int(micro_bcu)) / MICRO_PER_BCU).quantize(Decimal("0.000001"))


def _minor_unit_exponent(currency: str) -> int:
    """The number of decimal places in ``currency``'s minor unit (2 for INR/USD, 0 for JPY, 3 for KWD)."""
    code = (currency or "USD").strip().upper()
    if code in _ZERO_DECIMAL_CURRENCIES:
        return 0
    if code in _THREE_DECIMAL_CURRENCIES:
        return 3
    return 2


def to_cents(micro_usd: int, currency: str) -> int:
    """Integer micro-USD (already in ``currency``) -> the currency's integer minor unit, ROUND_HALF_UP.

    THE INVOICE BOUNDARY. ``micro_usd`` is an amount ALREADY denominated in ``currency`` (FX conversion, when
    it applies, happens upstream against a frozen snapshot - this only changes the unit scale). For a
    2-decimal currency the result is cents/paise; for a zero-decimal currency (JPY) it is whole units; for a
    3-decimal currency (KWD) it is millimes. The single rounding step lives here so the monthly aggregate
    rounds ONCE, not per request.
    """
    exponent = _minor_unit_exponent(currency)
    with localcontext(_MONEY_CONTEXT):
        units = _to_decimal(int(micro_usd)) / MICRO_PER_USD  # whole currency units (Decimal, exact)
        minor = units * (Decimal(10) ** exponent)
        return int(minor.quantize(Decimal(1), rounding=ROUND_HALF_UP))


def micro_usd_mul(micro: int, factor: Decimal | float | int | str) -> int:
    """Multiply an integer micro-USD amount by a Decimal factor, returning integer micro-USD (HALF_UP).

    Used for rate math that must stay integer end-to-end (e.g. a per-BCU rate applied to a micro-BCU count
    where the rate is dollars-per-BCU): the caller keeps everything in micro-units and never materialises a
    float. ``factor`` is coerced through the float-safe path.
    """
    with localcontext(_MONEY_CONTEXT):
        scaled = (_to_decimal(int(micro)) * _to_decimal(factor)).quantize(Decimal(1), rounding=ROUND_HALF_UP)
        return int(scaled)


# FX is carried as an integer micro-rate: 1 unit-of-invoice-currency per USD == ``MICRO_PER_USD`` micro-rate,
# so ``fx_micro = round(rate * 1_000_000)``. A USD micro-amount times the micro-rate / 1e6 = the invoice-
# currency micro-amount. Freezing the rate as an integer keeps the whole FX path off floats.
FX_MICRO_IDENTITY = MICRO_PER_USD  # rate 1.0 (USD-denominated invoice, no conversion)


def fx_micro_from_rate(rate: Decimal | float | int | str) -> int:
    """A USD->invoice-currency FX rate (currency units per 1 USD) -> the integer micro-rate to freeze.

    Stored on the subscription/invoice as ``fx_usd_to_currency_micro`` so the conversion is deterministic and
    float-free. A non-positive/blank rate falls back to identity (treat the invoice as USD-denominated)."""
    with localcontext(_MONEY_CONTEXT):
        scaled = (_to_decimal(rate) * MICRO_PER_USD).quantize(Decimal(1), rounding=ROUND_HALF_UP)
        value = int(scaled)
    return value if value > 0 else FX_MICRO_IDENTITY


def convert_micro_usd(micro_usd: int, fx_usd_to_currency_micro: int) -> int:
    """Integer micro-USD -> integer micro-INVOICE-CURRENCY via a frozen integer FX micro-rate (HALF_UP).

    THE FX BOUNDARY. ``fx_usd_to_currency_micro`` is the pinned ``fx_micro_from_rate`` value (e.g. ~83.2 INR
    per USD -> 83_200_000). The result is still in micro-units of the invoice currency; ``to_cents`` then
    rounds it ONCE to the currency's minor unit at the invoice. Identity rate leaves the amount unchanged."""
    rate = int(fx_usd_to_currency_micro) if int(fx_usd_to_currency_micro) > 0 else FX_MICRO_IDENTITY
    with localcontext(_MONEY_CONTEXT):
        scaled = (_to_decimal(int(micro_usd)) * Decimal(rate) / MICRO_PER_USD).quantize(Decimal(1), rounding=ROUND_HALF_UP)
        return int(scaled)
