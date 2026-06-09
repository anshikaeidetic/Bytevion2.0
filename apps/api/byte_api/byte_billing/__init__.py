"""Byte billing (Wave 3): the GATED-INERT Razorpay collection layer.

Razorpay is the COLLECTOR, never the source of truth. Byte's own immutable per-request usage ledger
(``byte_usage_ledger``) is the source of truth for the metered BCU fee + managed pass-through; Razorpay only
(a) runs the recurring PLATFORM-FEE subscription and (b) collects a monthly INVOICE/ORDER Byte assembles
from that ledger. Razorpay has NO Stripe-style metered usage records, so nothing about what to bill is ever
read back from Razorpay - the ledger reconciles the invoice.

Everything here is INERT until charging is explicitly enabled: ``billing_enabled()`` requires BOTH the
``BYTE_BILLING_ENABLED`` kill-switch AND a configured ``RAZORPAY_KEY_ID``/``RAZORPAY_KEY_SECRET`` pair. With
either missing the client refuses to make a network call (the calc/record/proof ledgers stay always-on, the
charging side simply does nothing). The default key mode is test (``rzp_test_*``).
"""

from .razorpay_client import (
    RazorpayClient,
    RazorpayConfigError,
    billing_enabled,
    deterministic_idempotency_key,
    get_razorpay_client,
    verify_webhook_signature,
)

__all__ = [
    "RazorpayClient",
    "RazorpayConfigError",
    "billing_enabled",
    "deterministic_idempotency_key",
    "get_razorpay_client",
    "verify_webhook_signature",
]
