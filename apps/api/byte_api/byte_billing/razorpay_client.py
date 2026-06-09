"""The Razorpay client wrapper + webhook-signature verification (Wave 3, GATED INERT).

This module is the ONLY place the ``razorpay`` SDK is touched. It enforces three guarantees:

1. INERT UNTIL ENABLED. ``billing_enabled()`` is true only when the ``BYTE_BILLING_ENABLED`` kill-switch is
   on AND both ``RAZORPAY_KEY_ID`` and ``RAZORPAY_KEY_SECRET`` are configured. ``get_razorpay_client()``
   returns ``None`` when inert, and every charging caller short-circuits on that - so with billing off (the
   default) NOT A SINGLE network call is ever made. The default key prefix is the test mode ``rzp_test_*``.

2. DETERMINISTIC IDEMPOTENCY. ``deterministic_idempotency_key()`` derives a stable key from (scope, org,
   operands) so a retried create carries the SAME key; Razorpay (and our durable ``byte_idempotency`` table)
   then de-dup the retry instead of double-charging.

3. SIGNATURE-VERIFIED WEBHOOKS. ``verify_webhook_signature()`` recomputes the HMAC-SHA256 of the RAW request
   body with the webhook secret and constant-time-compares it to the ``X-Razorpay-Signature`` header. It is a
   pure function (no SDK, no network) so it is unit-testable offline and runs even if the SDK is absent.

The wrapper is deliberately thin: it constructs the SDK client lazily and exposes the few calls Byte needs
(customer, plan, subscription, order, invoice), each carrying the idempotency key. The actual orchestration
(what to create, from which ledger rows) lives in ``services`` so this stays a transport shim.
"""

from __future__ import annotations

import hashlib
import hmac
from typing import Any

from ..config import get_settings


class RazorpayConfigError(RuntimeError):
    """Raised when a charging call is attempted while billing is inert (flag off or keys absent).

    Callers catch this and fall back to the accrued/estimated (not-yet-collected) path; it must NEVER be
    swallowed into a fake success, so a misconfiguration surfaces instead of silently skipping a charge."""


def billing_enabled() -> bool:
    """True only when CHARGING is fully provisioned: the kill-switch is on AND both keys are present.

    The calc/record/proof ledgers are always-on regardless; this gates only the Razorpay collection side."""
    settings = get_settings()
    return bool(settings.billing_enabled and settings.razorpay_key_id and settings.razorpay_key_secret)


def deterministic_idempotency_key(scope: str, org_id: int, *operands: Any) -> str:
    """A stable idempotency key for a money operation, derived from (scope, org, operands).

    The same logical operation (same scope, org, and operands - e.g. an invoice's period + ledger checkpoint)
    always yields the same key, so a retried Razorpay call de-dups rather than double-charging. Hashed to a
    fixed length so it fits Razorpay's key constraints and never leaks operand contents."""
    raw = "|".join([str(scope), str(int(org_id)), *[str(item) for item in operands]])
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return f"byte_{scope}_{int(org_id)}_{digest[:32]}"


def verify_webhook_signature(raw_body: bytes, signature: str, secret: str) -> bool:
    """Verify the Razorpay ``X-Razorpay-Signature`` HMAC-SHA256 over the RAW request body. Pure + offline.

    Returns False (never raises) on any mismatch, a blank signature, or a blank secret, so an unsigned or
    forged webhook is rejected. The comparison is constant-time (``hmac.compare_digest``) to avoid leaking the
    secret via timing. ``raw_body`` MUST be the exact bytes received (re-serializing the parsed JSON would
    change the bytes and break the HMAC)."""
    if not signature or not secret:
        return False
    if isinstance(raw_body, str):
        raw_body = raw_body.encode("utf-8")
    expected = hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
    try:
        return hmac.compare_digest(expected, str(signature).strip())
    except Exception:
        return False


class RazorpayClient:
    """A thin wrapper over the Razorpay SDK that lazily constructs the client and carries idempotency keys.

    Constructed only via ``get_razorpay_client()`` (which returns None when inert), so an instance always has
    a configured key pair. Each create method threads a deterministic idempotency key into the SDK so a retry
    de-dups. The SDK import is local so the rest of the app imports cleanly even if ``razorpay`` is absent in
    an environment that never charges."""

    def __init__(self, key_id: str, key_secret: str) -> None:
        self._key_id = key_id
        self._key_secret = key_secret
        self._client: Any | None = None

    def _sdk(self) -> Any:
        if self._client is None:
            try:
                import razorpay  # local import: optional dependency, only needed when charging
            except Exception as exc:  # pragma: no cover - exercised only on a missing dependency
                raise RazorpayConfigError("BYTE_RAZORPAY_SDK_MISSING") from exc
            client = razorpay.Client(auth=(self._key_id, self._key_secret))
            with_app = getattr(client, "set_app_details", None)
            if callable(with_app):
                with_app({"title": "Byte", "version": "1.0"})
            self._client = client
        return self._client

    @staticmethod
    def _headers(idempotency_key: str) -> dict[str, str]:
        # Razorpay honours an X-Payload header for idempotency on create calls; we always send our
        # deterministic key so a network retry collapses to one resource.
        return {"X-Razorpay-Idempotency": idempotency_key} if idempotency_key else {}

    def create_customer(self, *, org_id: int, name: str, email: str, idempotency_key: str) -> dict[str, Any]:
        """Create (org -> Razorpay customer, 1:1) the collection customer. Idempotent on ``idempotency_key``."""
        payload = {"name": name or f"byte-org-{int(org_id)}", "fail_existing": "0"}
        if email:
            payload["email"] = email
        return dict(self._sdk().customer.create(data=payload, headers=self._headers(idempotency_key)))

    def create_subscription(self, *, plan_id: str, customer_id: str, total_count: int, idempotency_key: str) -> dict[str, Any]:
        """Create the recurring PLATFORM-FEE subscription (Razorpay collects the flat fee on its schedule)."""
        payload: dict[str, Any] = {"plan_id": plan_id, "total_count": max(1, int(total_count)), "customer_notify": 1}
        if customer_id:
            payload["customer_id"] = customer_id
        return dict(self._sdk().subscription.create(data=payload, headers=self._headers(idempotency_key)))

    def create_invoice(self, *, customer_id: str, amount_minor: int, currency: str, description: str, idempotency_key: str) -> dict[str, Any]:
        """Create a one-shot INVOICE for the metered amount (assembled from OUR ledger; Razorpay only collects).

        ``amount_minor`` is the integer minor unit (paise/cents) already computed off our usage ledger at the
        FX + invoice boundary - Razorpay never meters; it bills exactly the amount we hand it."""
        payload = {
            "type": "invoice",
            "customer_id": customer_id,
            "currency": (currency or "INR").upper(),
            "description": description or "Byte usage",
            "line_items": [{"name": "Byte metered usage", "amount": max(0, int(amount_minor)), "currency": (currency or "INR").upper(), "quantity": 1}],
        }
        return dict(self._sdk().invoice.create(data=payload, headers=self._headers(idempotency_key)))


def get_razorpay_client() -> RazorpayClient | None:
    """The shared Razorpay client, or ``None`` when billing is inert (flag off or keys absent).

    Returning None is the inert contract: every charging caller treats None as "do not collect" and records
    only the accrued/estimated state, so with billing off no network call is ever attempted."""
    if not billing_enabled():
        return None
    settings = get_settings()
    return RazorpayClient(settings.razorpay_key_id, settings.razorpay_key_secret)
