from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    String,
    Text,
    TypeDecorator,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .crypto import decrypt_text, encrypt_text
from .db import Base


class EncryptedText(TypeDecorator):
    """A TEXT column transparently encrypted at rest with the Byte data key
    (HIPAA §164.312(a)(2)(iv) / SOC 2 CC6). Reads tolerate legacy plaintext rows,
    so enabling it on an existing column needs no backfill."""

    impl = Text
    cache_ok = True

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        return encrypt_text(str(value))

    def process_result_value(self, value, dialect):
        if value is None:
            return None
        if isinstance(value, str) and value.startswith("gAAAA"):
            try:
                return decrypt_text(value)
            except ValueError:
                return value
        return value

class Organization(Base):
    __tablename__ = "byte_organizations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(160), default="Byte Workspace")
    slug: Mapped[str] = mapped_column(String(120), default="byte-workspace", index=True)
    plan: Mapped[str] = mapped_column(String(40), default="free")
    token_limit: Mapped[int] = mapped_column(Integer, default=1_000_000)
    retention_days: Mapped[int] = mapped_column(Integer, default=0)
    raw_content_retention: Mapped[bool] = mapped_column(Boolean, default=False)
    base_currency: Mapped[str] = mapped_column(String(8), default="USD")
    # Provider supply mode (Wave 3). ``byok`` (default, additive) = the org brings its own provider keys, so
    # Byte never bills the provider cost: customer_bill = the BCU fee only (provider cost stays informational
    # on the savings/proof ledger). ``managed`` = Byte procures the provider supply and resells it, so the
    # invoice carries pass_through (Byte's supplier cost) + a procurement premium (the margin_pct spread) on
    # top of the BCU fee. Every existing org reads back ``byok`` (the additive server default), so the deploy
    # is purely additive and never changes an existing customer's bill.
    provider_mode: Mapped[str] = mapped_column(String(16), default="byok")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

class ByteMcpServer(Base):
    # Per-org registry of upstream MCP servers. Auth headers are encrypted.
    __tablename__ = "byte_mcp_servers"
    __table_args__ = (UniqueConstraint("org_id", "name", name="uq_byte_mcp_servers_org_name"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    name: Mapped[str] = mapped_column(String(80))
    url: Mapped[str] = mapped_column(String(500), default="")
    transport: Mapped[str] = mapped_column(String(20), default="http")
    headers_cipher: Mapped[str] = mapped_column(Text, default="")
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

class ByteUser(Base):
    __tablename__ = "byte_users"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    email: Mapped[str] = mapped_column(String(320), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(Text)
    role: Mapped[str] = mapped_column(String(40), default="member")
    google_sub: Mapped[str | None] = mapped_column(String(64), unique=True, nullable=True, index=True)
    mfa_secret: Mapped[str] = mapped_column(String(64), default="")
    mfa_enabled: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

class ByteRefreshToken(Base):
    __tablename__ = "byte_refresh_tokens"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("byte_users.id"), index=True)
    token_hash: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    revoked: Mapped[bool] = mapped_column(Boolean, default=False)
    ip_address: Mapped[str] = mapped_column(String(64), default="")
    user_agent: Mapped[str] = mapped_column(String(320), default="")
    client_name: Mapped[str] = mapped_column(String(160), default="")
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

class ByteEndpoint(Base):
    __tablename__ = "byte_endpoints"
    __table_args__ = (UniqueConstraint("org_id", "label", name="uq_byte_endpoints_org_label"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    label: Mapped[str] = mapped_column(String(160), index=True)
    endpoint_cipher: Mapped[str] = mapped_column(Text)
    secret_cipher: Mapped[str] = mapped_column(Text)
    adapter_profile: Mapped[str] = mapped_column(String(80), default="byte_adapter")
    status: Mapped[str] = mapped_column(String(40), default="ready")
    secret_last4: Mapped[str] = mapped_column(String(8), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    aliases: Mapped[list[ByteAlias]] = relationship(back_populates="endpoint")

class ByteAlias(Base):
    __tablename__ = "byte_aliases"
    __table_args__ = (UniqueConstraint("org_id", "alias", name="uq_byte_aliases_org_alias"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    endpoint_id: Mapped[int] = mapped_column(ForeignKey("byte_endpoints.id"), index=True)
    alias: Mapped[str] = mapped_column(String(120), index=True)
    model_cipher: Mapped[str] = mapped_column(Text)
    input_price_per_million: Mapped[float] = mapped_column(Float, default=0.0)
    output_price_per_million: Mapped[float] = mapped_column(Float, default=0.0)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    endpoint: Mapped[ByteEndpoint] = relationship(back_populates="aliases")

class ByteModelConnection(Base):
    __tablename__ = "byte_model_connections"
    __table_args__ = (UniqueConstraint("org_id", "label", name="uq_byte_model_connections_org_label"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    created_by: Mapped[str] = mapped_column(String(36), default="")
    endpoint_id: Mapped[int | None] = mapped_column(ForeignKey("byte_endpoints.id"), nullable=True, index=True)
    label: Mapped[str] = mapped_column(String(160), index=True)
    base_url_cipher: Mapped[str] = mapped_column(Text)
    secret_cipher: Mapped[str] = mapped_column(Text)
    adapter_profile: Mapped[str] = mapped_column(String(80), default="byte_adapter")
    default_model_prefix: Mapped[str] = mapped_column(String(80), default="")
    status: Mapped[str] = mapped_column(String(40), default="configured")
    secret_last4: Mapped[str] = mapped_column(String(8), default="")
    last_fetch_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_error: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

class BytePricingSnapshot(Base):
    __tablename__ = "byte_pricing_snapshots"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    org_id: Mapped[int | None] = mapped_column(ForeignKey("byte_organizations.id"), nullable=True, index=True)
    connection_id: Mapped[int | None] = mapped_column(ForeignKey("byte_model_connections.id"), nullable=True, index=True)
    model_id: Mapped[str] = mapped_column(String(240), index=True)
    input_price_per_million: Mapped[float] = mapped_column(Float, default=0.0)
    output_price_per_million: Mapped[float] = mapped_column(Float, default=0.0)
    currency: Mapped[str] = mapped_column(String(8), default="USD")
    source_type: Mapped[str] = mapped_column(String(40), default="model_endpoint")
    source_label: Mapped[str] = mapped_column(String(160), default="Byte Pricing Catalog")
    source_url_hash: Mapped[str] = mapped_column(String(128), default="")
    raw_hash: Mapped[str] = mapped_column(String(128), default="")
    status: Mapped[str] = mapped_column(String(40), default="verified")
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

class ByteBcuRateCard(Base):
    """An effective-dated BCU rate-card snapshot (Wave 2), mirroring the BytePricingSnapshot pattern.

    One row freezes a per-BCU USD rate for a tier (list/growth/enterprise) over an effective window. A
    request pins the rate-card snapshot it was metered against (``bcu_rate_snapshot_id``), so re-carding is
    forward-only and a historical row keeps quoting its pinned rate. ``status`` active|superseded and
    ``confidence`` mirror the pricing-snapshot provenance fields. ``org_id`` NULL = the global default card.
    """

    __tablename__ = "byte_bcu_rate_cards"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    org_id: Mapped[int | None] = mapped_column(ForeignKey("byte_organizations.id"), nullable=True, index=True)
    tier: Mapped[str] = mapped_column(String(40), default="list", index=True)
    per_bcu_micro_usd: Mapped[int] = mapped_column(BigInteger, default=10_000)
    currency: Mapped[str] = mapped_column(String(8), default="USD")
    status: Mapped[str] = mapped_column(String(40), default="active")
    confidence: Mapped[float] = mapped_column(Float, default=1.0)
    source_label: Mapped[str] = mapped_column(String(160), default="Byte BCU Rate Card")
    effective_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

class ByteUsageLedger(Base):
    """The per-request itemized BCU usage ledger (Wave 2) - the immutable source of truth for revenue.

    One append-only row per BILLABLE request capturing the metered micro-BCU + the invoice-grade micro-USD
    decomposition (all INTEGER micro-units; a float never lands here). The monthly Razorpay invoice (Wave 3)
    is assembled from these rows and must reconcile to them to the cent. Non-billable rows (free/dev/probe)
    are NOT written here, so the ledger is exactly the billable population.
    """

    __tablename__ = "byte_usage_ledger"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    request_id: Mapped[int] = mapped_column(Integer, index=True, default=0)
    surface: Mapped[str] = mapped_column(String(80), default="byte")
    request_type: Mapped[str] = mapped_column(String(40), default="normal")
    service_class: Mapped[str] = mapped_column(String(40), default="exact_endpoint")
    bcu_total_micro: Mapped[int] = mapped_column(BigInteger, default=0)
    bcu_breakdown_json: Mapped[str] = mapped_column(Text, default="{}")
    bcu_fee_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    pass_through_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    premium_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    value_share_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    customer_bill_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    byte_supplier_cost_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    bcu_rate_snapshot_id: Mapped[str] = mapped_column(String(36), default="")
    invoice_currency: Mapped[str] = mapped_column(String(8), default="INR")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), index=True)

class BytePlan(Base):
    """A billable plan template (Wave 3): the recurring platform fee + included BCU + overage rate + seats.

    All money is INTEGER micro-USD (a float never lands in a money column). ``platform_fee_micro_usd`` is the
    recurring subscription fee Razorpay collects; ``included_bcu_micro`` is the monthly micro-BCU allowance
    drawn down before overage; ``overage_rate_micro_usd`` is the per-BCU overage price (micro-USD per 1 BCU)
    once the allowance is exhausted; ``seats`` is the included seat count (a seat/quota gate enforces it).
    ``provider_mode`` is the plan's default supply mode and ``bcu_tier`` resolves the per-BCU rate. Additive
    table; empty until plans are provisioned, so the deploy never changes existing behaviour."""

    __tablename__ = "byte_plans"
    __table_args__ = (UniqueConstraint("slug", name="uq_byte_plans_slug"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    slug: Mapped[str] = mapped_column(String(80), index=True)
    name: Mapped[str] = mapped_column(String(160), default="")
    platform_fee_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    included_bcu_micro: Mapped[int] = mapped_column(BigInteger, default=0)
    overage_rate_micro_usd: Mapped[int] = mapped_column(BigInteger, default=10_000)
    seats: Mapped[int] = mapped_column(Integer, default=1)
    provider_mode: Mapped[str] = mapped_column(String(16), default="byok")
    bcu_tier: Mapped[str] = mapped_column(String(40), default="list")
    monthly_value_share_cap_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    currency: Mapped[str] = mapped_column(String(8), default="INR")
    status: Mapped[str] = mapped_column(String(40), default="active")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

class ByteSubscription(Base):
    """One org's subscription to a plan (Wave 3): the local FSM + the Razorpay binding (1:1 per org).

    ``status`` is a finite-state machine: trialing -> active -> past_due -> canceled (the webhook receiver
    advances it from Razorpay events, never the usage source of truth). ``committed_bcu_micro`` is the
    high-water mark used for a committed-use floor (``committed = max(committed, metered)``). The Razorpay
    customer/subscription/plan ids bind this org to exactly one Razorpay customer (org -> customer 1:1).
    ``invoice_currency`` pins the ONE currency for every invoice + per-request row of this subscription, and
    ``fx_usd_to_currency_micro`` freezes the USD->invoice-currency FX rate (micro = 1e6 * rate) so a USD
    micro-cost converts deterministically at the invoice. Unique per org; inert until billing is provisioned."""

    __tablename__ = "byte_subscriptions"
    __table_args__ = (UniqueConstraint("org_id", name="uq_byte_subscriptions_org"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    plan_id: Mapped[int] = mapped_column(ForeignKey("byte_plans.id"), index=True)
    status: Mapped[str] = mapped_column(String(40), default="trialing")
    current_period_start: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    current_period_end: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    committed_bcu_micro: Mapped[int] = mapped_column(BigInteger, default=0)
    seats_purchased: Mapped[int] = mapped_column(Integer, default=0)
    razorpay_plan_id: Mapped[str] = mapped_column(String(80), default="")
    razorpay_subscription_id: Mapped[str] = mapped_column(String(80), default="", index=True)
    razorpay_customer_id: Mapped[str] = mapped_column(String(80), default="", index=True)
    invoice_currency: Mapped[str] = mapped_column(String(8), default="INR")
    fx_usd_to_currency_micro: Mapped[int] = mapped_column(BigInteger, default=1_000_000)
    fx_snapshot_id: Mapped[str] = mapped_column(String(64), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

class ByteSeat(Base):
    """A seat (member) consumed against a subscription's seat quota (Wave 3).

    One row per assigned principal (a user id). The seat/quota gate counts the active rows for an org and
    refuses (429) to mint a new seat past ``ByteSubscription.seats_purchased`` (or the plan's ``seats``).
    Additive table; empty until seats are assigned."""

    __tablename__ = "byte_seats"
    __table_args__ = (UniqueConstraint("org_id", "principal_id", name="uq_byte_seats_org_principal"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    principal_id: Mapped[str] = mapped_column(String(64), default="")
    status: Mapped[str] = mapped_column(String(40), default="active")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

class ByteUsageMeter(Base):
    """The integer-cumulative per-(org, period) micro-BCU meter (Wave 3) for included-BCU drawdown + overage.

    A single row per org per billing period accumulates the metered micro-BCU and the metered customer_bill
    (both INTEGER micro-units). Included-BCU drawdown and the overage bands read this cumulative so the
    allowance crosses mid-month naturally; ``committed_bcu_micro`` mirrors the subscription high-water mark.
    Distinct from the append-only ByteUsageLedger (one row per request): this is the rolled-up period meter
    the enforcement gate reads cheaply. Additive table."""

    __tablename__ = "byte_usage_meter"
    __table_args__ = (UniqueConstraint("org_id", "period_start", name="uq_byte_usage_meter_org_period"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    period_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), index=True)
    period_end: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    metered_bcu_micro: Mapped[int] = mapped_column(BigInteger, default=0)
    metered_customer_bill_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    committed_bcu_micro: Mapped[int] = mapped_column(BigInteger, default=0)
    invoice_currency: Mapped[str] = mapped_column(String(8), default="INR")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

class ByteBillingInvoice(Base):
    """A monthly invoice assembled from OUR usage ledger (Wave 3) - the local record Razorpay only collects.

    Razorpay has NO Stripe-style metered usage records, so this invoice is built from the immutable
    ByteUsageLedger (the source of truth) and reconciles to it to the cent. All money is INTEGER: the per-
    request micro-USD lines roll up here, then ``total_minor_units`` is the ONE conversion to the invoice
    currency's minor unit (paise/cents) at the FX snapshot + invoice boundary. ``status`` open -> finalized
    -> paid/failed/refunded; once finalized the invoice is SEALED (the receipt-checkpoint head is the seal
    boundary - a late webhook event for a sealed period lands in the NEXT period, never reopens this one).
    ``razorpay_invoice_id`` / ``razorpay_order_id`` bind the collection object. Additive table."""

    __tablename__ = "byte_billing_invoices"
    __table_args__ = (UniqueConstraint("org_id", "period_start", name="uq_byte_billing_invoices_org_period"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    subscription_id: Mapped[int | None] = mapped_column(ForeignKey("byte_subscriptions.id"), nullable=True, index=True)
    period_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), index=True)
    period_end: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    pass_through_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    platform_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    bcu_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    premium_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    value_share_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    customer_bill_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    total_minor_units: Mapped[int] = mapped_column(BigInteger, default=0)
    invoice_currency: Mapped[str] = mapped_column(String(8), default="INR")
    fx_usd_to_currency_micro: Mapped[int] = mapped_column(BigInteger, default=1_000_000)
    status: Mapped[str] = mapped_column(String(40), default="open")
    sealed: Mapped[bool] = mapped_column(Boolean, default=False)
    ledger_checkpoint_id: Mapped[int] = mapped_column(BigInteger, default=0)
    razorpay_invoice_id: Mapped[str] = mapped_column(String(80), default="", index=True)
    razorpay_order_id: Mapped[str] = mapped_column(String(80), default="", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

class ByteIdempotency(Base):
    """The durable money-path idempotency table (Wave 3), replacing the in-memory store for money paths.

    The in-memory idempotency map evicts under load (unsafe for money), so every money mutation (a Razorpay
    create call, a plan/subscription mutation) records a row here keyed by (scope, org_id, key). A re-issue
    with the same key + same ``fingerprint`` replays ``response_json``; a different fingerprint is a conflict.
    Every Razorpay call carries a DETERMINISTIC idempotency key derived from this table so a retried network
    call never double-charges. ``status`` pending|completed|failed lets an in-flight call be distinguished
    from a settled one. Append-only/upsert; durable across restarts (unlike the in-memory store)."""

    __tablename__ = "byte_idempotency"
    __table_args__ = (UniqueConstraint("scope", "org_id", "key", name="uq_byte_idempotency_scope_org_key"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    scope: Mapped[str] = mapped_column(String(80), default="", index=True)
    org_id: Mapped[int] = mapped_column(Integer, default=0, index=True)
    key: Mapped[str] = mapped_column(String(200), default="")
    fingerprint: Mapped[str] = mapped_column(String(128), default="")
    response_json: Mapped[str] = mapped_column(Text, default="{}")
    status: Mapped[str] = mapped_column(String(40), default="pending")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

class ByteWebhookEvent(Base):
    """A de-dup ledger of processed Razorpay webhook events (Wave 3).

    The webhook receiver verifies the X-Razorpay-Signature HMAC-SHA256 over the RAW body, then records the
    Razorpay event id here BEFORE acting. A replayed event whose id already exists is ignored (de-dup), so a
    Razorpay retry can never double-apply a state transition. ``event_type`` records the kind for audit; only
    LOCAL subscription/invoice state is updated from an event, never the usage source of truth. Durable so
    de-dup survives a restart. Append-only."""

    __tablename__ = "byte_webhook_events"
    __table_args__ = (UniqueConstraint("provider", "event_id", name="uq_byte_webhook_events_provider_event"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    provider: Mapped[str] = mapped_column(String(40), default="razorpay", index=True)
    event_id: Mapped[str] = mapped_column(String(120), default="", index=True)
    event_type: Mapped[str] = mapped_column(String(80), default="")
    org_id: Mapped[int] = mapped_column(Integer, default=0, index=True)
    status: Mapped[str] = mapped_column(String(40), default="processed")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

class ByteProviderModel(Base):
    __tablename__ = "byte_provider_models"
    __table_args__ = (
        UniqueConstraint("org_id", "connection_id", "model_id", name="uq_byte_provider_models_org_connection_model"),
        UniqueConstraint("org_id", "byte_alias", name="uq_byte_provider_models_org_alias"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    connection_id: Mapped[int] = mapped_column(ForeignKey("byte_model_connections.id"), index=True)
    alias_id: Mapped[int | None] = mapped_column(ForeignKey("byte_aliases.id"), nullable=True, index=True)
    model_id: Mapped[str] = mapped_column(String(240), index=True)
    byte_alias: Mapped[str] = mapped_column(String(160), index=True)
    display_label: Mapped[str] = mapped_column(String(240), default="")
    enabled: Mapped[bool] = mapped_column(Boolean, default=False)
    pricing_status: Mapped[str] = mapped_column(String(40), default="pending")
    price_snapshot_id: Mapped[str] = mapped_column(String(36), default="")
    input_price_per_million: Mapped[float] = mapped_column(Float, default=0.0)
    output_price_per_million: Mapped[float] = mapped_column(Float, default=0.0)
    currency: Mapped[str] = mapped_column(String(8), default="USD")
    context_window: Mapped[int] = mapped_column(Integer, default=0)
    capabilities_json: Mapped[str] = mapped_column(Text, default="[]")
    fetched_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_verified_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

class ByteClientKey(Base):
    __tablename__ = "byte_client_keys"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    created_by: Mapped[str] = mapped_column(String(36), default="")
    name: Mapped[str] = mapped_column(String(160))
    key_hash: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    key_prefix: Mapped[str] = mapped_column(String(32))
    harness: Mapped[str] = mapped_column(String(80), default="")
    model_alias: Mapped[str] = mapped_column(String(120), default="")
    principal_id: Mapped[str] = mapped_column(String(36), default="", index=True)
    team_id: Mapped[str] = mapped_column(String(36), default="", index=True)
    cost_center_id: Mapped[str] = mapped_column(String(36), default="", index=True)
    key_type: Mapped[str] = mapped_column(String(24), default="person")
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

class ByteHistoricalOptimizationGateCell(Base):
    """Read-only schema mapping retained for pre-v3 savings receipts."""

    __tablename__ = "byte_optimization_gate_cells"
    __table_args__ = (
        UniqueConstraint(
            "org_id",
            "adapter_profile",
            "endpoint_fingerprint",
            "model_alias",
            "api_surface",
            "workload_family",
            "stream_mode",
            "tool_mode",
            "modality",
            "harness",
            "method_id",
            "method_version",
            name="uq_byte_optimization_gate_cell",
        ),
        Index("ix_byte_optimization_gate_cells_lookup", "org_id", "cell_fingerprint", "activation_state"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    cell_fingerprint: Mapped[str] = mapped_column(String(64), index=True)
    adapter_profile: Mapped[str] = mapped_column(String(80))
    endpoint_fingerprint: Mapped[str] = mapped_column(String(64))
    model_alias: Mapped[str] = mapped_column(String(120))
    api_surface: Mapped[str] = mapped_column(String(80))
    workload_family: Mapped[str] = mapped_column(String(80))
    stream_mode: Mapped[str] = mapped_column(String(20))
    tool_mode: Mapped[str] = mapped_column(String(20))
    modality: Mapped[str] = mapped_column(String(40))
    harness: Mapped[str] = mapped_column(String(80))
    method_id: Mapped[str] = mapped_column(String(80))
    method_version: Mapped[str] = mapped_column(String(40))
    activation_state: Mapped[str] = mapped_column(String(24), default="observing", index=True)
    consecutive_passing_windows: Mapped[int] = mapped_column(Integer, default=0)
    last_window_end_sample_id: Mapped[int] = mapped_column(Integer, default=0)
    latest_window_samples: Mapped[int] = mapped_column(Integer, default=0)
    eligible_samples: Mapped[int] = mapped_column(Integer, default=0)
    cost_reduction_pct: Mapped[float] = mapped_column(Float, default=0.0)
    cost_reduction_lcb_pct: Mapped[float] = mapped_column(Float, default=0.0)
    ttft_delta_ucb_ms: Mapped[float] = mapped_column(Float, default=0.0)
    p50_delta_ucb_ms: Mapped[float] = mapped_column(Float, default=0.0)
    p95_delta_ucb_ms: Mapped[float] = mapped_column(Float, default=0.0)
    observed_direct_p50_ms: Mapped[float] = mapped_column(Float, default=0.0)
    predicted_overhead_ms: Mapped[float] = mapped_column(Float, default=0.0)
    direct_pass_byte_fail_count: Mapped[int] = mapped_column(Integer, default=0)
    last_failure_reason: Mapped[str] = mapped_column(String(240), default="")
    last_evaluated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    activated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    demoted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

class ByteOptimizationPairedSample(Base):
    __tablename__ = "byte_optimization_paired_samples"
    __table_args__ = (Index("ix_byte_optimization_paired_samples_window", "org_id", "gate_cell_id", "created_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    pair_id: Mapped[str] = mapped_column(String(36), unique=True, index=True)
    org_id: Mapped[int | None] = mapped_column(
        ForeignKey("byte_organizations.id"), nullable=True, index=True
    )
    gate_cell_id: Mapped[int | None] = mapped_column(ForeignKey("byte_optimization_gate_cells.id"), nullable=True, index=True)
    request_id: Mapped[int | None] = mapped_column(ForeignKey("byte_requests.id"), nullable=True, index=True)
    certification_id: Mapped[str] = mapped_column(String(36), default="", index=True)
    randomized_order: Mapped[str] = mapped_column(String(20))
    direct_endpoint_identity: Mapped[str] = mapped_column(String(64))
    byte_endpoint_identity: Mapped[str] = mapped_column(String(64))
    direct_payload_hash: Mapped[str] = mapped_column(String(64))
    byte_payload_hash: Mapped[str] = mapped_column(String(64))
    endpoint_identity_match: Mapped[bool] = mapped_column(Boolean, default=True)
    eligible: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    no_opportunity_reason: Mapped[str] = mapped_column(String(120), default="")
    measurement_basis: Mapped[str] = mapped_column(String(40), default="paired_certified")
    direct_usage_state: Mapped[str] = mapped_column(String(24), default="trusted")
    byte_usage_state: Mapped[str] = mapped_column(String(24), default="trusted")
    direct_input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    direct_output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    byte_input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    byte_output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cache_skipped_input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    provider_cached_input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    provider_cache_write_input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    physical_input_tokens_removed: Mapped[int] = mapped_column(Integer, default=0)
    direct_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    byte_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    direct_ttft_ms: Mapped[float] = mapped_column(Float, default=0.0)
    byte_ttft_ms: Mapped[float] = mapped_column(Float, default=0.0)
    direct_latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    byte_latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    byte_planning_ms: Mapped[float] = mapped_column(Float, default=0.0)
    byte_cache_lookup_ms: Mapped[float] = mapped_column(Float, default=0.0)
    byte_persistence_ms: Mapped[float] = mapped_column(Float, default=0.0)
    direct_retries: Mapped[int] = mapped_column(Integer, default=0)
    byte_retries: Mapped[int] = mapped_column(Integer, default=0)
    quality_validator: Mapped[str] = mapped_column(String(80), default="")
    direct_quality_passed: Mapped[bool] = mapped_column(Boolean, default=False)
    byte_quality_passed: Mapped[bool] = mapped_column(Boolean, default=False)
    quality_result_json: Mapped[str] = mapped_column(Text, default="{}")
    method_ids_json: Mapped[str] = mapped_column(Text, default="[]")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), index=True)

class ByteRequestMethodEffect(Base):
    __tablename__ = "byte_request_method_effects"
    __table_args__ = (
        UniqueConstraint("request_id", "method_id", "method_version", name="uq_byte_request_method_effect"),
        Index("ix_byte_request_method_effects_org_method", "org_id", "method_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    request_id: Mapped[int] = mapped_column(ForeignKey("byte_requests.id"), index=True)
    paired_sample_id: Mapped[int | None] = mapped_column(ForeignKey("byte_optimization_paired_samples.id"), nullable=True, index=True)
    gate_cell_id: Mapped[int | None] = mapped_column(ForeignKey("byte_optimization_gate_cells.id"), nullable=True, index=True)
    certification_id: Mapped[str] = mapped_column(String(36), default="", index=True)
    method_id: Mapped[str] = mapped_column(String(80))
    method_version: Mapped[str] = mapped_column(String(40))
    eligibility_state: Mapped[str] = mapped_column(String(40), default="ineligible")
    activation_state: Mapped[str] = mapped_column(String(24), default="observing")
    applied: Mapped[bool] = mapped_column(Boolean, default=False)
    no_opportunity_reason: Mapped[str] = mapped_column(String(120), default="")
    measurement_basis: Mapped[str] = mapped_column(String(40), default="none")
    usage_state: Mapped[str] = mapped_column(String(24), default="not_measured")
    physical_input_tokens_removed: Mapped[int] = mapped_column(Integer, default=0)
    cache_skipped_input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    provider_cached_input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    provider_cache_write_input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    measured_savings_usd: Mapped[float] = mapped_column(Float, default=0.0)
    overhead_ms: Mapped[float] = mapped_column(Float, default=0.0)
    quality_result: Mapped[str] = mapped_column(String(24), default="not_measured")
    endpoint_identity_match: Mapped[bool] = mapped_column(Boolean, default=True)
    telemetry_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteMethodCertification(Base):
    __tablename__ = "byte_method_certifications"
    __table_args__ = (
        UniqueConstraint(
            "scope_key",
            "provider_family",
            "model_revision",
            "native_surface",
            "capability_signature",
            "modality",
            "context_regime",
            "method_id",
            "method_version",
            name="uq_byte_method_certification_cell",
        ),
        Index(
            "ix_byte_method_certifications_runtime",
            "provider_family",
            "model_revision",
            "native_surface",
            "capability_signature",
            "activation_state",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    org_id: Mapped[int | None] = mapped_column(
        ForeignKey("byte_organizations.id"), nullable=True, index=True
    )
    scope_key: Mapped[str] = mapped_column(String(64), default="global")
    provider_family: Mapped[str] = mapped_column(String(80), index=True)
    model_revision: Mapped[str] = mapped_column(String(240), index=True)
    native_surface: Mapped[str] = mapped_column(String(80), index=True)
    capability_signature: Mapped[str] = mapped_column(String(64), index=True)
    modality: Mapped[str] = mapped_column(String(40), default="text")
    context_regime: Mapped[str] = mapped_column(String(80), default="general")
    method_id: Mapped[str] = mapped_column(String(80), index=True)
    method_version: Mapped[str] = mapped_column(String(40))
    proof_class: Mapped[str] = mapped_column(String(40))
    activation_state: Mapped[str] = mapped_column(String(24), default="observing", index=True)
    consecutive_passing_windows: Mapped[int] = mapped_column(Integer, default=0)
    latest_window_samples: Mapped[int] = mapped_column(Integer, default=0)
    eligible_samples: Mapped[int] = mapped_column(Integer, default=0)
    cost_reduction_pct: Mapped[float] = mapped_column(Float, default=0.0)
    cost_reduction_lcb_pct: Mapped[float] = mapped_column(Float, default=0.0)
    ttft_delta_ucb_ms: Mapped[float] = mapped_column(Float, default=0.0)
    p50_delta_ucb_ms: Mapped[float] = mapped_column(Float, default=0.0)
    p95_delta_ucb_ms: Mapped[float] = mapped_column(Float, default=0.0)
    observed_direct_p50_ms: Mapped[float] = mapped_column(Float, default=0.0)
    predicted_overhead_ms: Mapped[float] = mapped_column(Float, default=0.0)
    direct_pass_byte_fail_count: Mapped[int] = mapped_column(Integer, default=0)
    endpoint_mismatch_count: Mapped[int] = mapped_column(Integer, default=0)
    verbatim_failure_count: Mapped[int] = mapped_column(Integer, default=0)
    last_failure_reason: Mapped[str] = mapped_column(String(240), default="")
    evidence_json: Mapped[str] = mapped_column(Text, default="{}")
    last_evaluated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    activated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    demoted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class ByteEndpointCompatibility(Base):
    __tablename__ = "byte_endpoint_compatibility"
    __table_args__ = (
        UniqueConstraint(
            "scope_key",
            "endpoint_fingerprint",
            "model_revision",
            "native_surface",
            "capability_signature",
            name="uq_byte_endpoint_compatibility_cell",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    org_id: Mapped[int | None] = mapped_column(
        ForeignKey("byte_organizations.id"), nullable=True, index=True
    )
    scope_key: Mapped[str] = mapped_column(String(64), default="global")
    endpoint_fingerprint: Mapped[str] = mapped_column(String(64), index=True)
    provider_family: Mapped[str] = mapped_column(String(80), index=True)
    model_revision: Mapped[str] = mapped_column(String(240), index=True)
    native_surface: Mapped[str] = mapped_column(String(80), index=True)
    capability_signature: Mapped[str] = mapped_column(String(64), index=True)
    status: Mapped[str] = mapped_column(String(24), default="pending", index=True)
    capabilities_json: Mapped[str] = mapped_column(Text, default="{}")
    probe_result_json: Mapped[str] = mapped_column(Text, default="{}")
    last_error: Mapped[str] = mapped_column(String(240), default="")
    probed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class ByteContextSession(Base):
    __tablename__ = "byte_context_sessions"
    __table_args__ = (
        UniqueConstraint("org_id", "session_hash", name="uq_byte_context_session_hash"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    session_hash: Mapped[str] = mapped_column(String(64), index=True)
    lineage_hash: Mapped[str] = mapped_column(String(64), default="", index=True)
    endpoint_fingerprint: Mapped[str] = mapped_column(String(64), default="")
    model_revision: Mapped[str] = mapped_column(String(240), default="")
    native_surface: Mapped[str] = mapped_column(String(80), default="chat")
    last_node_digest: Mapped[str] = mapped_column(String(64), default="")
    checkpoint_count: Mapped[int] = mapped_column(Integer, default=0)
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class BytePrefixSurvivalStat(Base):
    __tablename__ = "byte_prefix_survival_stats"
    __table_args__ = (
        UniqueConstraint(
            "org_id",
            "provider_account_id",
            "model_revision",
            "native_surface",
            "segment",
            "prefix_digest",
            name="uq_byte_prefix_survival_stat",
        ),
        Index(
            "ix_byte_prefix_survival_scope",
            "org_id",
            "provider_account_id",
            "model_revision",
            "native_surface",
            "segment",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    provider_account_id: Mapped[int] = mapped_column(Integer, index=True)
    model_revision: Mapped[str] = mapped_column(String(240), index=True)
    native_surface: Mapped[str] = mapped_column(String(80), index=True)
    segment: Mapped[str] = mapped_column(String(40), index=True)
    prefix_digest: Mapped[str] = mapped_column(String(64), index=True)
    observations: Mapped[int] = mapped_column(Integer, default=0)
    survivals: Mapped[int] = mapped_column(Integer, default=0)
    survival_probability: Mapped[float] = mapped_column(Float, default=0.0)
    last_seen_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class ByteContextNode(Base):
    __tablename__ = "byte_context_nodes"
    __table_args__ = (
        UniqueConstraint("org_id", "node_digest", name="uq_byte_context_node_digest"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    session_id: Mapped[str] = mapped_column(ForeignKey("byte_context_sessions.id"), index=True)
    node_digest: Mapped[str] = mapped_column(String(64), index=True)
    parent_digest: Mapped[str] = mapped_column(String(64), default="", index=True)
    node_type: Mapped[str] = mapped_column(String(40), index=True)
    resource_key_hash: Mapped[str] = mapped_column(String(64), default="")
    source_digest: Mapped[str] = mapped_column(String(64))
    reconstructed_digest: Mapped[str] = mapped_column(String(64))
    payload_cipher: Mapped[str] = mapped_column(EncryptedText, default="")
    metadata_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteAssetReference(Base):
    __tablename__ = "byte_asset_references"
    __table_args__ = (
        UniqueConstraint(
            "org_id",
            "endpoint_fingerprint",
            "model_revision",
            "content_hash",
            name="uq_byte_asset_reference",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    endpoint_fingerprint: Mapped[str] = mapped_column(String(64), index=True)
    model_revision: Mapped[str] = mapped_column(String(240), index=True)
    content_hash: Mapped[str] = mapped_column(String(64), index=True)
    media_type: Mapped[str] = mapped_column(String(80), default="application/octet-stream")
    byte_size: Mapped[int] = mapped_column(BigInteger, default=0)
    provider_handle_cipher: Mapped[str] = mapped_column(EncryptedText, default="")
    reference_count: Mapped[int] = mapped_column(Integer, default=1)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_used_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteCalibrationJob(Base):
    __tablename__ = "byte_calibration_jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    org_id: Mapped[int | None] = mapped_column(ForeignKey("byte_organizations.id"), nullable=True, index=True)
    state: Mapped[str] = mapped_column(String(24), default="queued", index=True)
    method_id: Mapped[str] = mapped_column(String(80), index=True)
    provider_family: Mapped[str] = mapped_column(String(80), index=True)
    model_revision: Mapped[str] = mapped_column(String(240), index=True)
    native_surface: Mapped[str] = mapped_column(String(80), default="chat")
    capability_signature: Mapped[str] = mapped_column(String(64), default="")
    dimensions_json: Mapped[str] = mapped_column(Text, default="{}")
    credential_env_name: Mapped[str] = mapped_column(String(120), default="")
    customer_funded: Mapped[bool] = mapped_column(Boolean, default=False)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    max_attempts: Mapped[int] = mapped_column(Integer, default=3)
    last_error: Mapped[str] = mapped_column(String(240), default="")
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

class ByteRequest(Base):
    __tablename__ = "byte_requests"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    surface: Mapped[str] = mapped_column(String(80), default="byte")
    alias: Mapped[str] = mapped_column(String(120), default="")
    selected_alias: Mapped[str] = mapped_column(String(120), default="")
    status: Mapped[str] = mapped_column(String(40), default="ok")
    error_code: Mapped[str] = mapped_column(String(80), default="")
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    ttft_ms: Mapped[int] = mapped_column(Integer, default=0)
    provider_latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    byte_overhead_ms: Mapped[int] = mapped_column(Integer, default=0)
    tokens_in: Mapped[int] = mapped_column(Integer, default=0)
    tokens_out: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    raw_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    byte_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    savings_usd: Mapped[float] = mapped_column(Float, default=0.0)
    cost_reduction_pct: Mapped[float] = mapped_column(Float, default=0.0)
    measurement_basis: Mapped[str] = mapped_column(String(40), default="none")
    usage_source: Mapped[str] = mapped_column(String(40), default="usage_untrusted")
    quality_gate_state: Mapped[str] = mapped_column(String(40), default="not_measured")
    quality_result: Mapped[str] = mapped_column(String(40), default="not_measured")
    method_family: Mapped[str] = mapped_column(String(80), default="exact_endpoint")
    opportunity_state: Mapped[str] = mapped_column(String(40), default="no_safe_opportunity")
    no_opportunity_reason: Mapped[str] = mapped_column(String(160), default="")
    method_ids_json: Mapped[str] = mapped_column(Text, default="[]")
    attribution_json: Mapped[str] = mapped_column(Text, default="{}")
    baseline_alias: Mapped[str] = mapped_column(String(120), default="")
    byte_alias: Mapped[str] = mapped_column(String(120), default="")
    endpoint_identity: Mapped[str] = mapped_column(String(64), default="")
    endpoint_identity_match: Mapped[bool] = mapped_column(Boolean, default=True)
    harness: Mapped[str] = mapped_column(String(80), default="")
    client_key_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    principal_id: Mapped[str] = mapped_column(String(36), default="", index=True)
    team_id: Mapped[str] = mapped_column(String(36), default="", index=True)
    cost_center_id: Mapped[str] = mapped_column(String(36), default="", index=True)
    session_id: Mapped[str] = mapped_column(String(128), default="", index=True)
    tool_id: Mapped[str] = mapped_column(String(80), default="", index=True)
    attribution_confidence: Mapped[str] = mapped_column(String(24), default="exact")
    direct_input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    actual_input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    theoretical_saving_ceiling_pct: Mapped[float] = mapped_column(Float, default=0.0)
    certification_ids_json: Mapped[str] = mapped_column(Text, default="[]")
    transform_regions_json: Mapped[str] = mapped_column(Text, default="[]")
    provider_call_skipped: Mapped[bool] = mapped_column(Boolean, default=False)
    physical_input_tokens_removed: Mapped[int] = mapped_column(Integer, default=0)
    cache_skipped_input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cache_skipped_output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    provider_cached_input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    provider_cache_write_input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    provider_cached_discount_usd: Mapped[float] = mapped_column(Float, default=0.0)
    cache_layer: Mapped[str] = mapped_column(String(40), default="miss")
    coalesced_requests: Mapped[int] = mapped_column(Integer, default=0)
    price_snapshot_id: Mapped[str] = mapped_column(String(36), default="")
    pricing_status: Mapped[str] = mapped_column(String(40), default="pending")
    input_price_per_million: Mapped[float] = mapped_column(Float, default=0.0)
    output_price_per_million: Mapped[float] = mapped_column(Float, default=0.0)
    billing_currency: Mapped[str] = mapped_column(String(8), default="USD")
    is_comparison: Mapped[bool] = mapped_column(Boolean, default=False)
    compare_pair_id: Mapped[str] = mapped_column(String(36), default="", index=True)
    compare_side: Mapped[str] = mapped_column(String(20), default="")
    batch_job_id: Mapped[str] = mapped_column(String(36), default="", index=True)
    stage_timings_json: Mapped[str] = mapped_column(Text, default="{}")
    optimization_layers_json: Mapped[str] = mapped_column(Text, default="[]")
    forensics_json: Mapped[str] = mapped_column(Text, default="{}")
    bcu_total_micro: Mapped[int] = mapped_column(BigInteger, default=0)
    bcu_breakdown_json: Mapped[str] = mapped_column(Text, default="{}")
    bcu_fee_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    customer_bill_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    byte_supplier_cost_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    pass_through_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    premium_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    value_share_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    bcu_rate_snapshot_id: Mapped[str] = mapped_column(String(36), default="")
    invoice_currency: Mapped[str] = mapped_column(String(8), default="INR")
    billable: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

class ByteBatchJob(Base):
    __tablename__ = "byte_batch_jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    created_by: Mapped[str] = mapped_column(String(36), default="")
    status: Mapped[str] = mapped_column(String(40), default="queued", index=True)
    model: Mapped[str] = mapped_column(String(120), default="")
    surface: Mapped[str] = mapped_column(String(80), default="byte_batch")
    messages_json: Mapped[str] = mapped_column(Text, default="[]")
    metadata_json: Mapped[str] = mapped_column(Text, default="{}")
    result_content: Mapped[str] = mapped_column(Text, default="")
    metrics_json: Mapped[str] = mapped_column(Text, default="{}")
    error_code: Mapped[str] = mapped_column(String(80), default="")
    request_id: Mapped[int] = mapped_column(Integer, default=0, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

class ByteChatSession(Base):
    __tablename__ = "byte_chat_sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("byte_users.id"), index=True)
    title: Mapped[str] = mapped_column(String(240), default="> new session_")
    mode: Mapped[str] = mapped_column(String(20), default="chat")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

class ByteChatMessage(Base):
    __tablename__ = "byte_chat_messages"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    session_id: Mapped[str] = mapped_column(ForeignKey("byte_chat_sessions.id"), index=True)
    role: Mapped[str] = mapped_column(String(20))
    content: Mapped[str] = mapped_column(EncryptedText)
    panel: Mapped[str] = mapped_column(String(20), default="byte")
    model_used: Mapped[str] = mapped_column(String(120), default="")
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    tokens_in: Mapped[int] = mapped_column(Integer, default=0)
    tokens_out: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    cache_hit: Mapped[bool] = mapped_column(Boolean, default=False)
    request_id: Mapped[int] = mapped_column(Integer, default=0, index=True)
    byte_metrics_json: Mapped[str] = mapped_column(Text, default="{}")
    # A4: the attachment set this (user) turn was asked over, so a session's later
    # turns can carry the documents forward instead of silently dropping them.
    attachment_ids_json: Mapped[str] = mapped_column(Text, default="[]")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

class ByteCodeProject(Base):
    __tablename__ = "byte_code_projects"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("byte_users.id"), index=True)
    name: Mapped[str] = mapped_column(String(160))
    language: Mapped[str] = mapped_column(String(80), default="typescript")
    active_path: Mapped[str] = mapped_column(String(240), default="")
    files_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

class ByteAuditEvent(Base):
    __tablename__ = "byte_audit_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    action: Mapped[str] = mapped_column(String(120))
    target: Mapped[str] = mapped_column(String(160), default="")
    # Actor + request context for an immutable, auditor-grade trail (SOC 2 CC7, HIPAA §164.312(b)).
    user_id: Mapped[str] = mapped_column(String(36), default="", index=True)
    actor_email: Mapped[str] = mapped_column(String(320), default="")
    ip_address: Mapped[str] = mapped_column(String(64), default="")
    user_agent: Mapped[str] = mapped_column(String(320), default="")
    method: Mapped[str] = mapped_column(String(10), default="")
    path: Mapped[str] = mapped_column(String(240), default="")
    status: Mapped[str] = mapped_column(String(20), default="ok")
    error_code: Mapped[str] = mapped_column(String(80), default="")
    detail_json: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

class ByteCacheEntry(Base):
    __tablename__ = "byte_cache_entries"
    __table_args__ = (UniqueConstraint("org_id", "alias", "cache_key", name="uq_byte_cache_entry_key"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    cache_key: Mapped[str] = mapped_column(String(128), index=True)
    alias: Mapped[str] = mapped_column(String(120))
    answer_cipher: Mapped[str] = mapped_column(Text)
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0)
    usage_state: Mapped[str] = mapped_column(String(24), default="trusted")
    reuse_count: Mapped[int] = mapped_column(Integer, default=0)
    last_hit_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteEmbeddingVector(Base):
    """Content-addressed persistent L2 for the embedding cache.

    Embeddings are a deterministic function of (provider, model, text), so a row is keyed on the
    sha256 of the text plus the provider/model and carries NO org_id: the same text embeds to the same
    vector for every org, so dedup is cross-org by construction. ``byte_embedding_cache`` reads/writes
    this through its injectable store and warm-starts the in-process L1 from the hottest rows on boot.
    Best-effort: a store error never breaks the L1 fast path, so persist=0 is byte-identical to today's
    pure-LRU behavior."""

    __tablename__ = "byte_embedding_vectors"
    __table_args__ = (
        UniqueConstraint("provider", "model", "text_hash", name="uq_byte_embedding_vector_key"),
        Index("ix_byte_embedding_vectors_provider_model", "provider", "model"),
        Index("ix_byte_embedding_vectors_hit", "hit_count", "last_hit_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    provider: Mapped[str] = mapped_column(String(40), default="")
    model: Mapped[str] = mapped_column(String(120), default="")
    text_hash: Mapped[str] = mapped_column(String(64), index=True)
    dim: Mapped[int] = mapped_column(Integer, default=0)
    vector_json: Mapped[str] = mapped_column(Text, default="[]")
    hit_count: Mapped[int] = mapped_column(Integer, default=0)
    last_hit_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

class ByteModelCapabilityObservation(Base):
    __tablename__ = "byte_model_capability_observations"
    __table_args__ = (UniqueConstraint("org_id", "alias", name="uq_byte_model_capability_observations_alias"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    alias: Mapped[str] = mapped_column(String(120), index=True)
    model_id: Mapped[str] = mapped_column(String(240), default="")
    adapter_profile: Mapped[str] = mapped_column(String(80), default="")
    capability_json: Mapped[str] = mapped_column(Text, default="{}")
    request_count: Mapped[int] = mapped_column(Integer, default=0)
    avg_latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    avg_ttft_ms: Mapped[float] = mapped_column(Float, default=0.0)
    verifier_pass_rate: Mapped[float] = mapped_column(Float, default=0.0)
    avg_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    error_rate: Mapped[float] = mapped_column(Float, default=0.0)
    last_reason: Mapped[str] = mapped_column(String(160), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

class ByteWorkflowRun(Base):
    __tablename__ = "byte_workflow_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    workflow_key: Mapped[str] = mapped_column(String(80), index=True)
    status: Mapped[str] = mapped_column(String(40), default="complete")
    summary_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

class ByteVerificationReceipt(Base):
    __tablename__ = "byte_verification_receipts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    request_id: Mapped[int] = mapped_column(Integer, default=0, index=True)
    alias: Mapped[str] = mapped_column(String(120))
    work_fingerprint: Mapped[str] = mapped_column(String(64), default="", index=True)
    claim_id: Mapped[str] = mapped_column(String(128))
    verifier_type: Mapped[str] = mapped_column(String(40))
    passed: Mapped[bool] = mapped_column(Boolean)
    score: Mapped[float] = mapped_column(Float, default=0.0)
    details_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

class ByteWorkloadPlan(Base):
    __tablename__ = "byte_workload_plans"
    __table_args__ = (UniqueConstraint("org_id", "plan_hash", name="uq_byte_workload_plans_org_hash"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    plan_hash: Mapped[str] = mapped_column(String(64), default="", index=True)
    task_text_cipher: Mapped[str] = mapped_column(EncryptedText, default="")
    plan_ir_json: Mapped[str] = mapped_column(Text, default="{}")
    plan_signature: Mapped[str] = mapped_column(Text, default="{}")
    status: Mapped[str] = mapped_column(String(40), default="planned")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class BytePlanNode(Base):
    __tablename__ = "byte_plan_nodes"
    __table_args__ = (UniqueConstraint("plan_id", "node_id", name="uq_byte_plan_nodes_plan_node"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    plan_id: Mapped[int] = mapped_column(ForeignKey("byte_workload_plans.id"), index=True)
    node_id: Mapped[str] = mapped_column(String(64), default="")
    work_class_hash: Mapped[str] = mapped_column(String(64), default="", index=True)
    selected_alias: Mapped[str] = mapped_column(String(120), default="")
    actual_request_id: Mapped[int] = mapped_column(Integer, default=0)
    actual_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    actual_latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(40), default="planned")


class ByteRunBundle(Base):
    """A turn-level RECORDING of an agent<->LLM session (F-proof recorder). One row per recorded
    agentic session: the gateway already records the economic/decision ledger, but not the prompt /
    response / streaming-delta / tool I/O - this bundle is that missing primitive. The recorder tees
    the LLM I/O into the bundle NON-BLOCKINGLY (deltas are buffered after they are yielded to the
    client and flushed after the turn closes), so it never perturbs TTFT or inter-token timing. It is
    the substrate ``run-diff`` replays counterfactually with the recorded tool results PINNED.

    ``bundle_id`` is an opaque per-bundle id (indexed) surfaced in the admin portal; the raw I/O lives
    encrypted in the child ``ByteRunTurn`` rows. Rows require organization retention opt-in and the
    ``BYTE_RUN_RECORDER`` deployment ceiling."""

    __tablename__ = "byte_run_bundles"
    __table_args__ = (UniqueConstraint("org_id", "bundle_id", name="uq_byte_run_bundles_org_bundle"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    bundle_id: Mapped[str] = mapped_column(String(36), index=True)
    session_id: Mapped[str] = mapped_column(String(64), default="")
    label: Mapped[str] = mapped_column(String(160), default="")
    turn_count: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(40), default="recording")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

class ByteRunTurn(Base):
    """One recorded LLM turn of a ``ByteRunBundle``. Each agentic model turn (one ``execute_chat``
    call in the loop) is recorded ONCE here, correlated by ``request_id`` so the ``execute_chat``
    recursion never double-records a nested call. The request, response, and ORDERED streaming deltas
    (each carrying its wall-clock arrival offset in ms so replay reconstructs the timing from data) are
    encrypted at rest with the Byte data key, exactly like ``ByteChatMessage.content``. ``tool_calls``
    and ``tool_results`` capture the agent's observed environment for the pinned-tool replay and are
    encrypted too — the pinned tool output is often the most sensitive payload in the bundle."""

    __tablename__ = "byte_run_turns"
    __table_args__ = (UniqueConstraint("bundle_id", "turn_index", name="uq_byte_run_turns_bundle_turn"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    bundle_id: Mapped[int] = mapped_column(ForeignKey("byte_run_bundles.id"), index=True)
    turn_index: Mapped[int] = mapped_column(Integer, default=0)
    depends_on_json: Mapped[str] = mapped_column(Text, default="[]")
    request_json_cipher: Mapped[str] = mapped_column(EncryptedText, default="")
    response_json_cipher: Mapped[str] = mapped_column(EncryptedText, default="")
    deltas_json_cipher: Mapped[str] = mapped_column(EncryptedText, default="")
    # Tool I/O is the most sensitive part of an agentic bundle (retrieved docs, DB rows,
    # file content), so encrypt at rest like the request/response/delta ciphers above.
    # EncryptedText keeps impl=Text and tolerates legacy plaintext rows, so no migration.
    tool_calls_json: Mapped[str] = mapped_column(EncryptedText, default="[]")
    tool_results_json: Mapped[str] = mapped_column(EncryptedText, default="[]")
    request_id: Mapped[int] = mapped_column(Integer, default=0, index=True)
    finish_reason: Mapped[str] = mapped_column(String(40), default="")
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

class ByteAttachment(Base):
    __tablename__ = "byte_attachments"
    __table_args__ = (UniqueConstraint("org_id", "content_sha256", name="uq_byte_attachment_content"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    user_id: Mapped[str] = mapped_column(String(36), default="", index=True)
    filename: Mapped[str] = mapped_column(String(260), default="")
    mime_type: Mapped[str] = mapped_column(String(160), default="")
    file_kind: Mapped[str] = mapped_column(String(40), default="binary")
    size_bytes: Mapped[int] = mapped_column(Integer, default=0)
    content_sha256: Mapped[str] = mapped_column(String(64), index=True)
    status: Mapped[str] = mapped_column(String(40), default="ready")
    error_code: Mapped[str] = mapped_column(String(80), default="")
    canonical_cipher: Mapped[str] = mapped_column(Text, default="")
    token_estimate: Mapped[int] = mapped_column(Integer, default=0)
    section_count: Mapped[int] = mapped_column(Integer, default=0)
    extractor_version: Mapped[str] = mapped_column(String(20), default="1")
    reuse_count: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    image_phash: Mapped[str] = mapped_column(String(32), default="")
    image_classification: Mapped[str] = mapped_column(String(40), default="")
    image_artifact_id: Mapped[int] = mapped_column(Integer, default=0)

class ByteVoiceTranscript(Base):
    __tablename__ = "byte_voice_transcripts"
    __table_args__ = (UniqueConstraint("attachment_id", "transcript_version", name="uq_byte_voice_transcripts_attachment_version"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    attachment_id: Mapped[str] = mapped_column(ForeignKey("byte_attachments.id"), index=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    transcript_version: Mapped[int] = mapped_column(Integer, default=1)
    language: Mapped[str] = mapped_column(String(20), default="")
    duration_ms: Mapped[int] = mapped_column(Integer, default=0)
    spoken_ms: Mapped[int] = mapped_column(Integer, default=0)
    model_tier: Mapped[str] = mapped_column(String(40), default="fingerprint")
    model_ref: Mapped[str] = mapped_column(String(160), default="")
    wer_estimate: Mapped[float] = mapped_column(Float, default=0.0)
    confidence_mean: Mapped[float] = mapped_column(Float, default=0.0)
    confidence_min: Mapped[float] = mapped_column(Float, default=0.0)
    hallucination_score: Mapped[float] = mapped_column(Float, default=0.0)
    segment_count: Mapped[int] = mapped_column(Integer, default=0)
    transcript_text_cipher: Mapped[str] = mapped_column(Text, default="")
    token_estimate: Mapped[int] = mapped_column(Integer, default=0)
    superseded_by: Mapped[str] = mapped_column(String(36), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

class ByteVoiceSegment(Base):
    __tablename__ = "byte_voice_segments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    transcript_id: Mapped[str] = mapped_column(ForeignKey("byte_voice_transcripts.id", ondelete="CASCADE"), index=True)
    seq: Mapped[int] = mapped_column(Integer, default=0)
    start_ms: Mapped[int] = mapped_column(Integer, default=0)
    end_ms: Mapped[int] = mapped_column(Integer, default=0)
    speaker_label: Mapped[str] = mapped_column(String(40), default="")
    text_cipher: Mapped[str] = mapped_column(Text, default="")
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    word_timings_json: Mapped[str] = mapped_column(Text, default="[]")

class ByteVideoScene(Base):
    __tablename__ = "byte_video_scenes"
    __table_args__ = (UniqueConstraint("attachment_id", "ordinal", name="uq_byte_video_scenes_attachment_ordinal"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    attachment_id: Mapped[str] = mapped_column(ForeignKey("byte_attachments.id"), index=True)
    ordinal: Mapped[int] = mapped_column(Integer, default=0)
    start_ms: Mapped[int] = mapped_column(Integer, default=0)
    end_ms: Mapped[int] = mapped_column(Integer, default=0)
    mean_motion: Mapped[float] = mapped_column(Float, default=0.0)
    peak_motion: Mapped[float] = mapped_column(Float, default=0.0)
    keyframe_count: Mapped[int] = mapped_column(Integer, default=0)
    summary_cipher: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

class ByteVideoKeyframe(Base):
    __tablename__ = "byte_video_keyframes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    attachment_id: Mapped[str] = mapped_column(ForeignKey("byte_attachments.id"), index=True)
    scene_id: Mapped[int] = mapped_column(ForeignKey("byte_video_scenes.id", ondelete="CASCADE"), index=True)
    frame_index: Mapped[int] = mapped_column(Integer, default=0)
    timestamp_ms: Mapped[int] = mapped_column(Integer, default=0)
    bytes_uri: Mapped[str] = mapped_column(String(512), default="")
    phash_8x8: Mapped[str] = mapped_column(String(32), default="", index=True)
    dhash_8x8: Mapped[str] = mapped_column(String(32), default="")
    ocr_text_cipher: Mapped[str] = mapped_column(Text, default="")
    caption_cipher: Mapped[str] = mapped_column(Text, default="")
    width: Mapped[int] = mapped_column(Integer, default=0)
    height: Mapped[int] = mapped_column(Integer, default=0)
    blur_score: Mapped[float] = mapped_column(Float, default=0.0)

class ByteVideoChapter(Base):
    __tablename__ = "byte_video_chapters"
    __table_args__ = (UniqueConstraint("attachment_id", "ordinal", name="uq_byte_video_chapters_attachment_ordinal"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    attachment_id: Mapped[str] = mapped_column(ForeignKey("byte_attachments.id"), index=True)
    ordinal: Mapped[int] = mapped_column(Integer, default=0)
    start_ms: Mapped[int] = mapped_column(Integer, default=0)
    end_ms: Mapped[int] = mapped_column(Integer, default=0)
    title: Mapped[str] = mapped_column(String(240), default="")
    summary_cipher: Mapped[str] = mapped_column(Text, default="")
    prefix_hash: Mapped[str] = mapped_column(String(64), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

class ByteVideoSegmentEmbedding(Base):
    __tablename__ = "byte_video_segment_embeddings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    attachment_id: Mapped[str] = mapped_column(ForeignKey("byte_attachments.id"), index=True)
    scene_id: Mapped[int] = mapped_column(ForeignKey("byte_video_scenes.id", ondelete="CASCADE"), index=True)
    model_tag: Mapped[str] = mapped_column(String(160), default="")
    dim: Mapped[int] = mapped_column(Integer, default=0)
    vector: Mapped[bytes] = mapped_column(LargeBinary)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

class ByteFrameFingerprint(Base):
    __tablename__ = "byte_frame_fingerprints"
    __table_args__ = (UniqueConstraint("org_id", "phash_8x8", name="uq_byte_frame_fingerprints_org_phash"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    phash_8x8: Mapped[str] = mapped_column(String(32), default="")
    dhash_8x8: Mapped[str] = mapped_column(String(32), default="")
    attachment_id: Mapped[str] = mapped_column(String(36), default="")
    timestamp_ms: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

class ByteImageArtifact(Base):
    __tablename__ = "byte_image_artifacts"
    __table_args__ = (UniqueConstraint("attachment_id", name="uq_byte_image_artifacts_attachment"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    attachment_id: Mapped[str] = mapped_column(ForeignKey("byte_attachments.id"), index=True)
    width: Mapped[int] = mapped_column(Integer, default=0)
    height: Mapped[int] = mapped_column(Integer, default=0)
    format: Mapped[str] = mapped_column(String(20), default="")
    size_bytes_original: Mapped[int] = mapped_column(Integer, default=0)
    size_bytes_normalized: Mapped[int] = mapped_column(Integer, default=0)
    phash_8x8: Mapped[str] = mapped_column(String(32), default="", index=True)
    dhash_8x8: Mapped[str] = mapped_column(String(32), default="")
    ocr_text_cipher: Mapped[str] = mapped_column(Text, default="")
    ocr_text_length: Mapped[int] = mapped_column(Integer, default=0)
    ocr_density: Mapped[float] = mapped_column(Float, default=0.0)
    ocr_lines: Mapped[int] = mapped_column(Integer, default=0)
    classification: Mapped[str] = mapped_column(String(40), default="")
    classification_confidence: Mapped[float] = mapped_column(Float, default=0.0)
    edge_density: Mapped[float] = mapped_column(Float, default=0.0)
    color_entropy: Mapped[float] = mapped_column(Float, default=0.0)
    aspect_ratio: Mapped[float] = mapped_column(Float, default=0.0)
    dominant_color_hex: Mapped[str] = mapped_column(String(16), default="")
    preview_uri: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

class ByteImageFingerprint(Base):
    __tablename__ = "byte_image_fingerprints"
    __table_args__ = (UniqueConstraint("org_id", "attachment_id", name="uq_byte_image_fingerprints_org_attachment"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    phash_8x8: Mapped[str] = mapped_column(String(32), default="", index=True)
    dhash_8x8: Mapped[str] = mapped_column(String(32), default="")
    attachment_id: Mapped[str] = mapped_column(String(36), default="")
    content_sha256: Mapped[str] = mapped_column(String(64), default="")
    classification: Mapped[str] = mapped_column(String(40), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

class ByteReceiptEntry(Base):
    """One immutable exact-endpoint measurement in an org's receipt chain."""

    __tablename__ = "byte_receipt_entries"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    seq: Mapped[int] = mapped_column(Integer, default=0)
    request_id: Mapped[int] = mapped_column(Integer, default=0, index=True)
    prev_hash: Mapped[str] = mapped_column(String(64), default="")
    entry_hash: Mapped[str] = mapped_column(String(64), default="", index=True)
    schema_version: Mapped[str] = mapped_column(String(40), server_default="byte.exact.receipt.v1", default="byte.exact.receipt.v1")
    raw_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    byte_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    savings_usd: Mapped[float] = mapped_column(Float, default=0.0)
    measurement_basis: Mapped[str] = mapped_column(String(40), default="none")
    usage_state: Mapped[str] = mapped_column(String(24), default="not_measured")
    opportunity_state: Mapped[str] = mapped_column(String(40), default="no_safe_opportunity")
    no_opportunity_reason: Mapped[str] = mapped_column(String(160), default="")
    endpoint_identity: Mapped[str] = mapped_column(String(64), default="")
    endpoint_identity_match: Mapped[bool] = mapped_column(Boolean, default=True)
    quality_result: Mapped[str] = mapped_column(String(40), default="not_measured")
    method_ids_json: Mapped[str] = mapped_column(Text, default="[]")
    physical_input_tokens_removed: Mapped[int] = mapped_column(Integer, default=0)
    cache_skipped_input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    provider_cached_input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    provider_cache_write_input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    price_snapshot_id: Mapped[str] = mapped_column(String(36), default="")
    bcu_fee_micro_usd: Mapped[int] = mapped_column(BigInteger, server_default="0", default=0)
    customer_bill_micro_usd: Mapped[int] = mapped_column(BigInteger, server_default="0", default=0)
    byte_supplier_cost_micro_usd: Mapped[int] = mapped_column(BigInteger, server_default="0", default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (
        UniqueConstraint("org_id", "seq", name="uq_byte_receipt_entry_org_seq"),
        Index("ix_byte_receipt_entries_org_seq", "org_id", "seq"),
    )

class ByteReceiptCheckpoint(Base):
    """A signed aggregate over the current exact-endpoint receipt-chain head."""

    __tablename__ = "byte_receipt_checkpoints"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    head_hash: Mapped[str] = mapped_column(String(64), default="")
    count: Mapped[int] = mapped_column(Integer, default=0)
    window_start: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    window_end: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    total_raw_usd: Mapped[float] = mapped_column(Float, default=0.0)
    total_byte_usd: Mapped[float] = mapped_column(Float, default=0.0)
    total_savings_usd: Mapped[float] = mapped_column(Float, default=0.0)
    eligible_count: Mapped[int] = mapped_column(Integer, default=0)
    no_opportunity_count: Mapped[int] = mapped_column(Integer, default=0)
    quality_failure_count: Mapped[int] = mapped_column(Integer, default=0)
    endpoint_mismatch_count: Mapped[int] = mapped_column(Integer, default=0)
    total_physical_input_tokens_removed: Mapped[int] = mapped_column(BigInteger, default=0)
    total_cache_skipped_input_tokens: Mapped[int] = mapped_column(BigInteger, default=0)
    total_provider_cached_input_tokens: Mapped[int] = mapped_column(BigInteger, default=0)
    total_provider_cache_write_input_tokens: Mapped[int] = mapped_column(BigInteger, default=0)
    total_bcu_fee_micro_usd: Mapped[int] = mapped_column(BigInteger, server_default="0", default=0)
    total_customer_bill_micro_usd: Mapped[int] = mapped_column(BigInteger, server_default="0", default=0)
    total_supplier_cost_micro_usd: Mapped[int] = mapped_column(BigInteger, server_default="0", default=0)
    schema_version: Mapped[str] = mapped_column(String(40), default="")
    signature: Mapped[str] = mapped_column(String(64), default="")
    signed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class BytePrincipal(Base):
    __tablename__ = "byte_principals"
    __table_args__ = (
        UniqueConstraint("org_id", "principal_key", name="uq_byte_principal_key"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    user_id: Mapped[str | None] = mapped_column(ForeignKey("byte_users.id"), nullable=True, index=True)
    principal_key: Mapped[str] = mapped_column(String(160), index=True)
    principal_type: Mapped[str] = mapped_column(String(24), default="person", index=True)
    display_name: Mapped[str] = mapped_column(String(160), default="")
    email: Mapped[str] = mapped_column(String(320), default="", index=True)
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    metadata_json: Mapped[str] = mapped_column(Text, default="{}")
    scim_deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class ByteTeam(Base):
    __tablename__ = "byte_teams"
    __table_args__ = (UniqueConstraint("org_id", "name", name="uq_byte_team_name"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    name: Mapped[str] = mapped_column(String(160), index=True)
    manager_principal_id: Mapped[str] = mapped_column(String(36), default="", index=True)
    external_id: Mapped[str] = mapped_column(String(160), default="", index=True)
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteCostCenter(Base):
    __tablename__ = "byte_cost_centers"
    __table_args__ = (UniqueConstraint("org_id", "code", name="uq_byte_cost_center_code"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    code: Mapped[str] = mapped_column(String(80), index=True)
    name: Mapped[str] = mapped_column(String(160))
    owner_principal_id: Mapped[str] = mapped_column(String(36), default="", index=True)
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteTeamMembership(Base):
    __tablename__ = "byte_team_memberships"
    __table_args__ = (
        UniqueConstraint("team_id", "principal_id", name="uq_byte_team_membership"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    team_id: Mapped[str] = mapped_column(ForeignKey("byte_teams.id"), index=True)
    principal_id: Mapped[str] = mapped_column(ForeignKey("byte_principals.id"), index=True)
    membership_role: Mapped[str] = mapped_column(String(24), default="member")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteIdentityLink(Base):
    __tablename__ = "byte_identity_links"
    __table_args__ = (
        UniqueConstraint("org_id", "source", "external_subject", name="uq_byte_identity_link"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    principal_id: Mapped[str] = mapped_column(ForeignKey("byte_principals.id"), index=True)
    source: Mapped[str] = mapped_column(String(40), index=True)
    external_subject: Mapped[str] = mapped_column(String(320), index=True)
    confidence: Mapped[float] = mapped_column(Float, default=1.0)
    attributes_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteToolEvent(Base):
    __tablename__ = "byte_tool_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    request_id: Mapped[int | None] = mapped_column(ForeignKey("byte_requests.id"), nullable=True, index=True)
    principal_id: Mapped[str] = mapped_column(String(36), default="", index=True)
    session_id: Mapped[str] = mapped_column(String(128), default="", index=True)
    harness: Mapped[str] = mapped_column(String(80), default="", index=True)
    tool_name: Mapped[str] = mapped_column(String(160), index=True)
    call_id_hash: Mapped[str] = mapped_column(String(64), default="")
    arguments_hash: Mapped[str] = mapped_column(String(64), default="")
    result_hash: Mapped[str] = mapped_column(String(64), default="")
    status: Mapped[str] = mapped_column(String(24), default="unknown", index=True)
    duration_ms: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), index=True)


class ByteExternalAccount(Base):
    __tablename__ = "byte_external_accounts"
    __table_args__ = (
        UniqueConstraint("org_id", "provider", "name", name="uq_byte_external_account"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    provider: Mapped[str] = mapped_column(String(40), index=True)
    name: Mapped[str] = mapped_column(String(160))
    base_url: Mapped[str] = mapped_column(String(500), default="")
    secret_config: Mapped[str] = mapped_column(EncryptedText, default="")
    config_json: Mapped[str] = mapped_column(Text, default="{}")
    scopes_json: Mapped[str] = mapped_column(Text, default="[]")
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    status: Mapped[str] = mapped_column(String(24), default="configured", index=True)
    cursor_cipher: Mapped[str] = mapped_column(EncryptedText, default="")
    last_sync_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_error: Mapped[str] = mapped_column(String(240), default="")
    created_by: Mapped[str] = mapped_column(String(36), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class ByteAiSubscription(Base):
    __tablename__ = "byte_ai_subscriptions"
    __table_args__ = (
        UniqueConstraint("org_id", "source_key", name="uq_byte_ai_subscription_source"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    external_account_id: Mapped[str | None] = mapped_column(ForeignKey("byte_external_accounts.id"), nullable=True, index=True)
    source_key: Mapped[str] = mapped_column(String(240), index=True)
    vendor: Mapped[str] = mapped_column(String(80), index=True)
    product: Mapped[str] = mapped_column(String(160), index=True)
    billing_period: Mapped[str] = mapped_column(String(24), default="monthly")
    unit_price: Mapped[float] = mapped_column(Float, default=0.0)
    currency: Mapped[str] = mapped_column(String(8), default="USD")
    purchased_seats: Mapped[int] = mapped_column(Integer, default=0)
    active_seats: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(24), default="active", index=True)
    renews_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    source_updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteAiSeat(Base):
    __tablename__ = "byte_ai_seats"
    __table_args__ = (
        UniqueConstraint("subscription_id", "seat_key", name="uq_byte_ai_seat"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    subscription_id: Mapped[str] = mapped_column(ForeignKey("byte_ai_subscriptions.id"), index=True)
    seat_key: Mapped[str] = mapped_column(String(240), index=True)
    principal_id: Mapped[str] = mapped_column(String(36), default="", index=True)
    assignee_email: Mapped[str] = mapped_column(String(320), default="", index=True)
    status: Mapped[str] = mapped_column(String(24), default="assigned", index=True)
    last_activity_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteExternalCostEvent(Base):
    __tablename__ = "byte_external_cost_events"
    __table_args__ = (
        UniqueConstraint("external_account_id", "source_event_id", name="uq_byte_external_cost_event"),
        Index("ix_byte_external_cost_events_period", "org_id", "occurred_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    external_account_id: Mapped[str] = mapped_column(ForeignKey("byte_external_accounts.id"), index=True)
    source_event_id: Mapped[str] = mapped_column(String(240))
    source_priority: Mapped[int] = mapped_column(Integer, default=2)
    granularity: Mapped[str] = mapped_column(String(24), default="invoice-only", index=True)
    vendor: Mapped[str] = mapped_column(String(80), index=True)
    service: Mapped[str] = mapped_column(String(120), default="", index=True)
    model: Mapped[str] = mapped_column(String(240), default="", index=True)
    tool: Mapped[str] = mapped_column(String(80), default="", index=True)
    principal_id: Mapped[str] = mapped_column(String(36), default="", index=True)
    team_id: Mapped[str] = mapped_column(String(36), default="", index=True)
    cost_center_id: Mapped[str] = mapped_column(String(36), default="", index=True)
    request_external_id: Mapped[str] = mapped_column(String(240), default="", index=True)
    input_tokens: Mapped[int] = mapped_column(BigInteger, default=0)
    output_tokens: Mapped[int] = mapped_column(BigInteger, default=0)
    usage_quantity: Mapped[float] = mapped_column(Float, default=0.0)
    source_amount: Mapped[float] = mapped_column(Float, default=0.0)
    source_currency: Mapped[str] = mapped_column(String(8), default="USD")
    normalized_amount_usd: Mapped[float] = mapped_column(Float, default=0.0)
    attribution_confidence: Mapped[float] = mapped_column(Float, default=0.0)
    source_payload_hash: Mapped[str] = mapped_column(String(64), default="")
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteExternalInvoice(Base):
    __tablename__ = "byte_external_invoices"
    __table_args__ = (
        UniqueConstraint("external_account_id", "invoice_number", name="uq_byte_external_invoice"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    external_account_id: Mapped[str] = mapped_column(ForeignKey("byte_external_accounts.id"), index=True)
    invoice_number: Mapped[str] = mapped_column(String(160), index=True)
    vendor: Mapped[str] = mapped_column(String(80), index=True)
    period_start: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    period_end: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    source_amount: Mapped[float] = mapped_column(Float, default=0.0)
    source_currency: Mapped[str] = mapped_column(String(8), default="USD")
    normalized_amount_usd: Mapped[float] = mapped_column(Float, default=0.0)
    status: Mapped[str] = mapped_column(String(24), default="open", index=True)
    source_hash: Mapped[str] = mapped_column(String(64), default="")
    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteConnectorSyncRun(Base):
    __tablename__ = "byte_connector_sync_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    external_account_id: Mapped[str] = mapped_column(ForeignKey("byte_external_accounts.id"), index=True)
    status: Mapped[str] = mapped_column(String(24), default="running", index=True)
    cursor_before_hash: Mapped[str] = mapped_column(String(64), default="")
    cursor_after_hash: Mapped[str] = mapped_column(String(64), default="")
    rows_read: Mapped[int] = mapped_column(Integer, default=0)
    rows_written: Mapped[int] = mapped_column(Integer, default=0)
    rows_deduplicated: Mapped[int] = mapped_column(Integer, default=0)
    error_code: Mapped[str] = mapped_column(String(80), default="")
    error_detail: Mapped[str] = mapped_column(String(240), default="")
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class ByteBudget(Base):
    __tablename__ = "byte_budgets"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    name: Mapped[str] = mapped_column(String(160))
    scope_type: Mapped[str] = mapped_column(String(24), default="organization", index=True)
    scope_id: Mapped[str] = mapped_column(String(36), default="", index=True)
    period: Mapped[str] = mapped_column(String(24), default="monthly")
    amount: Mapped[float] = mapped_column(Float, default=0.0)
    currency: Mapped[str] = mapped_column(String(8), default="USD")
    warning_threshold_pct: Mapped[float] = mapped_column(Float, default=80.0)
    critical_threshold_pct: Mapped[float] = mapped_column(Float, default=100.0)
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteAlert(Base):
    __tablename__ = "byte_alerts"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    budget_id: Mapped[str | None] = mapped_column(ForeignKey("byte_budgets.id"), nullable=True, index=True)
    alert_type: Mapped[str] = mapped_column(String(40), index=True)
    severity: Mapped[str] = mapped_column(String(16), default="warning", index=True)
    status: Mapped[str] = mapped_column(String(24), default="open", index=True)
    title: Mapped[str] = mapped_column(String(160))
    detail_json: Mapped[str] = mapped_column(Text, default="{}")
    opened_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class ByteScimToken(Base):
    __tablename__ = "byte_scim_tokens"
    __table_args__ = (UniqueConstraint("token_hash", name="uq_byte_scim_token_hash"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    token_hash: Mapped[str] = mapped_column(String(128), index=True)
    name: Mapped[str] = mapped_column(String(160))
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_by: Mapped[str] = mapped_column(String(36), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
