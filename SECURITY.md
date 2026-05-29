# Byte — Security & Compliance

Byte is a multi-tenant LLM-optimization gateway. This document maps the technical controls
implemented in this repository to the frameworks our customers ask about — **SOC 2** (Trust
Services Criteria), **GDPR**, and the **HIPAA Security Rule** technical safeguards.

> **Scope, stated plainly.** This repository delivers the *technical controls* and the
> *readiness evidence* an auditor inspects. Formal **certification is a separate exercise**:
> SOC 2 Type II requires an independent CPA audit over an observation window; HIPAA requires
> signed Business Associate Agreements (BAAs) and administrative/physical safeguards; GDPR
> requires a lawful-basis register and (where applicable) a DPO and DPAs. Those are
> organizational and legal steps, not code. Nothing here claims a certification Byte has not
> completed.

Report a vulnerability privately to **security@bytevion.com**. Please do not open public
issues for security reports. We aim to acknowledge within 2 business days.

---

## 1. Identity & access

| Control | Implementation |
|---|---|
| Password authentication | PBKDF2-HMAC-SHA256, 600k iterations, per-user salt; transparent rehash on login (`crypto.py`). |
| Federated sign-in | Google OAuth 2.0 authorization-code flow, confidential client, signed short-lived state (`auth.py`, `/api/v1/auth/google/*`). |
| Multi-factor (MFA) | TOTP (RFC 6238), enroll → verify → enforce; secret stored server-side only (`/api/v1/account/mfa/*`). |
| Short-lived sessions | 15-minute access JWTs (HS256) + rotating refresh tokens; refresh tokens are hashed at rest, carry IP/user-agent, and are individually revocable (`/api/v1/account/sessions`). |
| Role-based access control | `owner > admin > member > billing > viewer`, enforced by capability-rank dependencies; owner-only owner grants; last-owner protection (`auth.py`, `/api/v1/users/*`). |
| Least privilege | Org-scoped queries everywhere; administrative and destructive routes require `admin`+. |

## 2. Data protection

| Control | Implementation |
|---|---|
| Encryption in transit | TLS terminated at the edge; HSTS enabled in production (`config.py`). |
| Encryption at rest — secrets | Provider/upstream API keys stored as Fernet (AES-128-CBC + HMAC) ciphertext, never plaintext. |
| Encryption at rest — content/PHI | Chat message content is transparently encrypted via a column-level `EncryptedText` type; reads tolerate legacy plaintext so rollout needs no downtime (`models.py`). |
| Per-tenant key derivation | `HMAC-SHA256(BYTE_SECRET, "byte-org-<id>")` isolates one org's derived key from another's (`crypto.py`). |
| Key management | Root key (`BYTE_SECRET`) injected from the environment/secret store, never committed; rotation re-wraps derived keys. |

## 3. Audit & accountability

| Control | Implementation |
|---|---|
| Immutable audit trail | `byte_audit_events` is append-only and **excluded from workspace reset and account erasure**, so the trail survives data deletion. |
| Actor + request context | Every event captures actor id/email, IP, user-agent, method, path, status, and an error code (`services.audit`). |
| Security-event coverage | Sign-up, login success **and failure**, logout, Google sign-in, token issue, role changes, MFA enable/disable, session revocation, account erasure, and retention changes are all logged. |

## 4. Data governance (GDPR)

| Right / duty | Implementation |
|---|---|
| Portability (Art. 20) | `GET /api/v1/account/export` returns the user's profile, org, and chat history as JSON. |
| Erasure (Art. 17) | `DELETE /api/v1/account` removes the user and their data (audit retained for legal-obligation basis). |
| Storage limitation (Art. 5) | Per-org `retention_days` drives expiry of request/usage data (`/api/v1/org/retention`). |
| Data minimization | Only operational metadata is retained by default; raw content is encrypted and subject to retention. |

## 5. Operational security

- **Rate limiting** on unauthenticated device-code endpoints; throttled device polling.
- **Brand/secret scanning**, dependency audit, schema-drift and migration-graph gates run in CI.
- **Tenant isolation** enforced at the query layer by `org_id`.

---

## Framework mapping

### SOC 2 (Trust Services Criteria)
- **CC6.1 / CC6.6 (logical access):** RBAC, MFA, federated SSO, short-lived tokens, encryption at rest/in transit.
- **CC6.7 (transmission):** TLS + HSTS.
- **CC7.2 / CC7.3 (monitoring):** immutable audit trail with actor + request context; auth-failure logging.
- **CC8.1 (change management):** migration-graph + schema-drift + quality/coverage gates in CI.
- **A1 / C1 (availability, confidentiality):** provider fallback, tenant isolation, encryption of confidential data.

### GDPR
- **Art. 15 / 20** — access & portability via account export.
- **Art. 17** — erasure via account deletion.
- **Art. 32** — encryption, access control, auditability, resilience.

### HIPAA Security Rule (technical safeguards, 45 CFR §164.312)
- **(a)(1) Access control / (a)(2)(i) unique user ID:** per-user identities + RBAC.
- **(a)(2)(iv) Encryption/decryption:** content & secret encryption at rest.
- **(b) Audit controls:** immutable, context-rich audit trail.
- **(c)(1) Integrity & (d) authentication:** signed tokens, MFA, hashed credentials.
- **(e)(1) Transmission security:** TLS + HSTS.

> HIPAA covered-entity / business-associate status additionally requires a signed BAA and the
> administrative and physical safeguards of §164.308 / §164.310, which are organizational.

_Last reviewed: 2026-05-30._
