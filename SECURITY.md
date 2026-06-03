# Byte security and compliance

Byte is a multi-tenant optimization gateway in front of hosted model providers. This document maps the technical controls implemented in this repository to the frameworks our customers ask about: SOC 2 (Trust Services Criteria), GDPR, and the HIPAA Security Rule technical safeguards.

**Scope, stated plainly.** This repository delivers the technical controls and the readiness evidence an auditor inspects. Certification is a separate exercise. SOC 2 Type II requires an independent CPA audit over an observation window. HIPAA requires signed Business Associate Agreements (BAAs) and administrative and physical safeguards. GDPR requires a lawful-basis register and, where applicable, a DPO and data-processing agreements. Those are organizational and legal steps, not code. Nothing here claims a certification Byte has not completed.

Report a vulnerability privately to **security@bytevion.com**. Please do not open public issues for security reports. We aim to acknowledge within two business days.

---

## 1. Identity and access

| Control | Implementation |
|---|---|
| Password authentication | PBKDF2-HMAC-SHA256, 600k iterations, per-user salt; transparent rehash on login (`crypto.py`). |
| Federated sign-in | Google OAuth 2.0 authorization-code flow, confidential client, signed short-lived state (`auth.py`, `/api/v1/auth/google/*`). |
| Multi-factor (MFA) | TOTP (RFC 6238); enroll, then verify, then enforce. The secret is stored server-side only (`/api/v1/account/mfa/*`). |
| Short-lived sessions | 15-minute access JWTs (HS256) plus rotating refresh tokens. Refresh tokens are hashed at rest, carry IP and user-agent, and are individually revocable (`/api/v1/account/sessions`). |
| Role-based access control | `owner > admin > member > billing > viewer`, enforced by capability-rank dependencies; owner-only owner grants; last-owner protection (`auth.py`, `/api/v1/users/*`). |
| Least privilege | Workspace-scoped queries everywhere; administrative and destructive routes require `admin` or higher. |

## 2. Data protection

| Control | Implementation |
|---|---|
| Encryption in transit | TLS terminated at the edge; HSTS enabled in production (`config.py`). |
| Encryption at rest, secrets | Provider and upstream API keys are stored as Fernet (AES-128-CBC plus HMAC) ciphertext, never plaintext. |
| Encryption at rest, content | Chat message content is encrypted through a column-level `EncryptedText` type. Reads tolerate legacy plaintext, so rollout needs no downtime (`models.py`). |
| Per-tenant key derivation | `HMAC-SHA256(BYTE_SECRET, "byte-org-<id>")` isolates one workspace's derived key from another's (`crypto.py`). |
| Key management | The root key (`BYTE_SECRET`) is injected from the environment or secret store, never committed. Rotation re-wraps derived keys. |

## 3. Audit and accountability

| Control | Implementation |
|---|---|
| Immutable audit trail | `byte_audit_events` is append-only and excluded from workspace reset and account erasure, so the trail survives data deletion. |
| Actor and request context | Every event captures actor id and email, IP, user-agent, method, path, status, and an error code (`services.audit`). |
| Security-event coverage | Sign-up, login success and failure, logout, federated sign-in, token issue, role changes, MFA enable and disable, session revocation, account erasure, and retention changes are all logged. |

## 4. Data governance (GDPR)

| Right or duty | Implementation |
|---|---|
| Portability (Art. 20) | `GET /api/v1/account/export` returns the user's profile, workspace, and chat history as JSON. |
| Erasure (Art. 17) | `DELETE /api/v1/account` removes the user and their data; the audit trail is retained on a legal-obligation basis. |
| Storage limitation (Art. 5) | Per-workspace `retention_days` drives expiry of request and usage data (`/api/v1/org/retention`). |
| Data minimization | Only operational metadata is retained by default; raw content is encrypted and subject to retention. |

## 5. Operational security

- Rate limiting on unauthenticated device-code endpoints, with throttled device polling.
- Brand and secret scanning, dependency audit, schema-drift and migration-graph gates run in CI.
- Tenant isolation enforced at the query layer by `org_id`.

---

## Framework mapping

### SOC 2 (Trust Services Criteria)

- CC6.1 and CC6.6 (logical access): RBAC, MFA, federated SSO, short-lived tokens, encryption at rest and in transit.
- CC6.7 (transmission): TLS plus HSTS.
- CC7.2 and CC7.3 (monitoring): immutable audit trail with actor and request context; auth-failure logging.
- CC8.1 (change management): migration-graph, schema-drift, and quality and coverage gates in CI.
- A1 and C1 (availability, confidentiality): provider fallback, tenant isolation, encryption of confidential data.

### GDPR

- Art. 15 and 20: access and portability via account export.
- Art. 17: erasure via account deletion.
- Art. 32: encryption, access control, auditability, resilience.

### HIPAA Security Rule (technical safeguards, 45 CFR 164.312)

- (a)(1) access control and (a)(2)(i) unique user ID: per-user identities plus RBAC.
- (a)(2)(iv) encryption and decryption: content and secret encryption at rest.
- (b) audit controls: immutable, context-rich audit trail.
- (c)(1) integrity and (d) authentication: signed tokens, MFA, hashed credentials.
- (e)(1) transmission security: TLS plus HSTS.

HIPAA covered-entity or business-associate status additionally requires a signed BAA and the administrative and physical safeguards of 164.308 and 164.310, which are organizational.

_Last reviewed: 2026-06-03._
