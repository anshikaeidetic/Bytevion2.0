"""Byte optimization audit matrix.

Cross-checks EVERY optimization key across all product surfaces and exits nonzero on a gap.
Run from the repo root with the apps/api venv:

    .venv/Scripts/python.exe scripts/opt_audit.py

Checks per key (the matrix columns):
  1. column   - the settings key maps to a real ByteOptimizationSettings column
  2. patch    - PATCH /api/v1/optimizations round-trips the key False -> True (org-level setting works)
  3. read     - the backing field (or proof key) is read on the backend beyond the settings in/out
                functions (a toggle nobody reads is decorative)
  4. cardcols - every proof-card predicate / measured_impact selector column exists on ByteRequest
                (a predicate over a never-written column leaves the card stuck at "measuring")
  5. web      - the admin page can reach the key (generic card toggle, preset payload, or settings list)
  6. cli      - CLI preset payload keys are valid server keys (opt set itself validates dynamically)
  7. env      - the learned-phase gate envs config.py reads exist in the prod task definition

The script is sqlite-only, network-free, and safe to run in CI next to the other gates.
"""

from __future__ import annotations

import contextlib
import inspect
import os
import re
import sys
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "apps" / "api"))

os.environ.setdefault("BYTE_DATABASE_URL", f"sqlite+aiosqlite:///{ROOT / 'opt_audit.sqlite3'}")
os.environ.setdefault("BYTE_SECRET", "opt-audit-secret")

GAPS: list[str] = []
WARNS: list[str] = []
PASSES: list[str] = []


def gap(area: str, message: str) -> None:
    GAPS.append(f"[{area}] {message}")


def warn(area: str, message: str) -> None:
    WARNS.append(f"[{area}] {message}")


def ok(area: str, message: str) -> None:
    PASSES.append(f"[{area}] {message}")


def main() -> int:
    from byte_api import services
    from byte_api.byte_utils import (
        OPTIMIZATION_ALIASES,
        OPTIMIZATION_FIELDS,
        PROOF_LAYER_KEYS,
        PROOF_OPTIMIZATION_FIELDS,
        RETIRED_OPTIMIZATION_KEYS,
    )
    from byte_api.models import ByteOptimizationSettings, ByteRequest

    # ------------------------------------------------------------------ check 1: columns
    all_fields: dict[str, str] = dict(OPTIMIZATION_FIELDS)
    for key, fields in PROOF_OPTIMIZATION_FIELDS.items():
        for field in fields:
            all_fields.setdefault(key, field)
    missing_columns = []
    for key, field in sorted(all_fields.items()):
        if not hasattr(ByteOptimizationSettings, field):
            missing_columns.append(f"{key} -> {field}")
    if missing_columns:
        gap("column", f"settings fields missing on ByteOptimizationSettings: {missing_columns}")
    else:
        ok("column", f"{len(all_fields)} settings keys all map to real columns")

    # ------------------------------------------------------------------ check 3: execute-path reads
    services_src = (ROOT / "apps" / "api" / "byte_api" / "services.py").read_text(encoding="utf-8")
    product_src = (ROOT / "apps" / "api" / "byte_api" / "product.py").read_text(encoding="utf-8")
    other_src = "".join(
        path.read_text(encoding="utf-8")
        for path in (ROOT / "apps" / "api" / "byte_api").glob("byte_*.py")
    )
    other_src += (ROOT / "apps" / "api" / "byte_api" / "media_routes.py").read_text(encoding="utf-8")
    inside = ""
    for func in (
        services.optimization_settings_public,
        services.update_optimization_settings,
        services.ensure_optimization_settings,
    ):
        with contextlib.suppress(OSError):
            inside += inspect.getsource(func)

    unread: list[str] = []
    for key, field in sorted(OPTIMIZATION_FIELDS.items()):
        if key in RETIRED_OPTIMIZATION_KEYS:
            continue
        total = len(re.findall(rf"\b{re.escape(field)}\b", services_src + product_src + other_src))
        managed = len(re.findall(rf"\b{re.escape(field)}\b", inside))
        key_reads = len(re.findall(rf"[\"']{re.escape(key)}[\"']", services_src + product_src + other_src))
        if total <= managed and key_reads <= 1:
            unread.append(key)
    for key in sorted(PROOF_OPTIMIZATION_FIELDS):
        key_reads = len(re.findall(rf"[\"']{re.escape(key)}[\"']", services_src + product_src + other_src))
        if key_reads <= 1:
            unread.append(key)
    if unread:
        gap("read", f"settings keys never read on the execute path: {sorted(set(unread))}")
    else:
        ok("read", "every non-retired settings key has a real backend read")

    # ------------------------------------------------------------------ check 4: predicate/selector columns
    overview_start = product_src.find("async def _optimization_overview")
    overview_end = product_src.find("\nasync def ", overview_start + 10)
    overview_src = product_src[overview_start:overview_end]
    row_attrs = set(re.findall(r"getattr\(row, [\"']([a-z_0-9]+)[\"']", overview_src))
    row_attrs |= set(re.findall(r"\brow\.([a-z_0-9]+)\b", overview_src))
    skip = {"id", "surface", "status", "created_at"}
    computed_ok = set()
    missing_cols = []
    for attr in sorted(row_attrs - skip):
        if hasattr(ByteRequest, attr):
            computed_ok.add(attr)
        else:
            missing_cols.append(attr)
    if missing_cols:
        gap("cardcols", f"proof-card predicates reference columns missing on ByteRequest: {missing_cols}")
    else:
        ok("cardcols", f"{len(computed_ok)} predicate/selector columns all exist on ByteRequest")

    # ------------------------------------------------------------------ checks 2 + 5 + 6: live round-trip
    from byte_api.app import create_app
    from fastapi.testclient import TestClient

    app = create_app()
    with TestClient(app) as client:
        suffix = uuid4().hex[:8]
        signup = client.post(
            "/api/v1/auth/signup",
            json={
                "email": f"opt-audit-{suffix}@byte.local",
                "password": "Byte-password-123",
                "org_name": f"Byte OptAudit {suffix}",
            },
        )
        if signup.status_code != 200:
            gap("patch", f"signup failed in the audit harness: {signup.status_code} {signup.text[:200]}")
            return finish()
        headers = {"Authorization": f"Bearer {signup.json()['access_token']}"}

        overview = client.get("/api/v1/optimizations", headers=headers)
        if overview.status_code != 200:
            gap("patch", f"GET /api/v1/optimizations failed: {overview.status_code}")
            return finish()
        body = overview.json()
        settings_payload = body.get("settings") or {}
        cards = body.get("layers") or []
        card_keys = [str(card.get("key")) for card in cards if isinstance(card, dict)]

        # every non-retired org setting must be VISIBLE in the public payload, or the admin UI
        # and the CLI can never show or toggle it (the gap that hid the learned-phase opt-outs)
        invisible = [
            key
            for key in sorted(OPTIMIZATION_FIELDS)
            if key not in RETIRED_OPTIMIZATION_KEYS and key not in settings_payload
        ]
        if invisible:
            gap("web", f"org settings keys invisible in the public payload: {invisible}")
        else:
            ok("web", "every non-retired org setting is visible in the public payload")

        # 2a. every toggleable settings key round-trips False -> True
        toggleable = [
            key
            for key, value in settings_payload.items()
            if isinstance(value, bool) and key not in RETIRED_OPTIMIZATION_KEYS
            and key not in {"managed_sandbox_configured"}
        ]
        failed_patch: list[str] = []
        for key in sorted(toggleable):
            down = client.patch("/api/v1/optimizations", headers=headers, json={key: False})
            up = client.patch("/api/v1/optimizations", headers=headers, json={key: True})
            if down.status_code != 200 or up.status_code != 200:
                failed_patch.append(f"{key} ({down.status_code}/{up.status_code})")
                continue
            down_settings = down.json().get("settings") or {}
            up_settings = up.json().get("settings") or {}
            if key in OPTIMIZATION_ALIASES:
                continue  # virtual keys echo through their alias members
            if down_settings.get(key) is not False or up_settings.get(key) is not True:
                failed_patch.append(f"{key} (echo {down_settings.get(key)}/{up_settings.get(key)})")
        if failed_patch:
            gap("patch", f"settings keys that do not round-trip via PATCH: {failed_patch}")
        else:
            ok("patch", f"{len(toggleable)} settings keys round-trip False -> True")

        # 2b. unknown keys are rejected
        bogus = client.patch("/api/v1/optimizations", headers=headers, json={"bogus_opt_key_xyz": True})
        if bogus.status_code != 400:
            gap("patch", f"unknown settings key accepted (expected 400, got {bogus.status_code})")
        else:
            ok("patch", "unknown settings key correctly rejected with 400")

        # 5. every card key the web offers as a toggle must be PATCHable; platform-managed cards
        # must say so (managed_by) so the UI renders a badge instead of a dead switch
        platform_cards = {
            str(card.get("key"))
            for card in cards
            if isinstance(card, dict) and card.get("managed_by") == "platform"
        }
        broken_cards: list[str] = []
        for key in card_keys:
            if key in platform_cards:
                continue
            probe = client.patch("/api/v1/optimizations", headers=headers, json={key: True})
            if probe.status_code != 200:
                broken_cards.append(f"{key} ({probe.status_code})")
        if broken_cards:
            gap("web", f"card keys the admin UI offers as toggles but PATCH rejects: {broken_cards}")
        else:
            ok("web", f"{len(card_keys) - len(platform_cards)} org card keys PATCHable; {len(platform_cards)} platform-managed badged")
        expected_platform = {"prefix_immutability", "token_economics", "media_cache", "provider_arbitrage"}
        for key in sorted(expected_platform - platform_cards):
            gap("web", f"env-managed card not marked managed_by=platform (UI would render a dead toggle): {key}")
        for key in sorted(expected_platform - set(card_keys)):
            warn("web", f"platform instrument card missing from the overview: {key}")

        # cards must cover the canonical proof layers
        missing_cards = [key for key in PROOF_LAYER_KEYS if key not in card_keys and key != "multi_model_routing" and key != "section_reuse" and key != "rag_reranker"]
        if missing_cards:
            warn("web", f"PROOF_LAYER_KEYS without an overview card: {missing_cards}")

    # ------------------------------------------------------------------ check 6: web + CLI static surfaces
    web_types = (ROOT / "apps" / "web" / "src" / "lib" / "types.ts").read_text(encoding="utf-8")
    # The portal is split across features/ (views/*, shared modules); audit the whole tree.
    portal_src = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted((ROOT / "apps" / "web" / "src" / "features").rglob("*.tsx"))
    )
    if "OptimizationsResponse" not in web_types:
        gap("web", "OptimizationsResponse type missing from apps/web types")
    if "optimizations.update" not in portal_src:
        gap("web", "portal page has no optimizations.update wiring")
    presets_src = (ROOT / "packages" / "cli" / "src" / "lib" / "presets.ts").read_text(encoding="utf-8")
    cli_modes = set(re.findall(r"value: '([a-z_]+)'", presets_src))
    server_modes = {"maximum", "balanced", "max_savings", "lowest_latency", "reliability_first", "manual"}
    stale_modes = sorted(cli_modes - server_modes)
    if stale_modes:
        gap("cli", f"CLI preset modes unknown to the server: {stale_modes}")
    else:
        ok("cli", f"CLI preset modes all valid ({len(cli_modes)})")
    web_presets_src = portal_src[portal_src.find("OPTIMIZATION_PRESETS") : portal_src.find("OPTIMIZATION_PRESETS") + 6000]
    web_preset_keys = set(re.findall(r"^\s{6}([a-z_0-9]+):", web_presets_src, re.MULTILINE))
    known_patch_keys = set(settings_payload.keys()) | {"default_mode", "cache_mode", "verified_reuse", "confidence_cascade"}
    stale_web_keys = sorted(key for key in web_preset_keys if key not in known_patch_keys)
    if stale_web_keys:
        gap("web", f"web preset payload keys PATCH would reject: {stale_web_keys}")
    else:
        ok("web", "web preset payload keys all PATCHable")

    # ------------------------------------------------------------------ check 7: env gate drift
    config_src = (ROOT / "apps" / "api" / "byte_api" / "config.py").read_text(encoding="utf-8")
    cfn_src = (ROOT / "deploy" / "aws" / "cloudformation.yml").read_text(encoding="utf-8")
    required_phase_envs = [
        "BYTE_ROUTER_LEARNED_MODE",
        "BYTE_ANSWER_CHANGE_LEARNED_MODE",
        "BYTE_REASONING_LEARNED_MODE",
        "BYTE_VERIFIER_CONFIDENCE_LEARNED_MODE",
        "BYTE_TRIAD_LEARNED_MODE",
        "BYTE_SELF_CONSISTENCY_LEARNED_MODE",
    ]
    missing_envs = [name for name in required_phase_envs if name not in cfn_src]
    if missing_envs:
        gap("env", f"learned-phase envs missing from the prod task definition: {missing_envs}")
    else:
        ok("env", "all six learned-phase gate envs present in the prod task definition")
    for name in required_phase_envs:
        if name.lower().replace("byte_", "").replace("_mode", "_mode") not in config_src.lower():
            warn("env", f"{name} not obviously read in config.py (manual check)")

    return finish()


def finish() -> int:
    print("")
    print("=" * 72)
    print("OPTIMIZATION AUDIT MATRIX")
    print("=" * 72)
    for line in PASSES:
        print(f"  PASS {line}")
    for line in WARNS:
        print(f"  WARN {line}")
    for line in GAPS:
        print(f"  GAP  {line}")
    print("-" * 72)
    print(f"  {len(PASSES)} pass / {len(WARNS)} warn / {len(GAPS)} gap")
    print("=" * 72)
    return 1 if GAPS else 0


if __name__ == "__main__":
    code = main()
    db_path = ROOT / "opt_audit.sqlite3"
    if db_path.exists():
        with contextlib.suppress(OSError):
            db_path.unlink()
    # aiosqlite connection finalizers need a current event loop at interpreter exit.
    import asyncio

    asyncio.set_event_loop(asyncio.new_event_loop())
    raise SystemExit(code)
