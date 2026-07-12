from __future__ import annotations

import contextlib
import os
import sqlite3
import subprocess
from pathlib import Path

from migration_check_support import MigrationUpgrade

ROOT = Path(__file__).resolve().parents[1]
API_DIR = ROOT / "apps" / "api"
RUNTIME_DIR = ROOT / ".runtime"
DATABASE_PATH = RUNTIME_DIR / f"migration-0114-{os.getpid()}.db"
_upgrade = MigrationUpgrade(root=ROOT, api_dir=API_DIR, database_path=DATABASE_PATH)

V3_TABLES = {
    "byte_method_certifications",
    "byte_endpoint_compatibility",
    "byte_prefix_survival_stats",
    "byte_context_sessions",
    "byte_context_nodes",
    "byte_asset_references",
    "byte_calibration_jobs",
    "byte_principals",
    "byte_teams",
    "byte_cost_centers",
    "byte_team_memberships",
    "byte_identity_links",
    "byte_external_accounts",
    "byte_ai_subscriptions",
    "byte_ai_seats",
    "byte_external_cost_events",
    "byte_external_invoices",
    "byte_connector_sync_runs",
    "byte_budgets",
    "byte_alerts",
    "byte_tool_events",
    "byte_scim_tokens",
}


def _columns(connection: sqlite3.Connection, table: str) -> dict[str, tuple[object, ...]]:
    return {
        str(row[1]): row
        for row in connection.execute(f'PRAGMA table_info("{table}")').fetchall()
    }


def main() -> int:
    RUNTIME_DIR.mkdir(exist_ok=True)
    with contextlib.suppress(OSError):
        DATABASE_PATH.unlink()
    failures: list[str] = []
    try:
        _upgrade("0112")
        with sqlite3.connect(DATABASE_PATH) as connection:
            connection.execute(
                "INSERT INTO byte_organizations (name) VALUES (?)",
                ("Migration 0114",),
            )
            org_id = int(connection.execute("SELECT last_insert_rowid()").fetchone()[0])
            user_id = "00000000-0000-0000-0000-000000000114"
            connection.execute(
                "INSERT INTO byte_users (id, org_id, email, password_hash, role) VALUES (?, ?, ?, ?, ?)",
                (user_id, org_id, "migration-0114@byte.local", "hash", "owner"),
            )
            connection.execute(
                """
                INSERT INTO byte_client_keys
                    (org_id, name, key_hash, key_prefix, active, created_by, harness, model_alias)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    org_id,
                    "historical-key",
                    "migration-0114-key",
                    "byte_migration_0114",
                    1,
                    user_id,
                    "cline",
                    "model-a",
                ),
            )
            key_id = int(connection.execute("SELECT last_insert_rowid()").fetchone()[0])
            connection.execute(
                """
                INSERT INTO byte_requests
                    (org_id, surface, alias, status, latency_ms, tokens_in, tokens_out,
                     cost_usd, cache_layer, error_code, forensics_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    org_id,
                    "byte_compatible",
                    "model-a",
                    "ok",
                    10,
                    20,
                    5,
                    0.01,
                    "miss",
                    "",
                    f'{{"client":{{"key_id":{key_id}}}}}',
                ),
            )
            request_id = int(connection.execute("SELECT last_insert_rowid()").fetchone()[0])
            connection.commit()

        _upgrade("head")
        with sqlite3.connect(DATABASE_PATH) as connection:
            tables = {
                str(row[0])
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                ).fetchall()
            }
            missing = sorted(V3_TABLES - tables)
            if missing:
                failures.append(f"v3 tables missing: {', '.join(missing)}")

            request_columns = _columns(connection, "byte_requests")
            required_request = {
                "client_key_id",
                "principal_id",
                "team_id",
                "cost_center_id",
                "session_id",
                "tool_id",
                "attribution_confidence",
                "direct_input_tokens",
                "actual_input_tokens",
                "theoretical_saving_ceiling_pct",
                "certification_ids_json",
                "transform_regions_json",
            }
            if not required_request.issubset(request_columns):
                failures.append("v3 request attribution columns are missing")

            key_columns = _columns(connection, "byte_client_keys")
            if not {"principal_id", "team_id", "cost_center_id", "key_type"}.issubset(
                key_columns
            ):
                failures.append("enterprise key scope columns are missing")

            org_columns = _columns(connection, "byte_organizations")
            if not {"raw_content_retention", "base_currency"}.issubset(org_columns):
                failures.append("organization privacy or currency columns are missing")
            elif str(org_columns["raw_content_retention"][4]).lower() not in {
                "0",
                "false",
            }:
                failures.append("raw content retention must default off")

            paired = _columns(connection, "byte_optimization_paired_samples")
            if paired.get("org_id", (None, None, None, 1))[3] != 0:
                failures.append("global certification samples require nullable org_id")
            if paired.get("gate_cell_id", (None, None, None, 1))[3] != 0:
                failures.append("historical gate reference must be nullable")
            if "certification_id" not in paired:
                failures.append("paired samples are missing certification_id")

            key_attribution = connection.execute(
                "SELECT principal_id FROM byte_client_keys WHERE id = ?", (key_id,)
            ).fetchone()
            if key_attribution != (user_id,):
                failures.append("existing key principal attribution was not backfilled")
            request_attribution = connection.execute(
                "SELECT client_key_id, principal_id, attribution_confidence "
                "FROM byte_requests WHERE id = ?",
                (request_id,),
            ).fetchone()
            if request_attribution != (key_id, user_id, "derived"):
                failures.append("historical request attribution was not derived")

            revision = connection.execute(
                "SELECT version_num FROM alembic_version"
            ).fetchone()
            if revision != ("0114",):
                failures.append("Alembic did not finish at 0114")
    except (sqlite3.DatabaseError, subprocess.CalledProcessError) as exc:
        failures.append(str(exc))
    finally:
        with contextlib.suppress(OSError):
            DATABASE_PATH.unlink()

    if failures:
        print("BYTE_MIGRATION_0114_FAILED")
        for failure in failures:
            print(failure)
        return 1
    print("BYTE_MIGRATION_0114_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
