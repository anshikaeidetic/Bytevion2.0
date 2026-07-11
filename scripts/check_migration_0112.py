from __future__ import annotations

import contextlib
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API_DIR = ROOT / "apps" / "api"
RUNTIME_DIR = ROOT / ".runtime"
DATABASE_PATH = RUNTIME_DIR / f"migration-0112-{os.getpid()}.db"

EXACT_TABLES = {
    "byte_optimization_gate_cells",
    "byte_optimization_paired_samples",
    "byte_request_method_effects",
}
RETIRED_TABLES = {
    "byte_cli_tokens",
    "byte_device_authorizations",
    "byte_optimization_settings",
    "byte_router_decisions",
    "byte_router_models",
    "byte_tool_result_cache",
    "byte_voice_fingerprints",
}


def _upgrade(revision: str) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(API_DIR)
    env["BYTE_DATABASE_URL"] = f"sqlite+aiosqlite:///{DATABASE_PATH.as_posix()}"
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "alembic",
            "-c",
            str(API_DIR / "alembic.ini"),
            "upgrade",
            revision,
        ],
        cwd=ROOT,
        env=env,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


def _tables(connection: sqlite3.Connection) -> set[str]:
    rows = connection.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table'"
    ).fetchall()
    return {str(row[0]) for row in rows}


def _columns(connection: sqlite3.Connection, table: str) -> set[str]:
    return {
        str(row[1])
        for row in connection.execute(f'PRAGMA table_info("{table}")').fetchall()
    }


def main() -> int:
    RUNTIME_DIR.mkdir(exist_ok=True)
    with contextlib.suppress(OSError):
        DATABASE_PATH.unlink()
    failures: list[str] = []
    try:
        _upgrade("0111")
        with sqlite3.connect(DATABASE_PATH) as connection:
            legacy_tables = _tables(connection)
            missing_legacy = sorted(RETIRED_TABLES - legacy_tables)
            if missing_legacy:
                failures.append(
                    f"0111 fixture missing retired tables: {', '.join(missing_legacy)}"
                )
            key_columns = _columns(connection, "byte_client_keys")
            if not {"preset", "optimization_overrides_json"}.issubset(key_columns):
                failures.append("0111 client-key controls are unavailable")
            connection.execute(
                "INSERT INTO byte_organizations (name) VALUES (?)",
                ("Migration 0112",),
            )
            org_id = int(connection.execute("SELECT last_insert_rowid()").fetchone()[0])
            connection.execute(
                """
                INSERT INTO byte_client_keys
                    (org_id, name, key_hash, key_prefix, active, preset, optimization_overrides_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (org_id, "preserved", "migration-key-hash", "byte_migration", 1, "balanced", "{}"),
            )
            connection.commit()

        if failures:
            raise RuntimeError("invalid 0111 fixture")
        _upgrade("0112")
        with sqlite3.connect(DATABASE_PATH) as connection:
            tables = _tables(connection)
            missing_exact = sorted(EXACT_TABLES - tables)
            remaining_retired = sorted(RETIRED_TABLES & tables)
            if missing_exact:
                failures.append(
                    f"0112 exact tables missing: {', '.join(missing_exact)}"
                )
            if remaining_retired:
                failures.append(
                    f"0112 retired tables remain: {', '.join(remaining_retired)}"
                )
            key_columns = _columns(connection, "byte_client_keys")
            if not {"harness", "model_alias"}.issubset(key_columns):
                failures.append("0112 key scope columns are missing")
            if {"preset", "optimization_overrides_json"} & key_columns:
                failures.append("0112 retired key controls remain")
            request_columns = _columns(connection, "byte_requests")
            if not {
                "endpoint_identity",
                "measurement_basis",
                "physical_input_tokens_removed",
                "quality_result",
            }.issubset(request_columns):
                failures.append("0112 request proof columns are missing")
            if {"route_layer", "routing_decision_json"} & request_columns:
                failures.append("0112 routing columns remain on requests")
            preserved = connection.execute(
                "SELECT name, harness, model_alias FROM byte_client_keys WHERE key_hash = ?",
                ("migration-key-hash",),
            ).fetchone()
            if preserved != ("preserved", "", ""):
                failures.append("0112 did not preserve the client key row")
            revision = connection.execute(
                "SELECT version_num FROM alembic_version"
            ).fetchone()
            if revision != ("0112",):
                failures.append("Alembic did not finish at 0112")
    except (RuntimeError, sqlite3.DatabaseError, subprocess.CalledProcessError) as exc:
        failures.append(str(exc))
    finally:
        with contextlib.suppress(OSError):
            DATABASE_PATH.unlink()

    if failures:
        print("BYTE_MIGRATION_0112_FAILED")
        for failure in failures:
            print(failure)
        return 1
    print("BYTE_MIGRATION_0112_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
