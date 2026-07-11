from __future__ import annotations

import contextlib
import os
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API_DIR = ROOT / "apps" / "api"
RUNTIME_DIR = ROOT / ".runtime"
DATABASE_PATH = RUNTIME_DIR / f"schema-drift-{os.getpid()}.db"


def _run_migrations() -> None:
    RUNTIME_DIR.mkdir(exist_ok=True)
    if DATABASE_PATH.exists():
        DATABASE_PATH.unlink()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(API_DIR)
    env["BYTE_DATABASE_URL"] = f"sqlite+aiosqlite:///{DATABASE_PATH.as_posix()}"
    subprocess.run(
        [sys.executable, "-B", "-m", "alembic", "-c", str(API_DIR / "alembic.ini"), "upgrade", "head"],
        cwd=ROOT,
        env=env,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


def _actual_columns(conn: sqlite3.Connection, table: str) -> dict[str, str]:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return {str(row[1]): str(row[2]).upper() for row in rows}


def _actual_tables(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    return {str(row[0]) for row in rows}


def _sqlite_length(raw_type: str) -> int | None:
    match = re.search(r"\((\d+)\)", raw_type)
    return int(match.group(1)) if match else None


def main() -> int:
    sys.path.insert(0, str(API_DIR))
    _run_migrations()
    from byte_api.models import Base
    from sqlalchemy import String

    failures: list[str] = []
    try:
        with sqlite3.connect(DATABASE_PATH) as conn:
            expected_tables = set(Base.metadata.tables)
            extra_tables = sorted(
                _actual_tables(conn) - expected_tables - {"alembic_version", "sqlite_sequence"}
            )
            if extra_tables:
                failures.append(f"unexpected tables at Alembic head: {', '.join(extra_tables)}")
            for table_name, table in sorted(Base.metadata.tables.items()):
                actual = _actual_columns(conn, table_name)
                expected = {column.name for column in table.columns}
                if not actual:
                    failures.append(f"{table_name}: table missing from Alembic head")
                    continue
                missing = sorted(expected - set(actual))
                if missing:
                    failures.append(f"{table_name}: missing columns: {', '.join(missing)}")
                extra = sorted(set(actual) - expected)
                if extra:
                    failures.append(f"{table_name}: unexpected columns: {', '.join(extra)}")
                for column in table.columns:
                    if column.name not in actual or not isinstance(column.type, String) or not column.type.length:
                        continue
                    actual_length = _sqlite_length(actual[column.name])
                    if actual_length and actual_length < int(column.type.length):
                        failures.append(f"{table_name}.{column.name}: length {actual_length} < model length {column.type.length}")
    finally:
        with contextlib.suppress(OSError):
            DATABASE_PATH.unlink()

    if failures:
        print("BYTE_SCHEMA_DRIFT_FAILED")
        for failure in failures:
            print(failure)
        return 1
    print("BYTE_SCHEMA_DRIFT_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
