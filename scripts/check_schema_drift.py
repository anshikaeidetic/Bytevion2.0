from __future__ import annotations

import os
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


def _actual_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return {str(row[1]) for row in rows}


def main() -> int:
    sys.path.insert(0, str(API_DIR))
    _run_migrations()
    from byte_api.models import Base

    failures: list[str] = []
    try:
        with sqlite3.connect(DATABASE_PATH) as conn:
            for table_name, table in sorted(Base.metadata.tables.items()):
                actual = _actual_columns(conn, table_name)
                expected = {column.name for column in table.columns}
                if not actual:
                    failures.append(f"{table_name}: table missing from Alembic head")
                    continue
                missing = sorted(expected - actual)
                if missing:
                    failures.append(f"{table_name}: missing columns: {', '.join(missing)}")
    finally:
        try:
            DATABASE_PATH.unlink()
        except OSError:
            pass

    if failures:
        print("BYTE_SCHEMA_DRIFT_FAILED")
        for failure in failures:
            print(failure)
        return 1
    print("BYTE_SCHEMA_DRIFT_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
