from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


class MigrationUpgrade:
    def __init__(self, *, root: Path, api_dir: Path, database_path: Path) -> None:
        self.root = root
        self.api_dir = api_dir
        self.database_path = database_path

    def __call__(self, revision: str) -> None:
        upgrade(
            root=self.root,
            api_dir=self.api_dir,
            database_path=self.database_path,
            revision=revision,
        )


def upgrade(
    *,
    root: Path,
    api_dir: Path,
    database_path: Path,
    revision: str,
) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(api_dir)
    env["BYTE_DATABASE_URL"] = f"sqlite+aiosqlite:///{database_path.as_posix()}"
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "alembic",
            "-c",
            str(api_dir / "alembic.ini"),
            "upgrade",
            revision,
        ],
        cwd=root,
        env=env,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
