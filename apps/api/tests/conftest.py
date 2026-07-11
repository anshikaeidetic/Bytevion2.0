from __future__ import annotations

import contextlib
import os
import tempfile
from pathlib import Path
from uuid import uuid4

db_path = Path(tempfile.gettempdir()) / f"byte_exact_tests_{uuid4().hex}.sqlite"
with contextlib.suppress(FileNotFoundError):
    db_path.unlink()

os.environ["BYTE_DATABASE_URL"] = f"sqlite+aiosqlite:///{db_path.as_posix()}"
os.environ["BYTE_SUPERVISE_GATEWAY"] = "0"
