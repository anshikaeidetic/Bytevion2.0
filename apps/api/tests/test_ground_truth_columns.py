from __future__ import annotations

import os
import sqlite3

from byte_api.app import create_app
from byte_api.models import ByteRequest
from fastapi.testclient import TestClient

# 0107 ground-truth columns: name -> ORM default. provider_cached_discount_usd is the
# provider's own prompt-cache discount (its own surface, never inside savings_usd);
# context_trimmed_tokens/_source record transcript content Byte deleted (telemetry,
# never savings); the two _json columns persist the typed layer rows + forensics story.
GROUND_TRUTH_COLUMNS = {
    "provider_cached_discount_usd": 0.0,
    "optimization_layers_json": "[]",
    "forensics_json": "{}",
    "context_trimmed_tokens": 0,
    "context_trim_source": "",
}


def test_ground_truth_columns_mapped_with_defaults() -> None:
    for name, default in GROUND_TRUTH_COLUMNS.items():
        column = ByteRequest.__table__.columns[name]
        assert column.default is not None, name
        assert column.default.arg == default, name


def test_ground_truth_columns_created_on_startup() -> None:
    db_file = os.environ["BYTE_DATABASE_URL"].split("///", 1)[1]
    with TestClient(create_app()):
        connection = sqlite3.connect(db_file)
        try:
            rows = connection.execute("PRAGMA table_info(byte_requests)").fetchall()
        finally:
            connection.close()
    names = {row[1] for row in rows}
    missing = set(GROUND_TRUTH_COLUMNS) - names
    assert not missing, f"byte_requests missing ground-truth columns: {sorted(missing)}"
