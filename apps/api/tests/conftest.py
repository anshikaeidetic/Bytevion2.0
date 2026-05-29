from __future__ import annotations

import contextlib
import os
import tempfile
from pathlib import Path
from uuid import uuid4

db_path = Path(tempfile.gettempdir()) / f"byte_router_tests_{uuid4().hex}.sqlite"
with contextlib.suppress(FileNotFoundError):
    db_path.unlink()

os.environ["BYTE_DATABASE_URL"] = f"sqlite+aiosqlite:///{db_path.as_posix()}"
os.environ["BYTE_SUPERVISE_GATEWAY"] = "0"
os.environ["BYTE_MODEL_PRICING_PUBLIC_LOOKUP"] = "0"
# Dominance probes issue real provider shadow calls; keep them deterministic in
# tests (off by default) so the 2% sampler never fires mid-test. Tests that
# exercise the probe path set the rate explicitly.
os.environ["BYTE_AV_PROBE_RATE"] = "0"
for key in [
    "BYTE_ENGINE_COMMAND",
    "BYTE_ENGINE_" + "MODEL_PATH",
    "BYTE_ENGINE_MODEL_NAME",
    "BYTE_ENGINE_API_KEY",
    "BYTE_ENGINE_SOURCE_DIR",
    "BYTE_ENGINE_ALLOW_STRUCTURED_LAUNCH",
    "BYTE_ENGINE_BACKEND",
    "BYTE_PROVIDER_FALLBACK_SLUG",
    "BYTE_PROVIDER_FALLBACK_LABEL",
    "BYTE_PROVIDER_FALLBACK_ALIAS",
    "BYTE_PROVIDER_FALLBACK_BASE_URL",
    "BYTE_PROVIDER_FALLBACK_ADAPTER",
    "BYTE_PROVIDER_FALLBACK_MODEL_REF",
    "BYTE_PROVIDER_FALLBACK_API_KEY",
    "BYTE_PROVIDER_FALLBACK_RANK",
    "BYTE_PROVIDER_FALLBACK_REASON_POLICY",
    "BYTE_PROVIDER_FALLBACK_PREVIEW_TOKEN_CAP",
    "BYTE_PROVIDER_FALLBACK_CONCURRENCY_CAP",
]:
    os.environ.pop(key, None)
os.environ["BYTE_ENGINE_AUTO_ALIAS"] = ""
