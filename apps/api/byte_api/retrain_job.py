"""One-off entrypoint to retrain Byte's learned optimizers, run as a scheduled ECS task.

EventBridge Scheduler -> ECS RunTask invokes this on a daily cadence (see
deploy/aws/cloudformation.yml: RetrainSchedule). It connects to the production database with the
same ``BYTE_DATABASE_URL`` the API uses, runs ``retrain_learned_models`` (the global defaults plus
every org that has accrued telemetry; idempotent and holdout-gated), prints a summary line, and
exits. No HTTP, no auth, no provider/API calls — a pure offline batch job.

Run standalone: ``python /app/apps/api/byte_api/retrain_job.py``.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

# Make ``byte_api`` importable no matter the working directory the scheduler launches us from.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


async def run_retrain() -> dict:
    """Open a DB session, retrain every learned phase, and return the summary."""
    from byte_api.db import SessionLocal, init_db
    from byte_api.services import retrain_learned_models

    await init_db()
    async with SessionLocal() as session:
        return await retrain_learned_models(session)


def main() -> int:
    summary = asyncio.run(run_retrain())
    # Single grep-able line for CloudWatch; the scheduled task's only output.
    print(f"BYTE_OPTIMIZER_RETRAIN_DONE {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
