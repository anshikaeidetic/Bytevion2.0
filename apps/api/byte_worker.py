from __future__ import annotations

import argparse
import asyncio

from byte_api.certification_worker import run_worker_forever, run_worker_once
from byte_api.db import SessionLocal


async def _main(once: bool, poll_seconds: float) -> None:
    if once:
        async with SessionLocal() as session:
            await run_worker_once(session)
        return
    await run_worker_forever(SessionLocal, poll_seconds=poll_seconds)


def main() -> None:
    parser = argparse.ArgumentParser(prog="byte-worker")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=2.0)
    args = parser.parse_args()
    asyncio.run(_main(args.once, args.poll_seconds))


if __name__ == "__main__":
    main()
