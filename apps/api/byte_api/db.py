from __future__ import annotations

import asyncio
import contextlib
import os
from collections.abc import AsyncIterator

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.pool import NullPool

from .config import get_settings


class Base(DeclarativeBase):
    pass


settings = get_settings()


def _create_engine():
    url = settings.database_url
    kwargs = {"future": True}
    if os.getenv("BYTE_DB_NULLPOOL", "1") == "1" and url.startswith(("postgresql", "postgres")):
        kwargs["poolclass"] = NullPool
    return create_async_engine(url, **kwargs)


engine = _create_engine()
SessionLocal = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)


async def init_db() -> None:
    from . import models

    _ = models
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def get_session() -> AsyncIterator[AsyncSession]:
    session = SessionLocal()
    try:
        yield session
    finally:
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await session.close()
