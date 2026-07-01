import os

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.retrieval.bm25 import bm25_search


DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+asyncpg://rag:devpassword@localhost:5433/rag_qa",
)


def _async_database_url(database_url: str) -> str:
    if database_url.startswith("postgresql+asyncpg://"):
        return database_url
    if database_url.startswith("postgresql://"):
        return database_url.replace("postgresql://", "postgresql+asyncpg://", 1)
    return database_url


@pytest_asyncio.fixture
async def session():
    try:
        engine = create_async_engine(_async_database_url(DATABASE_URL))
    except ModuleNotFoundError as exc:
        pytest.skip(f"database driver not available: {exc}")

    try:
        async with engine.begin() as connection:
            await connection.execute(text("SELECT 1"))
    except (DBAPIError, OSError) as exc:
        await engine.dispose()
        pytest.skip(f"database not available: {exc}")

    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    async with session_factory() as session:
        yield session

    await engine.dispose()


@pytest.mark.asyncio
async def test_exact_keyword(session):
    chunks = await bm25_search("OSPF neighbor", top_k=50, session=session)

    assert any("ospf" in chunk.content.lower() for chunk in chunks)
    assert any("neighbor" in chunk.content.lower() for chunk in chunks)
    assert all(chunk.retrieval_method == "bm25" for chunk in chunks)
    assert all(chunk.score > 0 for chunk in chunks)


@pytest.mark.asyncio
async def test_bgp_query(session):
    chunks = await bm25_search("BGP route", top_k=50, session=session)

    assert chunks
    assert any(
        "bgp" in chunk.content.lower() or "route" in chunk.content.lower()
        for chunk in chunks
    )
    assert all(chunk.retrieval_method == "bm25" for chunk in chunks)


@pytest.mark.asyncio
async def test_top_k(session):
    chunks = await bm25_search("OSPF neighbor", top_k=5, session=session)

    assert len(chunks) <= 5


@pytest.mark.asyncio
async def test_unknown_query(session):
    chunks = await bm25_search("xyzzy_nonexistent_12345", top_k=50, session=session)

    assert len(chunks) <= 1
