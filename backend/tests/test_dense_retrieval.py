import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.retrieval.dense import dense_search


DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+asyncpg://rag:devpassword@localhost:5433/rag_qa",
)


def async_database_url(database_url: str) -> str:
    if database_url.startswith("postgresql+asyncpg://"):
        return database_url
    if database_url.startswith("postgresql://"):
        return database_url.replace("postgresql://", "postgresql+asyncpg://", 1)
    return database_url


@asynccontextmanager
async def session_context() -> AsyncIterator[AsyncSession]:
    try:
        engine = create_async_engine(async_database_url(DATABASE_URL))
    except ModuleNotFoundError as exc:
        pytest.skip(f"database driver not available: {exc}")

    try:
        async with engine.begin() as connection:
            await connection.execute(text("SELECT 1"))
        session_factory = async_sessionmaker(engine, expire_on_commit=False)
        async with session_factory() as session:
            yield session
    except (DBAPIError, OSError) as exc:
        pytest.skip(f"database not available: {exc}")
    finally:
        await engine.dispose()


async def ospf_query_embedding(session: AsyncSession) -> list[float]:
    result = await session.execute(
        text(
            """
            SELECT e.embedding::text
            FROM chunks c
            JOIN chunk_embeddings e ON e.chunk_id = c.id
            WHERE c.content ILIKE :query OR c.section_path ILIKE :query
            LIMIT 1
            """
        ),
        {"query": "%OSPF%"},
    )
    embedding_text = result.scalar_one_or_none()
    if embedding_text is None:
        pytest.skip("OSPF embedding not available in test database")
    return [float(value) for value in embedding_text.strip("[]").split(",")]


@pytest.mark.asyncio
async def test_known_document():
    async with session_context() as session:
        query_embedding = await ospf_query_embedding(session)
        results = await dense_search(query_embedding, top_k=50, session=session)

    assert results
    assert any("OSPF" in chunk.content.upper() or "OSPF" in (chunk.section_path or "").upper() for chunk in results)
    assert all(chunk.retrieval_method == "dense" for chunk in results)


@pytest.mark.asyncio
async def test_empty_result():
    async with session_context() as session:
        results = await dense_search([0.0] * 1024, session=session)

    assert results == []


@pytest.mark.asyncio
async def test_top_k():
    async with session_context() as session:
        query_embedding = await ospf_query_embedding(session)
        results = await dense_search(query_embedding, top_k=5, session=session)

    assert len(results) == 5
