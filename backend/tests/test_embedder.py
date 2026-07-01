import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
import pytest_asyncio
from asyncpg.exceptions import InvalidPasswordError
from sqlalchemy.exc import DBAPIError
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.config import Settings
from app.ingestion.db import (
    delete_old_chunks,
    get_engine,
    write_chunks,
    write_document,
    write_embeddings,
)
from app.ingestion.embedder import generate_embeddings
from app.models.document import Chunk, EmbeddedChunk, ParsedDocument


DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+asyncpg://rag:devpassword@localhost:5433/rag_qa",
)
MIGRATIONS_DIR = Path(__file__).resolve().parents[2] / "migrations"


def _settings() -> Settings:
    return Settings(
        DATABASE_URL=DATABASE_URL,
        DASHSCOPE_API_KEY="test-key",
        DASHSCOPE_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1",
        EMBEDDING_MODEL="text-embedding-v4",
        EMBEDDING_DIMENSIONS=1024,
        DEEPSEEK_API_KEY="test-key",
    )


def _document() -> ParsedDocument:
    return ParsedDocument(
        filename="embedder-test.md",
        source_path=f"tests/embedder/{uuid4()}.md",
        content_hash=uuid4().hex,
        title="Embedder Test",
        content="OSPF adjacency and route exchange test content.",
        metadata={"content_type": "markdown", "source_type": "cisco"},
    )


def _chunks(document_id: int, count: int = 10) -> list[Chunk]:
    return [
        Chunk(
            document_id=document_id,
            chunk_index=index,
            content=f"OSPF neighbor state test chunk {index}. Area 0 reaches FULL adjacency.",
            token_count=12,
            heading="OSPF",
            section_path="Routing > OSPF",
            start_char=index * 10,
            end_char=index * 10 + 9,
            source_type="cisco",
            metadata={"test": True},
        )
        for index in range(count)
    ]


def _embeddings(chunk_ids: list[int]) -> list[EmbeddedChunk]:
    return [
        EmbeddedChunk(
            chunk_id=chunk_id,
            embedding=[float(index % 7) / 7 for index in range(1024)],
            model_name="text-embedding-v4",
        )
        for chunk_id in chunk_ids
    ]


@pytest_asyncio.fixture
async def session():
    engine = get_engine(DATABASE_URL)
    try:
        async with engine.begin() as connection:
            await connection.execute(text("SELECT 1"))
    except (DBAPIError, InvalidPasswordError, OSError) as exc:
        await engine.dispose()
        pytest.skip(f"database not available: {exc}")
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    async with session_factory() as session:
        yield session
        await session.rollback()
    await engine.dispose()


@pytest.mark.asyncio
async def test_generate_embeddings_mock():
    response = SimpleNamespace(
        data=[SimpleNamespace(embedding=[float(index) for index in range(1024)])]
    )
    embeddings_resource = SimpleNamespace(create=AsyncMock(return_value=response))
    client = SimpleNamespace(embeddings=embeddings_resource, close=AsyncMock())

    with patch("app.ingestion.embedder.AsyncOpenAI", return_value=client) as client_class:
        embeddings = await generate_embeddings(["OSPF neighbor setup"], _settings())

    assert len(embeddings) == 1
    assert len(embeddings[0]) == 1024
    client_class.assert_called_once_with(
        api_key="test-key",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
    embeddings_resource.create.assert_awaited_once_with(
        model="text-embedding-v4",
        input=["OSPF neighbor setup"],
        dimensions=1024,
    )
    client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_write_embeddings_db(session):
    document_id = await write_document(session, _document())
    chunk_ids = await write_chunks(session, document_id, _chunks(document_id))

    await write_embeddings(session, _embeddings(chunk_ids))
    await session.commit()

    result = await session.execute(
        text("SELECT vector_dims(embedding) FROM chunk_embeddings WHERE chunk_id = :chunk_id"),
        {"chunk_id": chunk_ids[0]},
    )

    assert result.scalar_one() == 1024


@pytest.mark.asyncio
async def test_bm25_search(session):
    document_id = await write_document(session, _document())
    await write_chunks(session, document_id, _chunks(document_id))
    await session.commit()

    result = await session.execute(
        text(
            "SELECT id, pdb.score(id) "
            "FROM chunks "
            "WHERE chunks.content ||| 'OSPF' "
            "LIMIT 5"
        )
    )

    rows = result.all()
    assert rows
    assert all(row[1] is not None for row in rows)


@pytest.mark.asyncio
async def test_re_ingest_delete_old(session):
    document_id = await write_document(session, _document())
    chunk_ids = await write_chunks(session, document_id, _chunks(document_id))
    await write_embeddings(session, _embeddings(chunk_ids))

    await delete_old_chunks(session, document_id)
    await session.commit()

    chunk_count = await session.scalar(
        text("SELECT count(*) FROM chunks WHERE document_id = :document_id"),
        {"document_id": document_id},
    )
    embedding_count = await session.scalar(
        text(
            "SELECT count(*) FROM chunk_embeddings "
            "WHERE chunk_id = ANY(:chunk_ids)"
        ),
        {"chunk_ids": chunk_ids},
    )

    assert chunk_count == 0
    assert embedding_count == 0
