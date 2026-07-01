from collections.abc import AsyncGenerator

from sqlalchemy import JSON, Column, ForeignKey, Integer, String, Text, insert, text, update
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import declarative_base

from pgvector.sqlalchemy import Vector

from app.config import get_settings
from app.models.document import Chunk, EmbeddedChunk, ParsedDocument


Base = declarative_base()


class Document(Base):
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True)
    filename = Column(String(500), nullable=False)
    source_path = Column(String(1000), nullable=False, unique=True)
    content_hash = Column(String(64), nullable=False)
    content_type = Column(String(50))
    title = Column(String(500))
    source_type = Column(String(50))
    version = Column(Integer, nullable=False, default=1)
    ingestion_status = Column(String(20), default="pending")
    extra_metadata = Column("metadata", JSON, default={})


class DocumentChunk(Base):
    __tablename__ = "chunks"

    id = Column(Integer, primary_key=True)
    document_id = Column(Integer, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False)
    chunk_index = Column(Integer, nullable=False)
    content = Column(Text, nullable=False)
    token_count = Column(Integer)
    heading = Column(String(500))
    section_path = Column(String(1000))
    start_char = Column(Integer)
    end_char = Column(Integer)
    source_type = Column(String(50))
    extra_metadata = Column("metadata", JSON, default={})
    # Parent Document / Small-to-Big
    parent_chunk_index = Column(Integer, nullable=True)
    chunk_role = Column(String(10), default="leaf")
    # Contextual Retrieval (Anthropic)
    context_prefix = Column(Text, nullable=True)


class ChunkEmbedding(Base):
    __tablename__ = "chunk_embeddings"

    id = Column(Integer, primary_key=True)
    chunk_id = Column(
        Integer,
        ForeignKey("chunks.id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
    )
    embedding = Column(Vector(1024), nullable=False)
    model_name = Column(String(100), default="text-embedding-v4", nullable=False)


def _async_database_url(database_url: str) -> str:
    if database_url.startswith("postgresql+asyncpg://"):
        return database_url
    if database_url.startswith("postgresql://"):
        return database_url.replace("postgresql://", "postgresql+asyncpg://", 1)
    return database_url


def get_engine(database_url: str) -> AsyncEngine:
    return create_async_engine(_async_database_url(database_url))


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    settings = get_settings()
    engine = create_async_engine(_async_database_url(settings.DATABASE_URL))
    return async_sessionmaker(engine, expire_on_commit=False)


async def get_session() -> AsyncGenerator[AsyncSession, None]:
    async with get_session_factory()() as session:
        yield session


async def write_document(session: AsyncSession, doc: ParsedDocument) -> int:
    metadata = dict(doc.metadata or {})
    result = await session.execute(
        insert(Document)
        .values(
            filename=doc.filename,
            source_path=doc.source_path,
            content_hash=doc.content_hash,
            content_type=metadata.get("content_type"),
            title=doc.title,
            source_type=metadata.get("source_type"),
            extra_metadata=metadata,
            ingestion_status="completed",
        )
        .returning(Document.id)
    )
    return int(result.scalar_one())


async def write_chunks(session: AsyncSession, document_id: int, chunks: list[Chunk]) -> list[int]:
    if not chunks:
        return []

    values = [
        {
            "document_id": document_id,
            "chunk_index": chunk.chunk_index,
            "content": chunk.content,
            "token_count": chunk.token_count,
            "heading": chunk.heading,
            "section_path": chunk.section_path,
            "start_char": chunk.start_char,
            "end_char": chunk.end_char,
            "source_type": chunk.source_type,
            "extra_metadata": dict(chunk.metadata or {}),
            "parent_chunk_index": chunk.parent_chunk_index,
            "chunk_role": chunk.chunk_role,
            "context_prefix": chunk.context_prefix,
        }
        for chunk in chunks
    ]
    result = await session.execute(insert(DocumentChunk).returning(DocumentChunk.id), values)
    return [int(chunk_id) for chunk_id in result.scalars().all()]


async def write_embeddings(session: AsyncSession, chunk_embeddings: list[EmbeddedChunk]) -> None:
    if not chunk_embeddings:
        return

    values = [
        {
            "chunk_id": chunk_embedding.chunk_id,
            "embedding": chunk_embedding.embedding,
            "model_name": chunk_embedding.model_name,
        }
        for chunk_embedding in chunk_embeddings
    ]
    await session.execute(insert(ChunkEmbedding), values)


async def delete_old_chunks(session: AsyncSession, document_id: int) -> None:
    await session.execute(
        text("DELETE FROM chunks WHERE document_id = :document_id"),
        {"document_id": document_id},
    )


async def update_document_version(session: AsyncSession, document_id: int, content_hash: str) -> None:
    await session.execute(
        update(Document)
        .where(Document.id == document_id)
        .values(
            version=Document.version + 1,
            content_hash=content_hash,
        )
    )
