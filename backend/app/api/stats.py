from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.ingestion.db import get_session

router = APIRouter(prefix="", tags=["stats"])


async def _count(session: AsyncSession, table: str) -> int:
    result = await session.execute(text(f"SELECT count(*) FROM {table}"))
    return result.scalar_one()


async def _recent_jobs(session: AsyncSession, limit: int = 5) -> list[dict]:
    result = await session.execute(
        text(
            """
            SELECT id, source_path, status, documents_imported, chunks_created, created_at
            FROM ingestion_jobs
            ORDER BY created_at DESC
            LIMIT :limit
            """
        ),
        {"limit": limit},
    )
    return [
        {
            "id": str(row["id"]),
            "source_path": row["source_path"],
            "status": row["status"],
            "documents_imported": row["documents_imported"] or 0,
            "chunks_created": row["chunks_created"] or 0,
            "created_at": row["created_at"].isoformat() if row["created_at"] else None,
        }
        for row in result.mappings().all()
    ]


@router.get("/stats")
async def get_stats(session: AsyncSession = Depends(get_session)) -> dict:
    documents = await _count(session, "documents")
    chunks = await _count(session, "chunks")
    embeddings = await _count(session, "chunk_embeddings")
    conversations = await _count(session, "conversations")
    recent_jobs = await _recent_jobs(session)
    return {
        "documents": documents,
        "chunks": chunks,
        "embeddings": embeddings,
        "conversations": conversations,
        "recent_ingestion_jobs": recent_jobs,
    }
