from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.ingestion.db import get_session


router = APIRouter(prefix="", tags=["documents"])


class DocumentListItem(BaseModel):
    id: int
    filename: str
    source_path: str
    title: str | None = None
    content_type: str | None = None
    file_size: int | None = None
    chunk_count: int
    ingestion_status: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


class DocumentListResponse(BaseModel):
    items: list[DocumentListItem]
    total: int
    page: int
    size: int


class DocumentChunkResponse(BaseModel):
    id: int
    chunk_index: int
    content: str
    token_count: int | None = None
    heading: str | None = None
    section_path: str | None = None
    start_char: int | None = None
    end_char: int | None = None


class DocumentDetailResponse(DocumentListItem):
    chunks: list[DocumentChunkResponse]


class DeleteDocumentResponse(BaseModel):
    deleted: bool


_DOCUMENT_SELECT = (
    "SELECT "
    "d.id, "
    "d.filename, "
    "d.source_path, "
    "d.title, "
    "d.content_type, "
    "d.file_size, "
    "d.ingestion_status, "
    "d.created_at, "
    "d.updated_at, "
    "(SELECT count(*) FROM chunks c WHERE c.document_id = d.id) AS chunk_count "
    "FROM documents d"
)


def _document_search_clause(q: str | None) -> tuple[str, dict[str, object]]:
    if q is None or not q.strip():
        return "", {}
    return "WHERE d.filename ILIKE :q OR d.title ILIKE :q", {"q": f"%{q.strip()}%"}


@router.get("/documents", response_model=DocumentListResponse)
async def list_documents(
    page: int = 1,
    size: int = 20,
    q: str | None = None,
    session: AsyncSession = Depends(get_session),
) -> DocumentListResponse:
    safe_page = max(page, 1)
    safe_size = max(size, 1)
    offset = (safe_page - 1) * safe_size
    where_clause, where_params = _document_search_clause(q)

    total_result = await session.execute(
        text(f"SELECT count(*) FROM documents d {where_clause}"),
        where_params,
    )
    items_result = await session.execute(
        text(
            f"{_DOCUMENT_SELECT} "
            f"{where_clause} "
            "ORDER BY d.updated_at DESC NULLS LAST, d.created_at DESC NULLS LAST, d.id DESC "
            "OFFSET :offset LIMIT :limit"
        ),
        {**where_params, "offset": offset, "limit": safe_size},
    )

    return DocumentListResponse(
        items=[DocumentListItem(**row) for row in items_result.mappings().all()],
        total=int(total_result.scalar_one()),
        page=safe_page,
        size=safe_size,
    )


@router.get("/documents/{document_id}", response_model=DocumentDetailResponse)
async def get_document_detail(
    document_id: int,
    session: AsyncSession = Depends(get_session),
) -> DocumentDetailResponse:
    document_result = await session.execute(
        text(f"{_DOCUMENT_SELECT} WHERE d.id = :document_id"),
        {"document_id": document_id},
    )
    document_row = document_result.mappings().first()
    if document_row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")

    chunk_result = await session.execute(
        text(
            "SELECT id, chunk_index, content, token_count, heading, section_path, start_char, end_char "
            "FROM chunks WHERE document_id = :document_id ORDER BY chunk_index ASC, id ASC"
        ),
        {"document_id": document_id},
    )
    return DocumentDetailResponse(
        **document_row,
        chunks=[DocumentChunkResponse(**row) for row in chunk_result.mappings().all()],
    )


@router.delete("/documents/{document_id}", response_model=DeleteDocumentResponse)
async def delete_document(
    document_id: int,
    session: AsyncSession = Depends(get_session),
) -> DeleteDocumentResponse:
    result = await session.execute(
        text("DELETE FROM documents WHERE id = :document_id"),
        {"document_id": document_id},
    )
    if result.rowcount == 0:
        await session.rollback()
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")

    await session.commit()
    return DeleteDocumentResponse(deleted=True)
