from __future__ import annotations

from datetime import datetime
from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.ingestion.db import get_session


router = APIRouter(prefix="", tags=["conversations"])


class ConversationSummary(BaseModel):
    id: UUID
    title: Optional[str] = None
    created_at: datetime
    updated_at: Optional[datetime] = None


class CreateConversationRequest(BaseModel):
    title: Optional[str] = None


class RenameConversationRequest(BaseModel):
    title: str


class MessageResponse(BaseModel):
    id: UUID
    role: str
    content: str
    citations: Optional[list[dict]] = None
    created_at: datetime


@router.get("/conversations", response_model=list[ConversationSummary])
async def list_conversations(
    offset: int = 0,
    limit: int = 20,
    q: Optional[str] = None,
    session: AsyncSession = Depends(get_session),
) -> list[ConversationSummary]:
    if q is None:
        query = (
            "SELECT id, title, created_at, updated_at "
            "FROM conversations "
            "ORDER BY updated_at DESC "
            "OFFSET :offset "
            "LIMIT :limit"
        )
        params = {"offset": offset, "limit": limit}
    else:
        query = (
            "SELECT id, title, created_at, updated_at "
            "FROM conversations "
            "WHERE title ILIKE '%' || :q || '%' "
            "ORDER BY updated_at DESC "
            "OFFSET :offset "
            "LIMIT :limit"
        )
        params = {"offset": offset, "limit": limit, "q": q}

    result = await session.execute(
        text(query),
        params,
    )
    return [ConversationSummary(**row) for row in result.mappings().all()]


@router.post("/conversations", response_model=ConversationSummary)
async def create_conversation(
    request: CreateConversationRequest,
    session: AsyncSession = Depends(get_session),
) -> ConversationSummary:
    result = await session.execute(
        text(
            "INSERT INTO conversations (title) "
            "VALUES (:title) "
            "RETURNING id, title, created_at, updated_at"
        ),
        {"title": request.title},
    )
    await session.commit()
    return ConversationSummary(**result.mappings().one())


@router.delete("/conversations/{conversation_id}")
async def delete_conversation(
    conversation_id: UUID,
    session: AsyncSession = Depends(get_session),
) -> dict[str, bool]:
    await session.execute(
        text("DELETE FROM messages WHERE conversation_id = :id"),
        {"id": conversation_id},
    )
    result = await session.execute(
        text("DELETE FROM conversations WHERE id = :id"),
        {"id": conversation_id},
    )
    if result.rowcount == 0:
        await session.rollback()
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found")

    await session.commit()
    return {"ok": True}


@router.patch("/conversations/{conversation_id}", response_model=ConversationSummary)
async def rename_conversation(
    conversation_id: UUID,
    request: RenameConversationRequest,
    session: AsyncSession = Depends(get_session),
) -> ConversationSummary:
    result = await session.execute(
        text(
            "UPDATE conversations "
            "SET title = :title, updated_at = now() "
            "WHERE id = :id "
            "RETURNING id, title, created_at, updated_at"
        ),
        {"id": conversation_id, "title": request.title},
    )
    row = result.mappings().first()
    if row is None:
        await session.rollback()
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found")

    await session.commit()
    return ConversationSummary(**row)


@router.get("/conversations/{conversation_id}/messages", response_model=list[MessageResponse])
async def get_messages(
    conversation_id: UUID,
    session: AsyncSession = Depends(get_session),
) -> list[MessageResponse]:
    result = await session.execute(
        text(
            "SELECT id, role, content, citations, created_at "
            "FROM messages "
            "WHERE conversation_id = :conversation_id "
            "ORDER BY created_at"
        ),
        {"conversation_id": conversation_id},
    )
    return [MessageResponse(**row) for row in result.mappings().all()]
