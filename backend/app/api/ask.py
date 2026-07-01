from __future__ import annotations

import json
import logging
from time import perf_counter
from uuid import UUID, uuid4

import anyio
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.generation.context_assembler import assemble_context
from app.generation.generator import AnswerWithCitations, GenerationError, GenerationTimeoutError, generate_answer, generate_answer_stream
from app.ingestion.db import get_session
from app.ingestion.embedder import generate_embeddings
from app.models.retrieval import Citation, RankedChunk, RetrievedChunk
from app.retrieval.bm25 import bm25_search
from app.retrieval.dense import dense_search
from app.retrieval.fusion import rrf_fusion
from app.retrieval.query_rewriter import expand_search
from app.retrieval.reranker import do_rerank


logger = logging.getLogger(__name__)
router = APIRouter(prefix="", tags=["ask"])

_EMBEDDING_TIMEOUT_SECONDS = 5.0
_RERANK_TOP_K = 10
_RETRIEVAL_TOP_K = 50
_RERANK_TIMEOUT_SECONDS = 30.0
_RERANK_INPUT_LIMIT = 20
_MAX_CONTEXT_TOKENS = 90_000


class AskRequest(BaseModel):
    question: str
    conversation_id: UUID | None = None
    stream: bool = False


class AskMetadata(BaseModel):
    processing_time_ms: int
    chunk_count: int
    retrieval_methods: list[str]


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    metadata: AskMetadata


@router.post("/ask", response_model=AskResponse)
async def ask(
    request: AskRequest,
    session: AsyncSession = Depends(get_session),
) -> AskResponse | StreamingResponse:
    started_at = perf_counter()
    settings = get_settings()
    query_embedding = await _embed_question(request.question, settings)
    dense_results, bm25_results = await _retrieve_chunks(
        question=request.question,
        query_embedding=query_embedding,
        session=session,
        settings=settings,
    )

    retrieval_methods = _base_retrieval_methods(query_embedding)
    ranked = rrf_fusion(dense_results, bm25_results, k=60, top_k=_RETRIEVAL_TOP_K)

    if request.stream:
        return await _stream_answer(
            question=request.question,
            ranked=ranked,
            retrieval_methods=retrieval_methods,
            session=session,
            settings=settings,
            started_at=started_at,
            conversation_id=request.conversation_id,
        )

    if not ranked:
        return _not_found_response(started_at, retrieval_methods)

    reranked = await do_rerank(
        request.question,
        ranked[:_RERANK_INPUT_LIMIT],
        _RERANK_TOP_K,
        _RERANK_TIMEOUT_SECONDS,
    )
    retrieval_methods = _final_retrieval_methods(retrieval_methods, reranked)

    # Small-to-Big: expand leaf hits to parent chunks for richer LLM context
    expanded = await expand_to_parent_chunks(reranked, session, settings)

    context, citations = assemble_context(expanded, max_context_tokens=_MAX_CONTEXT_TOKENS)
    if not context or not citations:
        return _not_found_response(started_at, retrieval_methods)

    answer = await _generate_answer(request.question, context, citations, settings)
    response = AskResponse(
        answer=answer.answer,
        citations=answer.citations,
        metadata=AskMetadata(
            processing_time_ms=_processing_time_ms(started_at),
            chunk_count=answer.chunk_count,
            retrieval_methods=retrieval_methods,
        ),
    )

    if request.conversation_id is not None:
        await _persist_messages(
            session=session,
            conversation_id=request.conversation_id,
            question=request.question,
            answer=response.answer,
            citations=response.citations,
        )

    return response


async def _embed_question(question: str, settings: Settings) -> list[float] | None:
    try:
        with anyio.fail_after(_EMBEDDING_TIMEOUT_SECONDS):
            embeddings = await generate_embeddings([question], settings)
    except TimeoutError:
        logger.warning("ask_embedding_timeout")
        return None
    except Exception:  # noqa: BLE001
        logger.warning("ask_embedding_failed", exc_info=True)
        return None

    if not embeddings:
        return None
    return embeddings[0]


async def _retrieve_chunks(
    question: str,
    query_embedding: list[float] | None,
    session: AsyncSession,
    settings: Settings | None = None,
) -> tuple[list[RetrievedChunk], list[RetrievedChunk]]:
    active_settings = settings if settings is not None else get_settings()

    if active_settings.QUERY_REWRITE_ENABLED and query_embedding is not None:
        return await expand_search(
            question,
            dense_search,
            bm25_search,
            active_settings,
            session=session,
            top_k=_RETRIEVAL_TOP_K,
        )

    bm25_results = await bm25_search(question, top_k=_RETRIEVAL_TOP_K, session=session)
    if query_embedding is None:
        return [], bm25_results

    dense_results = await dense_search(query_embedding, top_k=_RETRIEVAL_TOP_K, session=session)
    return dense_results, bm25_results


async def _generate_answer(
    question: str,
    context: str,
    citations: list[Citation],
    settings: Settings,
) -> AnswerWithCitations:
    try:
        return await anyio.to_thread.run_sync(
            generate_answer,
            question,
            context,
            citations,
            settings,
        )
    except (GenerationError, GenerationTimeoutError) as exc:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="LLM 服务暂时不可用",
        ) from exc


def _base_retrieval_methods(query_embedding: list[float] | None) -> list[str]:
    if query_embedding is None:
        return ["bm25"]
    return ["dense", "bm25"]


def _final_retrieval_methods(
    retrieval_methods: list[str],
    reranked_chunks: list[RankedChunk],
) -> list[str]:
    if any(chunk.rerank_score is not None for chunk in reranked_chunks):
        return [*retrieval_methods, "reranker"]
    return retrieval_methods


def _not_found_response(started_at: float, retrieval_methods: list[str]) -> AskResponse:
    return AskResponse(
        answer="未找到相关信息",
        citations=[],
        metadata=AskMetadata(
            processing_time_ms=_processing_time_ms(started_at),
            chunk_count=0,
            retrieval_methods=retrieval_methods,
        ),
    )


def _processing_time_ms(started_at: float) -> int:
    return max(int((perf_counter() - started_at) * 1000), 1)


async def _persist_messages(
    session: AsyncSession,
    conversation_id: UUID,
    question: str,
    answer: str,
    citations: list[Citation],
) -> None:
    try:
        await session.execute(
            text(
                "INSERT INTO conversations (id, title, created_at, updated_at) "
                "VALUES (:conversation_id, :title, now(), now()) "
                "ON CONFLICT (id) DO NOTHING"
            ),
            {
                "conversation_id": conversation_id,
                "title": question[:50],
            },
        )
        await session.execute(
            text(
                "INSERT INTO messages (id, conversation_id, role, content, created_at) "
                "VALUES (:message_id, :conversation_id, 'user', :content, now())"
            ),
            {
                "message_id": uuid4(),
                "conversation_id": conversation_id,
                "content": question,
            },
        )
        await session.execute(
            text(
                "INSERT INTO messages (id, conversation_id, role, content, citations, created_at) "
                "VALUES (:message_id, :conversation_id, 'assistant', :content, CAST(:citations AS jsonb), now())"
            ),
            {
                "message_id": uuid4(),
                "conversation_id": conversation_id,
                "content": answer,
                "citations": json.dumps([citation.model_dump() for citation in citations]),
            },
        )
        await session.execute(
            text(
                "UPDATE conversations SET updated_at = now() WHERE id = :conversation_id"
            ),
            {"conversation_id": conversation_id},
        )
        await session.commit()
    except SQLAlchemyError:
        await session.rollback()
        logger.warning(
            "ask_persist_messages_failed",
            exc_info=True,
            extra={"conversation_id": str(conversation_id)},
        )


async def _stream_answer(
    question: str,
    ranked: list[RankedChunk],
    retrieval_methods: list[str],
    session: AsyncSession,
    settings: Settings,
    started_at: float,
    conversation_id: UUID | None,
) -> StreamingResponse:

    persist_payload: dict = {}

    async def _event_stream():
        try:
            if not ranked:
                yield f"data: {json.dumps({'event': 'content', 'text': '未找到相关信息'})}\n\n"
                yield f"data: {json.dumps({'event': 'metadata', 'processing_time_ms': _processing_time_ms(started_at), 'chunk_count': 0, 'retrieval_methods': retrieval_methods})}\n\n"
                yield "data: [DONE]\n\n"
                return

            reranked = await do_rerank(
                question,
                ranked[:_RERANK_INPUT_LIMIT],
                _RERANK_TOP_K,
                _RERANK_TIMEOUT_SECONDS,
            )
            final_methods = _final_retrieval_methods(retrieval_methods, reranked)
            expanded = await expand_to_parent_chunks(reranked, session, settings)
            context, citations = assemble_context(expanded, max_context_tokens=_MAX_CONTEXT_TOKENS)

            if not context or not citations:
                yield f"data: {json.dumps({'event': 'content', 'text': '未找到相关信息'})}\n\n"
                yield f"data: {json.dumps({'event': 'metadata', 'processing_time_ms': _processing_time_ms(started_at), 'chunk_count': 0, 'retrieval_methods': final_methods})}\n\n"
                yield "data: [DONE]\n\n"
                return

            full_answer_parts: list[str] = []
            citations_result: list[Citation] = []

            try:
                async for sse_event in generate_answer_stream(
                    question, context, citations, final_methods, settings
                ):
                    stripped = sse_event.strip()
                    if stripped == "data: [DONE]":
                        break
                    yield sse_event
                    if sse_event.startswith("data: "):
                        payload = json.loads(sse_event[len("data: "):].strip())
                        if payload.get("event") == "content":
                            full_answer_parts.append(payload.get("text", ""))
                        elif payload.get("event") == "citations":
                            citations_dicts = payload.get("citations", [])
                            citations_result = [Citation(**c) for c in citations_dicts]
            except (GenerationError, GenerationTimeoutError):
                yield f"data: {json.dumps({'event': 'error', 'message': 'LLM 服务暂时不可用'})}\n\n"
                yield "data: [DONE]\n\n"
                return

            yield f"data: {json.dumps({'event': 'metadata', 'processing_time_ms': _processing_time_ms(started_at), 'chunk_count': len(citations), 'retrieval_methods': final_methods})}\n\n"
            yield "data: [DONE]\n\n"

            if conversation_id is not None and full_answer_parts:
                persist_payload.update(
                    conversation_id=conversation_id,
                    question=question,
                    answer="".join(full_answer_parts),
                    citations=citations_result,
                )
        finally:
            if persist_payload:
                await _persist_messages(
                    session=session,
                    conversation_id=persist_payload["conversation_id"],
                    question=persist_payload["question"],
                    answer=persist_payload["answer"],
                    citations=persist_payload["citations"],
                )

    return StreamingResponse(
        content=_event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


async def expand_to_parent_chunks(
    chunks: list[RankedChunk],
    session: AsyncSession,
    settings: Settings,
) -> list[RankedChunk]:
    """Small-to-Big: replace leaf chunks with their parent chunks.

    When parent document mode is enabled and a leaf chunk references a
    parent, the leaf is swapped out for the parent's full content.  This
    gives the LLM richer context while keeping retrieval precision at the
    leaf level.
    """
    if not settings.PARENT_DOC_ENABLED:
        return chunks

    # Collect parent chunk indices from leaf metadata
    parent_refs: dict[int, int] = {}
    leaf_by_id: dict[int, RankedChunk] = {}

    for chunk in chunks:
        leaf_by_id[chunk.chunk_id] = chunk

    if not chunks:
        return chunks

    chunk_ids = [c.chunk_id for c in chunks]
    result = await session.execute(
        text(
            """
            SELECT c.id, c.parent_chunk_index
            FROM chunks c
            WHERE c.id = ANY(:chunk_ids)
              AND c.chunk_role = 'leaf'
              AND c.parent_chunk_index IS NOT NULL
            """
        ),
        {"chunk_ids": chunk_ids},
    )
    for row in result.mappings():
        parent_refs[row["id"]] = row["parent_chunk_index"]

    if not parent_refs:
        return chunks

    doc_ids = list({c.document_id for c in chunks if c.document_id})
    parent_indices = set(parent_refs.values())
    result = await session.execute(
        text(
            """
            SELECT c.id, c.document_id, c.chunk_index, c.content,
                   c.heading, c.section_path, c.start_char, c.end_char,
                   d.filename AS source_doc
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE c.document_id = ANY(:doc_ids)
              AND c.chunk_index = ANY(:parent_indices)
              AND c.chunk_role = 'parent'
            """
        ),
        {"doc_ids": doc_ids, "parent_indices": list(parent_indices)},
    )
    parent_by_index: dict[int, RankedChunk] = {}
    for row in result.mappings():
        parent_by_index[row["chunk_index"]] = RankedChunk(
            chunk_id=row["id"],
            document_id=row["document_id"],
            chunk_index=row["chunk_index"],
            content=row["content"],
            source_doc=row["source_doc"],
            section_path=row["section_path"],
            start_char=row["start_char"],
            end_char=row["end_char"],
            rrf_score=0.0,
            rerank_score=None,
        )

    # Replace leaves with parents (dedup: same parent replaces multiple leaves)
    expanded_ids: set[int] = set()
    expanded: list[RankedChunk] = []
    for chunk in chunks:
        parent_idx = parent_refs.get(chunk.chunk_id)
        if parent_idx is not None and parent_idx in parent_by_index:
            parent = parent_by_index[parent_idx]
            if parent.chunk_id not in expanded_ids:
                # Inherit the leaf's best score so parent sorts correctly
                score = chunk.rerank_score if chunk.rerank_score is not None else chunk.rrf_score
                parent = parent.model_copy(update={
                    "rrf_score": score if chunk.rerank_score is None else chunk.rrf_score,
                    "rerank_score": chunk.rerank_score,
                })
                expanded.append(parent)
                expanded_ids.add(parent.chunk_id)
        else:
            expanded.append(chunk)

    return expanded
