from __future__ import annotations

import logging
from typing import Final, Literal, TypedDict

import anyio
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.ingestion.db import get_session_factory
from app.ingestion.embedder import generate_embeddings
from app.models.retrieval import RankedChunk, RetrievedChunk
from app.retrieval.bm25 import bm25_search
from app.retrieval.dense import dense_search
from app.retrieval.fusion import rrf_fusion


logger = logging.getLogger(__name__)

DEFAULT_TOP_K: Final[int] = 5
RetrievalMode = Literal["dense", "bm25", "hybrid"]


class RetrievalEvaluationResult(TypedDict):
    question: str
    retrieval_mode: RetrievalMode
    retrieved_chunk_ids: list[int]
    relevant_chunk_ids: list[int]
    recall_at_k: float
    precision: float


def compute_recall_at_k(
    retrieved_chunk_ids: list[int],
    relevant_chunk_ids: list[int],
    k: int = DEFAULT_TOP_K,
) -> float:
    logger.info(
        "compute_recall_at_k_started",
        extra={"retrieved_count": len(retrieved_chunk_ids), "relevant_count": len(relevant_chunk_ids), "k": k},
    )
    if k <= 0 or not relevant_chunk_ids:
        return 0.0

    retrieved_top_k = set(retrieved_chunk_ids[:k])
    relevant_ids = set(relevant_chunk_ids)
    hits = len(retrieved_top_k & relevant_ids)
    recall = hits / len(relevant_ids)
    logger.info("compute_recall_at_k_completed", extra={"hits": hits, "recall": recall})
    return recall


def compute_precision(
    retrieved_chunk_ids: list[int],
    relevant_chunk_ids: list[int],
) -> float:
    logger.info(
        "compute_precision_started",
        extra={"retrieved_count": len(retrieved_chunk_ids), "relevant_count": len(relevant_chunk_ids)},
    )
    if not retrieved_chunk_ids:
        return 0.0

    retrieved_ids = set(retrieved_chunk_ids)
    relevant_ids = set(relevant_chunk_ids)
    hits = len(retrieved_ids & relevant_ids)
    precision = hits / len(retrieved_ids)
    logger.info("compute_precision_completed", extra={"hits": hits, "precision": precision})
    return precision


def evaluate_retrieval(
    question: str,
    relevant_chunk_ids: list[int],
    k: int = DEFAULT_TOP_K,
) -> RetrievalEvaluationResult:
    logger.info("evaluate_retrieval_started", extra={"question": question, "k": k})
    result = anyio.run(_evaluate_retrieval_async, question, relevant_chunk_ids, k)
    logger.info(
        "evaluate_retrieval_completed",
        extra={"question": question, "recall_at_k": result["recall_at_k"], "precision": result["precision"]},
    )
    return result


async def _evaluate_retrieval_async(
    question: str,
    relevant_chunk_ids: list[int],
    k: int,
) -> RetrievalEvaluationResult:
    retrieved_chunks = await _retrieve_chunks_for_mode(question=question, retrieval_mode="hybrid", top_k=k)
    retrieved_chunk_ids = [chunk.chunk_id for chunk in retrieved_chunks]
    return RetrievalEvaluationResult(
        question=question,
        retrieval_mode="hybrid",
        retrieved_chunk_ids=retrieved_chunk_ids,
        relevant_chunk_ids=list(relevant_chunk_ids),
        recall_at_k=compute_recall_at_k(retrieved_chunk_ids, relevant_chunk_ids, k=k),
        precision=compute_precision(retrieved_chunk_ids, relevant_chunk_ids),
    )


async def _retrieve_chunks_for_mode(
    question: str,
    retrieval_mode: RetrievalMode,
    top_k: int,
    settings: Settings | None = None,
) -> list[RetrievedChunk]:
    logger.info(
        "retrieve_chunks_for_mode_started",
        extra={"question": question, "retrieval_mode": retrieval_mode, "top_k": top_k},
    )
    active_settings = settings if settings is not None else get_settings()
    session_factory = get_session_factory()
    async with session_factory() as session:
        retrieved_chunks = await _retrieve_chunks_with_session(
            question=question,
            retrieval_mode=retrieval_mode,
            top_k=top_k,
            session=session,
            settings=active_settings,
        )
    logger.info(
        "retrieve_chunks_for_mode_completed",
        extra={"retrieval_mode": retrieval_mode, "result_count": len(retrieved_chunks)},
    )
    return retrieved_chunks


async def _retrieve_chunks_with_session(
    question: str,
    retrieval_mode: RetrievalMode,
    top_k: int,
    session: AsyncSession,
    settings: Settings,
) -> list[RetrievedChunk]:
    if top_k <= 0:
        return []

    match retrieval_mode:
        case "bm25":
            return await bm25_search(question, top_k=top_k, session=session)
        case "dense":
            query_embedding = await _embed_question(question, settings)
            return await dense_search(query_embedding, top_k=top_k, session=session)
        case "hybrid":
            query_embedding = await _embed_question(question, settings)
            dense_results = await dense_search(query_embedding, top_k=top_k, session=session)
            bm25_results = await bm25_search(question, top_k=top_k, session=session)
            fused_results = rrf_fusion(dense_results, bm25_results, top_k=top_k)
            return [_ranked_chunk_to_retrieved_chunk(chunk) for chunk in fused_results]
        case unreachable:
            raise ValueError(f"Unsupported retrieval mode: {unreachable}")


async def _embed_question(question: str, settings: Settings) -> list[float]:
    logger.info("evaluation_embedding_started", extra={"question": question})
    embeddings = await generate_embeddings([question], settings)
    if not embeddings:
        raise RuntimeError("Embedding API returned no vectors for evaluation question")
    logger.info("evaluation_embedding_completed", extra={"dimensions": len(embeddings[0])})
    return embeddings[0]


def to_ranked_chunks(retrieved_chunks: list[RetrievedChunk]) -> list[RankedChunk]:
    return [
        RankedChunk(
            chunk_id=chunk.chunk_id,
            chunk_index=chunk.chunk_index,
            content=chunk.content,
            source_doc=chunk.source_doc,
            section_path=chunk.section_path,
            start_char=chunk.start_char,
            end_char=chunk.end_char,
            rrf_score=chunk.score,
            rerank_score=None,
        )
        for chunk in retrieved_chunks
    ]


def _ranked_chunk_to_retrieved_chunk(chunk: RankedChunk) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk.chunk_id,
        chunk_index=chunk.chunk_index,
        content=chunk.content,
        source_doc=chunk.source_doc,
        section_path=chunk.section_path,
        start_char=chunk.start_char,
        end_char=chunk.end_char,
        score=chunk.rrf_score,
        retrieval_method="rrf",
    )
