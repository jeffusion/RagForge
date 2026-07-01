from __future__ import annotations

import logging
from typing import Final, Literal, TypedDict

import anyio

from app.config import get_settings
from app.evaluation.llm_judge import AnswerEvaluationResult, evaluate_answer
from app.evaluation.metrics import (
    RetrievalMode,
    _retrieve_chunks_for_mode,
    compute_precision,
    compute_recall_at_k,
    to_ranked_chunks,
)
from app.generation.context_assembler import assemble_context
from app.generation.generator import generate_answer


logger = logging.getLogger(__name__)

_COMPARISON_TOP_K: Final[int] = 5


class ModeComparisonResult(TypedDict):
    retrieval_mode: RetrievalMode
    retrieved_chunk_ids: list[int]
    recall_at_k: float
    precision: float
    answer: str
    answer_correctness: float
    faithfulness: float
    hallucination_rate: float
    has_forbidden_claims: bool


class ComparisonResult(TypedDict):
    question: str
    results: dict[str, ModeComparisonResult]


def run_comparison(
    question: str,
    relevant_chunk_ids: list[int],
    gold_answer: str,
    forbidden_claims: list[str] | None = None,
) -> ComparisonResult:
    logger.info("run_comparison_started", extra={"question": question})
    result = anyio.run(
        _run_comparison_async,
        question,
        relevant_chunk_ids,
        gold_answer,
        forbidden_claims,
    )
    logger.info("run_comparison_completed", extra={"question": question})
    return result


async def _run_comparison_async(
    question: str,
    relevant_chunk_ids: list[int],
    gold_answer: str,
    forbidden_claims: list[str] | None,
) -> ComparisonResult:
    results: dict[str, ModeComparisonResult] = {}
    for retrieval_mode in ("dense", "bm25", "hybrid"):
        mode_result = await _evaluate_mode(
            question=question,
            retrieval_mode=retrieval_mode,
            relevant_chunk_ids=relevant_chunk_ids,
            gold_answer=gold_answer,
            forbidden_claims=forbidden_claims,
        )
        results[retrieval_mode] = mode_result
    return ComparisonResult(question=question, results=results)


async def _evaluate_mode(
    question: str,
    retrieval_mode: RetrievalMode,
    relevant_chunk_ids: list[int],
    gold_answer: str,
    forbidden_claims: list[str] | None,
) -> ModeComparisonResult:
    logger.info("comparison_mode_started", extra={"question": question, "retrieval_mode": retrieval_mode})
    retrieved_chunks = await _retrieve_chunks_for_mode(
        question=question,
        retrieval_mode=retrieval_mode,
        top_k=_COMPARISON_TOP_K,
    )
    retrieved_chunk_ids = [chunk.chunk_id for chunk in retrieved_chunks]
    ranked_chunks = to_ranked_chunks(retrieved_chunks)
    context, citations = assemble_context(ranked_chunks)
    answer_result = await anyio.to_thread.run_sync(
        generate_answer,
        question,
        context,
        citations,
        get_settings(),
    )
    answer_metrics: AnswerEvaluationResult = await anyio.to_thread.run_sync(
        evaluate_answer,
        question,
        answer_result.answer,
        [chunk.content for chunk in retrieved_chunks],
        gold_answer,
        forbidden_claims,
    )
    logger.info(
        "comparison_mode_completed",
        extra={"retrieval_mode": retrieval_mode, "retrieved_count": len(retrieved_chunk_ids)},
    )
    return ModeComparisonResult(
        retrieval_mode=retrieval_mode,
        retrieved_chunk_ids=retrieved_chunk_ids,
        recall_at_k=compute_recall_at_k(retrieved_chunk_ids, relevant_chunk_ids, k=_COMPARISON_TOP_K),
        precision=compute_precision(retrieved_chunk_ids, relevant_chunk_ids),
        answer=answer_result.answer,
        answer_correctness=answer_metrics["answer_correctness"],
        faithfulness=answer_metrics["faithfulness"],
        hallucination_rate=answer_metrics["hallucination_rate"],
        has_forbidden_claims=answer_metrics["has_forbidden_claims"],
    )
