from __future__ import annotations

import logging
from typing import TypedDict

import anyio
from openai import AsyncOpenAI

from app.config import Settings, get_settings


logger = logging.getLogger(__name__)

_FAITHFULNESS_THRESHOLD = 0.7
_RAGAS_CONTEXT_CHAR_BUDGET = 12_000
_RAGAS_CONTEXT_ITEM_CHAR_LIMIT = 4_000
_RAGAS_LLM_MAX_TOKENS = 4_096


class AnswerEvaluationResult(TypedDict):
    answer_correctness: float
    faithfulness: float
    hallucination_rate: float
    has_forbidden_claims: bool


def evaluate_answer(
    question: str,
    answer: str,
    contexts: list[str],
    gold_answer: str,
    forbidden_claims: list[str] | None = None,
) -> AnswerEvaluationResult:
    logger.info(
        "evaluate_answer_started",
        extra={"question": question, "context_count": len(contexts), "has_forbidden_claims": bool(forbidden_claims)},
    )
    result = anyio.run(
        _evaluate_answer_async,
        question,
        answer,
        contexts,
        gold_answer,
        forbidden_claims,
    )
    logger.info(
        "evaluate_answer_completed",
        extra={
            "answer_correctness": result["answer_correctness"],
            "faithfulness": result["faithfulness"],
            "hallucination_rate": result["hallucination_rate"],
            "has_forbidden_claims": result["has_forbidden_claims"],
        },
    )
    return result


async def _evaluate_answer_async(
    question: str,
    answer: str,
    contexts: list[str],
    gold_answer: str,
    forbidden_claims: list[str] | None,
) -> AnswerEvaluationResult:
    normalized_contexts = _normalize_contexts(contexts)
    if not normalized_contexts:
        logger.warning("evaluate_answer_empty_contexts")
        has_forbidden_claims = _contains_forbidden_claim(answer, forbidden_claims)
        return AnswerEvaluationResult(
            answer_correctness=0.0,
            faithfulness=0.0,
            hallucination_rate=1.0,
            has_forbidden_claims=has_forbidden_claims,
        )

    answer_correctness_metric, faithfulness_metric = _build_metrics(get_settings())

    if gold_answer.strip():
        answer_correctness_result = await answer_correctness_metric.ascore(
            user_input=question,
            response=answer,
            reference=gold_answer,
        )
        correctness = float(answer_correctness_result.value)
    else:
        logger.warning("evaluate_answer_empty_gold_answer")
        correctness = 0.0

    faithfulness_result = await faithfulness_metric.ascore(
        user_input=question,
        response=answer,
        retrieved_contexts=normalized_contexts,
    )

    faithfulness_score = float(faithfulness_result.value)
    has_forbidden_claims = False
    if faithfulness_score < _FAITHFULNESS_THRESHOLD:
        has_forbidden_claims = _contains_forbidden_claim(answer, forbidden_claims)

    return AnswerEvaluationResult(
        answer_correctness=correctness,
        faithfulness=faithfulness_score,
        hallucination_rate=max(0.0, 1.0 - faithfulness_score),
        has_forbidden_claims=has_forbidden_claims,
    )


def _build_metrics(settings: Settings):
    try:
        from ragas.embeddings.base import embedding_factory
        from ragas.llms import llm_factory
        from ragas.metrics.collections import AnswerCorrectness, Faithfulness
    except ImportError as exc:
        raise RuntimeError("ragas must be installed to run evaluation") from exc

    llm_client = AsyncOpenAI(
        api_key=settings.DEEPSEEK_API_KEY,
        base_url=settings.DEEPSEEK_BASE_URL,
    )
    embedding_client = AsyncOpenAI(
        api_key=settings.DASHSCOPE_API_KEY,
        base_url=settings.DASHSCOPE_BASE_URL,
    )
    llm = llm_factory(settings.DEEPSEEK_MODEL, client=llm_client, provider="openai")
    llm.model_args["max_tokens"] = _RAGAS_LLM_MAX_TOKENS
    embeddings = embedding_factory(
        provider="openai",
        model=settings.EMBEDDING_MODEL,
        client=embedding_client,
    )

    answer_correctness_metric = AnswerCorrectness(
        llm=llm,
        embeddings=embeddings,
        weights=[0.5, 0.5],
    )
    faithfulness_metric = Faithfulness(llm=llm)
    return answer_correctness_metric, faithfulness_metric


def _contains_forbidden_claim(answer: str, forbidden_claims: list[str] | None) -> bool:
    if not forbidden_claims:
        return False
    normalized_answer = answer.casefold()
    return any(claim.casefold() in normalized_answer for claim in forbidden_claims)


def _normalize_contexts(contexts: list[str]) -> list[str]:
    normalized_contexts: list[str] = []
    used_chars = 0
    for context in contexts:
        normalized_context = context.strip()
        if not normalized_context:
            continue
        clipped_context = normalized_context[:_RAGAS_CONTEXT_ITEM_CHAR_LIMIT]
        remaining_budget = _RAGAS_CONTEXT_CHAR_BUDGET - used_chars
        if remaining_budget <= 0:
            break
        normalized_contexts.append(clipped_context[:remaining_budget])
        used_chars += len(normalized_contexts[-1])
    return normalized_contexts
