from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.evaluation.llm_judge import evaluate_answer
from app.evaluation.metrics import compute_precision, compute_recall_at_k, evaluate_retrieval


DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+asyncpg://rag:devpassword@localhost:5433/rag_qa",
)
EVAL_SET_PATH = Path(__file__).resolve().parents[1] / "app" / "evaluation" / "eval_set.json"


def _async_database_url(database_url: str) -> str:
    if database_url.startswith("postgresql+asyncpg://"):
        return database_url
    if database_url.startswith("postgresql://"):
        return database_url.replace("postgresql://", "postgresql+asyncpg://", 1)
    return database_url


@asynccontextmanager
async def _session_context() -> AsyncIterator[AsyncSession]:
    try:
        engine = create_async_engine(_async_database_url(DATABASE_URL))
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


def _load_eval_sample() -> dict[str, object]:
    payload = json.loads(EVAL_SET_PATH.read_text(encoding="utf-8"))
    return payload[0]


async def _load_contexts(chunk_ids: list[int]) -> list[str]:
    async with _session_context() as session:
        result = await session.execute(
            text(
                "SELECT content FROM chunks WHERE id = ANY(:chunk_ids) ORDER BY id"
            ),
            {"chunk_ids": chunk_ids},
        )
        contexts = [row.content for row in result]
    if not contexts:
        pytest.skip("evaluation chunk contexts not available in test database")
    return contexts


def test_compute_recall_at_k_known_data() -> None:
    recall = compute_recall_at_k([10, 20, 30, 40, 50], [20, 40, 60], k=5)

    assert recall == pytest.approx(2 / 3)


def test_compute_precision_known_data() -> None:
    precision = compute_precision([10, 20, 30, 40], [20, 40, 60])

    assert precision == pytest.approx(0.5)


@pytest.mark.slow
def test_evaluate_retrieval_real_question() -> None:
    sample = _load_eval_sample()

    result = evaluate_retrieval(
        question=str(sample["question"]),
        relevant_chunk_ids=list(sample["relevant_chunk_ids"]),
        k=5,
    )

    assert result["question"] == sample["question"]
    assert result["retrieval_mode"] == "hybrid"
    assert len(result["retrieved_chunk_ids"]) <= 5
    assert 0.0 <= result["recall_at_k"] <= 1.0
    assert 0.0 <= result["precision"] <= 1.0


@pytest.mark.slow
def test_evaluate_answer_real_question() -> None:
    pytest.importorskip("ragas")
    sample = _load_eval_sample()
    contexts = pytest.importorskip("anyio").run(
        _load_contexts,
        list(sample["relevant_chunk_ids"]),
    )

    result = evaluate_answer(
        question=str(sample["question"]),
        answer=str(sample["expected_answer"]),
        contexts=contexts,
        gold_answer=str(sample["expected_answer"]),
        forbidden_claims=list(sample["forbidden_claims"]),
    )

    assert 0.0 <= result["answer_correctness"] <= 1.0
    assert 0.0 <= result["faithfulness"] <= 1.0
    assert 0.0 <= result["hallucination_rate"] <= 1.0
    assert isinstance(result["has_forbidden_claims"], bool)
