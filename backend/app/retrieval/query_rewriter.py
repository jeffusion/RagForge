import logging
from collections.abc import Awaitable, Callable

import openai
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.ingestion.embedder import generate_embeddings
from app.models.retrieval import RetrievedChunk


logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a network operations expert. Given a user question about networking, "
    "generate alternative phrasings that capture the same intent from different "
    "angles. Each variant should use different terminology or focus on a different "
    "aspect. Output one variant per line, no numbering."
)

DenseSearchFn = Callable[..., Awaitable[list[RetrievedChunk]]]
BM25SearchFn = Callable[..., Awaitable[list[RetrievedChunk]]]


async def rewrite_query(
    question: str,
    num_variants: int = 2,
    *,
    settings: Settings,
) -> list[str]:
    client = openai.AsyncOpenAI(
        api_key=settings.DEEPSEEK_API_KEY,
        base_url=settings.DEEPSEEK_BASE_URL,
    )
    try:
        response = await client.chat.completions.create(
            model=settings.DEEPSEEK_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Generate {num_variants} alternative phrasings for this "
                        f"question:\n{question}"
                    ),
                },
            ],
        )
        content = response.choices[0].message.content or ""
        variants = [line.strip() for line in content.splitlines() if line.strip()]
        return [question] + variants[:num_variants]
    except Exception as exc:
        logger.warning("Query rewrite failed; falling back to original question: %s", exc)
        return [question]
    finally:
        await client.close()


async def expand_search(
    question: str,
    dense_search_fn: DenseSearchFn,
    bm25_search_fn: BM25SearchFn,
    settings: Settings,
    *,
    session: AsyncSession | None = None,
    top_k: int = 50,
) -> tuple[list[RetrievedChunk], list[RetrievedChunk]]:
    queries = await rewrite_query(question, settings=settings)
    dense_by_id: dict[int, RetrievedChunk] = {}
    bm25_by_id: dict[int, RetrievedChunk] = {}

    for query in queries:
        embeddings = await generate_embeddings([query], settings)
        query_embedding = embeddings[0] if embeddings else []

        dense_results = await dense_search_fn(query_embedding, top_k=top_k, session=session)
        bm25_results = await bm25_search_fn(query, top_k=top_k, session=session)

        _merge_highest_score(dense_by_id, dense_results)
        _merge_highest_score(bm25_by_id, bm25_results)

    return list(dense_by_id.values()), list(bm25_by_id.values())


def _merge_highest_score(
    chunks_by_id: dict[int, RetrievedChunk],
    chunks: list[RetrievedChunk],
) -> None:
    for chunk in chunks:
        existing = chunks_by_id.get(chunk.chunk_id)
        if existing is None or chunk.score > existing.score:
            chunks_by_id[chunk.chunk_id] = chunk
