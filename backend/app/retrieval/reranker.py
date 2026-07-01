"""Reranker with two backends: local (FlagEmbedding) or api (DashScope qwen3-rerank).

Configure via RERANKER_MODE env var:
  - "local": bge-reranker-v2-m3 on-device (GPU recommended, CPU very slow)
  - "api":  DashScope qwen3-rerank cloud API (fast, uses same DASHSCOPE_API_KEY)
"""

import logging
from typing import TYPE_CHECKING, Any

from app.models.retrieval import RankedChunk


if TYPE_CHECKING:
    from FlagEmbedding import FlagReranker  # type: ignore[import-untyped]


logger = logging.getLogger(__name__)
_model_cache: dict[str, Any] = {}


def load_reranker(model_name: str | None = None) -> "FlagReranker | None":
    if model_name is None:
        from app.config import get_settings

        model_name = get_settings().RERANKER_MODEL_PATH

    if model_name in _model_cache:
        return _model_cache[model_name]

    try:
        from FlagEmbedding import FlagReranker

        import torch
        use_fp16 = torch.cuda.is_available()
        model = FlagReranker(model_name, use_fp16=use_fp16)
    except Exception:
        logger.exception("reranker_load_failed", extra={"model_name": model_name})
        return None

    _model_cache[model_name] = model
    return model


def rerank(
    query: str,
    chunks: list[RankedChunk],
    top_k: int = 10,
    timeout_seconds: float = 30.0,
) -> list[RankedChunk]:
    """Rerank chunks by cross-encoder relevance (local model).

    Must be called from a worker thread (e.g. via anyio.to_thread.run_sync)
    because model.compute_score is CPU-bound and blocks the calling thread.
    """
    if top_k <= 0 or not chunks:
        return []

    model = load_reranker()
    if model is None:
        logger.warning("reranker_model_unavailable")
        return _without_rerank_scores(chunks, top_k)

    pairs = [(query, chunk.content) for chunk in chunks]

    try:
        scores = model.compute_score(pairs)
    except Exception:
        logger.warning("reranker_error", exc_info=True)
        return _without_rerank_scores(chunks, top_k)

    try:
        scored_chunks = [
            chunk.model_copy(update={"rerank_score": float(score)})
            for chunk, score in zip(chunks, scores, strict=True)
        ]
    except Exception:
        logger.warning("reranker_error", exc_info=True)
        return _without_rerank_scores(chunks, top_k)

    scored_chunks.sort(key=lambda chunk: chunk.rerank_score or float("-inf"), reverse=True)
    return scored_chunks[:top_k]


async def rerank_api(
    query: str,
    chunks: list[RankedChunk],
    top_k: int = 10,
) -> list[RankedChunk]:
    """Rerank chunks via DashScope qwen3-rerank cloud API.

    Pure async — no thread blocking. Uses the same DASHSCOPE_API_KEY
    already configured for embedding calls.
    """
    if top_k <= 0 or not chunks:
        return []

    from app.config import get_settings

    settings = get_settings()
    documents = [chunk.content for chunk in chunks]

    try:
        import httpx

        # Custom base_urls may lack /reranks; use standard DashScope endpoint
        url = "https://dashscope.aliyuncs.com/compatible-api/v1/reranks"
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                url,
                headers={
                    "Authorization": f"Bearer {settings.DASHSCOPE_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": settings.RERANKER_API_MODEL,
                    "query": query,
                    "documents": documents,
                    "top_n": top_k,
                },
            )
            resp.raise_for_status()
            data = resp.json()
    except Exception:
        logger.warning("reranker_api_error", exc_info=True)
        return _without_rerank_scores(chunks, top_k)

    # Parse response: {"results": [{"index": 0, "relevance_score": 0.93}, ...]}
    results = data.get("results", [])
    indexed_scores: dict[int, float] = {
        r["index"]: r["relevance_score"] for r in results
    }

    scored_chunks = []
    for i, chunk in enumerate(chunks):
        score = indexed_scores.get(i)
        scored_chunks.append(
            chunk.model_copy(update={"rerank_score": score})
        )

    scored_chunks.sort(
        key=lambda c: c.rerank_score if c.rerank_score is not None else float("-inf"),
        reverse=True,
    )
    return scored_chunks[:top_k]


async def do_rerank(
    query: str,
    chunks: list[RankedChunk],
    top_k: int = 10,
    timeout_seconds: float = 30.0,
) -> list[RankedChunk]:
    """Dispatch rerank call based on RERANKER_MODE config.

    - "api":  async cloud call (fast, no GPU needed)
    - "local": synchronous on-device call (runs in thread pool)
    """
    from app.config import get_settings

    mode = get_settings().RERANKER_MODE

    if mode == "api":
        return await rerank_api(query, chunks, top_k)

    # local mode — run in thread pool to avoid blocking event loop
    import anyio

    return await anyio.to_thread.run_sync(
        rerank, query, chunks, top_k, timeout_seconds,
    )


def _without_rerank_scores(chunks: list[RankedChunk], top_k: int) -> list[RankedChunk]:
    return [chunk.model_copy(update={"rerank_score": None}) for chunk in chunks[:top_k]]
