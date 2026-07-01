from openai import APIError, AsyncOpenAI, OpenAIError

from app.config import Settings
from app.models.document import Chunk, EmbeddedChunk


BATCH_SIZE = 10


class EmbeddingError(RuntimeError):
    pass


async def generate_embeddings(texts: list[str], settings: Settings) -> list[list[float]]:
    if not texts:
        return []

    client = AsyncOpenAI(
        api_key=settings.DASHSCOPE_API_KEY,
        base_url=settings.DASHSCOPE_BASE_URL,
    )
    embeddings: list[list[float]] = []

    try:
        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start : start + BATCH_SIZE]
            response = await client.embeddings.create(
                model=settings.EMBEDDING_MODEL,
                input=batch,
                dimensions=settings.EMBEDDING_DIMENSIONS,
            )
            embeddings.extend([item.embedding for item in response.data])
    except (APIError, OpenAIError) as exc:
        raise EmbeddingError(f"Embedding API request failed: {exc}") from exc
    except Exception as exc:
        raise EmbeddingError(f"Unexpected embedding generation failure: {exc}") from exc
    finally:
        await client.close()

    return embeddings


async def embed_chunks(chunks: list[Chunk], settings: Settings) -> list[EmbeddedChunk]:
    embeddings = await generate_embeddings([chunk.content for chunk in chunks], settings)
    if len(embeddings) != len(chunks):
        raise EmbeddingError(
            f"Embedding API returned {len(embeddings)} vectors for {len(chunks)} chunks"
        )

    return [
        EmbeddedChunk(
            chunk_id=getattr(chunk, "id", chunk.document_id),
            embedding=embedding,
            model_name=settings.EMBEDDING_MODEL,
        )
        for chunk, embedding in zip(chunks, embeddings)
    ]
