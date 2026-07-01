from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.retrieval import RetrievedChunk


async def dense_search(
    query_embedding: list[float],
    top_k: int = 50,
    *,
    session: AsyncSession,
) -> list[RetrievedChunk]:
    if len(query_embedding) != 1024:
        raise ValueError("query_embedding must be a 1024-dimensional vector")
    if top_k <= 0:
        return []
    if not any(query_embedding):
        return []

    result = await session.execute(
        text(
            """
            SELECT
                c.id,
                c.content,
                c.chunk_index,
                c.section_path,
                c.start_char,
                c.end_char,
                c.document_id,
                d.filename AS source_doc,
                1 - (e.embedding <=> (:qvec)::vector) AS similarity
            FROM chunks c
            JOIN chunk_embeddings e ON e.chunk_id = c.id
            JOIN documents d ON d.id = c.document_id
            WHERE c.chunk_role = 'leaf'
            ORDER BY e.embedding <=> (:qvec)::vector
            LIMIT :top_k
            """
        ),
        {"qvec": str(query_embedding), "top_k": top_k},
    )

    return [
        RetrievedChunk(
            chunk_id=row.id,
            document_id=row.document_id,
            chunk_index=row.chunk_index,
            content=row.content,
            source_doc=row.source_doc,
            section_path=row.section_path,
            start_char=row.start_char,
            end_char=row.end_char,
            score=float(row.similarity),
            retrieval_method="dense",
        )
        for row in result.all()
    ]
