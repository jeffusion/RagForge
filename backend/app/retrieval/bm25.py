from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.retrieval import RetrievedChunk


async def bm25_search(
    query_text: str,
    top_k: int = 50,
    *,
    session: AsyncSession,
) -> list[RetrievedChunk]:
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
                pdb.score(c.id) AS bm25_score
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE c.content ||| :query_text
              AND c.chunk_role = 'leaf'
            ORDER BY pdb.score(c.id) DESC
            LIMIT :top_k
            """
        ),
        {"query_text": query_text, "top_k": top_k},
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
            score=float(row.bm25_score),
            retrieval_method="bm25",
        )
        for row in result.mappings().all()
    ]
