from app.models.retrieval import RankedChunk, RetrievedChunk


def rrf_fusion(
    dense_results: list[RetrievedChunk],
    bm25_results: list[RetrievedChunk],
    k: int = 60,
    top_k: int = 50,
) -> list[RankedChunk]:
    scores: dict[int, float] = {}
    best_chunks: dict[int, tuple[int, RetrievedChunk]] = {}

    for results in (dense_results, bm25_results):
        for rank, chunk in enumerate(results, start=1):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank)

            best_rank = best_chunks.get(chunk.chunk_id)
            if best_rank is None or rank < best_rank[0]:
                best_chunks[chunk.chunk_id] = (rank, chunk)

    ranked_chunks = [
        RankedChunk(
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            chunk_index=chunk.chunk_index,
            content=chunk.content,
            source_doc=chunk.source_doc,
            section_path=chunk.section_path,
            start_char=chunk.start_char,
            end_char=chunk.end_char,
            rrf_score=scores[chunk_id],
            rerank_score=None,
        )
        for chunk_id, (_, chunk) in best_chunks.items()
    ]

    ranked_chunks.sort(key=lambda chunk: chunk.rrf_score, reverse=True)
    return ranked_chunks[:top_k]
