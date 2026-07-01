import pytest

from app.models.retrieval import RetrievedChunk
from app.retrieval.fusion import rrf_fusion


def make_chunk(
    chunk_id: int,
    retrieval_method: str,
    score: float = 1.0,
    content: str | None = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        chunk_index=chunk_id,
        content=content or f"chunk {chunk_id} from {retrieval_method}",
        source_doc=f"doc-{chunk_id}.md",
        section_path=f"section/{chunk_id}",
        start_char=chunk_id * 10,
        end_char=chunk_id * 10 + 5,
        score=score,
        retrieval_method=retrieval_method,
    )


def test_fusion_coverage():
    dense_results = [make_chunk(1, "dense"), make_chunk(2, "dense")]
    bm25_results = [make_chunk(2, "bm25"), make_chunk(3, "bm25")]

    fused = rrf_fusion(dense_results, bm25_results)

    assert {chunk.chunk_id for chunk in fused} == {1, 2, 3}
    assert fused[0].chunk_id == 2


def test_vs_single_path():
    dense_results = [make_chunk(chunk_id, "dense") for chunk_id in range(1, 11)]
    bm25_results = [make_chunk(chunk_id, "bm25") for chunk_id in range(11, 21)]
    relevant_chunk_ids = {1, 2, 3, 11, 12, 13}

    fused = rrf_fusion(dense_results, bm25_results, top_k=10)

    fusion_hits = sum(chunk.chunk_id in relevant_chunk_ids for chunk in fused[:10])
    dense_only_hits = sum(chunk.chunk_id in relevant_chunk_ids for chunk in dense_results[:10])
    bm25_only_hits = sum(chunk.chunk_id in relevant_chunk_ids for chunk in bm25_results[:10])

    assert fusion_hits > max(dense_only_hits, bm25_only_hits)


def test_rrf_score_calculation():
    dense_results = [make_chunk(10, "dense")]
    bm25_results = [make_chunk(20, "bm25"), make_chunk(30, "bm25"), make_chunk(10, "bm25")]

    fused = rrf_fusion(dense_results, bm25_results)
    chunk = next(chunk for chunk in fused if chunk.chunk_id == 10)

    assert chunk.rrf_score == pytest.approx(1 / (60 + 1) + 1 / (60 + 3))


def test_dedup():
    dense_results = [make_chunk(1, "dense", content="dense metadata")]
    bm25_results = [make_chunk(1, "bm25", content="bm25 metadata")]

    fused = rrf_fusion(dense_results, bm25_results)

    assert [chunk.chunk_id for chunk in fused] == [1]
    assert fused[0].content == "dense metadata"
    assert fused[0].rrf_score == pytest.approx(2 * (1 / (60 + 1)))
    assert fused[0].rerank_score is None


def test_top_k():
    dense_results = [make_chunk(chunk_id, "dense") for chunk_id in range(1, 101)]
    bm25_results = [make_chunk(chunk_id, "bm25") for chunk_id in range(101, 201)]

    fused = rrf_fusion(dense_results, bm25_results, top_k=10)

    assert len(fused) == 10
