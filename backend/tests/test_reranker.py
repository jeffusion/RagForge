from concurrent.futures import TimeoutError
from unittest.mock import Mock

from app.models.retrieval import RankedChunk
from app.retrieval import reranker


def make_chunk(chunk_id: int, rrf_score: float | None = None) -> RankedChunk:
    return RankedChunk(
        chunk_id=chunk_id,
        chunk_index=chunk_id,
        content=f"chunk {chunk_id}",
        source_doc=f"doc-{chunk_id}.md",
        section_path=f"section/{chunk_id}",
        start_char=chunk_id * 10,
        end_char=chunk_id * 10 + 5,
        rrf_score=rrf_score if rrf_score is not None else 1.0 / chunk_id,
        rerank_score=None,
    )


def test_rerank_improves_ranking(monkeypatch):
    chunks = [make_chunk(chunk_id) for chunk_id in range(1, 6)]
    model = Mock()
    model.compute_score.return_value = [0.1, 0.2, 0.95, 0.4, 0.3]
    monkeypatch.setattr(reranker, "load_reranker", lambda: model)

    reranked = reranker.rerank("query", chunks, top_k=5)

    assert [chunk.chunk_id for chunk in reranked] == [3, 4, 5, 2, 1]
    assert reranked[0].rerank_score == 0.95
    model.compute_score.assert_called_once_with(
        [("query", chunk.content) for chunk in chunks]
    )


def test_degradation_compute_error(monkeypatch, caplog):
    chunks = [make_chunk(chunk_id) for chunk_id in range(1, 6)]
    model = Mock()
    model.compute_score.side_effect = RuntimeError("inference failed")
    monkeypatch.setattr(reranker, "load_reranker", lambda: model)

    returned = reranker.rerank("query", chunks, top_k=3, timeout_seconds=0.01)

    assert [chunk.chunk_id for chunk in returned] == [1, 2, 3]
    assert all(chunk.rerank_score is None for chunk in returned)
    assert "reranker_error" in caplog.text


def test_model_load_failure(monkeypatch):
    chunks = [make_chunk(chunk_id) for chunk_id in range(1, 6)]
    monkeypatch.setattr(reranker, "load_reranker", lambda: None)

    returned = reranker.rerank("query", chunks, top_k=2)

    assert [chunk.chunk_id for chunk in returned] == [1, 2]
    assert all(chunk.rerank_score is None for chunk in returned)


def test_top_k(monkeypatch):
    chunks = [make_chunk(chunk_id) for chunk_id in range(1, 21)]
    model = Mock()
    model.compute_score.return_value = [float(chunk_id) for chunk_id in range(1, 21)]
    monkeypatch.setattr(reranker, "load_reranker", lambda: model)

    returned = reranker.rerank("query", chunks, top_k=5)

    assert len(returned) == 5
    assert [chunk.chunk_id for chunk in returned] == [20, 19, 18, 17, 16]
