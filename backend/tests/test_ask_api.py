from __future__ import annotations

from types import SimpleNamespace

from app.api import ask as ask_api
from app.config import Settings
from app.generation.generator import AnswerWithCitations
from app.ingestion import db as ingestion_db
from app.main import app
from app.models.retrieval import Citation, RankedChunk
from fastapi.testclient import TestClient


def _settings() -> Settings:
    return Settings(
        DEEPSEEK_API_KEY="12345678",
        DEEPSEEK_BASE_URL="http://nuc8.lan:8088/ds/oai/v1",
        DEEPSEEK_MODEL="deepseek-v4-flash",
        DATABASE_URL="postgresql+asyncpg://rag:devpassword@localhost:5433/rag_qa",
        DASHSCOPE_API_KEY="sk-ws-H.RXMLPIM.vGPu.MEYCIQCS2f5r7T7_mrG6p5ETULgsVTSXFPpmpkDuliYUIAoGlgIhAKmWgP4f9FksPK09bY27iZdIP_z4RfK_IzouyRWRG-j8",
        DASHSCOPE_BASE_URL="https://llm-v2478mycck5zrbwv.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
        EMBEDDING_MODEL="text-embedding-v4",
        EMBEDDING_DIMENSIONS=1024,
        RERANKER_MODEL_PATH="/tmp/bge-reranker-cache/BAAI/bge-reranker-v2-m3",
    )


def _client() -> TestClient:
    async def override_get_session():
        yield SimpleNamespace()

    app.dependency_overrides[ingestion_db.get_session] = override_get_session
    return TestClient(app)


def _ranked_chunk(chunk_id: int, source_doc: str, score: float) -> RankedChunk:
    return RankedChunk(
        chunk_id=chunk_id,
        chunk_index=0,
        content=f"content-{chunk_id}",
        source_doc=source_doc,
        rrf_score=score,
    )


def _citation(chunk_id: int, source_doc: str) -> Citation:
    return Citation(chunk_id=chunk_id, source_doc=source_doc)


def test_ask_basic(monkeypatch) -> None:
    monkeypatch.setattr(ask_api, "get_settings", _settings)

    async def fake_expand(chunks, session, settings):
        return chunks

    async def fake_embed_question(question: str, settings: Settings) -> list[float] | None:
        del question, settings
        return [0.1] * 1024

    async def fake_retrieve_chunks(
        question: str,
        query_embedding: list[float] | None,
        session: object,
        settings: object = None,
    ) -> tuple[list, list]:
        del question, query_embedding, session, settings
        return [], []

    def fake_rrf_fusion(dense_results: list, bm25_results: list, k: int, top_k: int) -> list[RankedChunk]:
        del dense_results, bm25_results, k, top_k
        return [_ranked_chunk(1, "doc-1", 0.9)]

    async def fake_do_rerank(
        query: str,
        chunks: list[RankedChunk],
        top_k: int = 10,
        timeout_seconds: float = 15.0,
    ) -> list[RankedChunk]:
        del query, top_k, timeout_seconds
        return chunks

    async def fake_generate_answer(
        question: str,
        context: str,
        citations: list[Citation],
        settings: Settings,
    ) -> AnswerWithCitations:
        del question, context, settings
        return AnswerWithCitations(
            answer="basic answer",
            citations=citations,
            retrieval_methods=[],
            chunk_count=len(citations),
        )

    monkeypatch.setattr(ask_api, "_embed_question", fake_embed_question)
    monkeypatch.setattr(ask_api, "_retrieve_chunks", fake_retrieve_chunks)
    monkeypatch.setattr(ask_api, "rrf_fusion", fake_rrf_fusion)
    monkeypatch.setattr(ask_api, "do_rerank", fake_do_rerank)
    monkeypatch.setattr(ask_api, "_generate_answer", fake_generate_answer)
    monkeypatch.setattr(ask_api, "expand_to_parent_chunks", fake_expand)

    with _client() as client:
        response = client.post("/ask", json={"question": "BGP 路由优选原则是什么？"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "basic answer"
    assert body["citations"]
    assert body["metadata"]["processing_time_ms"] > 0
    assert body["metadata"]["chunk_count"] > 0
    assert "bm25" in body["metadata"]["retrieval_methods"]


def test_ask_no_results(monkeypatch) -> None:
    monkeypatch.setattr(ask_api, "get_settings", _settings)

    async def fake_expand(chunks, session, settings):
        return chunks

    async def fake_embed_question(question: str, settings: Settings) -> list[float] | None:
        del question, settings
        return None

    async def fake_retrieve_chunks(
        question: str,
        query_embedding: list[float] | None,
        session: object,
        settings: object = None,
    ) -> tuple[list, list]:
        del question, query_embedding, session, settings
        return [], []

    async def fake_do_rerank(
        query: str,
        chunks: list[RankedChunk],
        top_k: int = 10,
        timeout_seconds: float = 15.0,
    ) -> list[RankedChunk]:
        del query, top_k, timeout_seconds
        return [chunk.model_copy(update={"rerank_score": None}) for chunk in chunks]

    monkeypatch.setattr(ask_api, "_embed_question", fake_embed_question)
    monkeypatch.setattr(ask_api, "_retrieve_chunks", fake_retrieve_chunks)
    monkeypatch.setattr(ask_api, "do_rerank", fake_do_rerank)
    monkeypatch.setattr(ask_api, "expand_to_parent_chunks", fake_expand)

    with _client() as client:
        response = client.post("/ask", json={"question": "xyzzy_nonexistent_12345 量子计算原理"})

    assert response.status_code == 200
    body = response.json()
    assert any(
        phrase in body["answer"]
        for phrase in ("未找到相关信息", "无法回答", "未找到")
    )
    assert body["metadata"]["processing_time_ms"] > 0


def test_ask_degradation_embedding(monkeypatch) -> None:
    monkeypatch.setattr(ask_api, "get_settings", _settings)

    async def fake_expand(chunks, session, settings):
        return chunks

    async def fail_embeddings(_: list[str], __: Settings) -> list[list[float]]:
        raise RuntimeError("embedding unavailable")

    def fake_generate_answer(
        question: str,
        context: str,
        citations: list[Citation],
        settings: Settings,
    ) -> AnswerWithCitations:
        assert question
        assert context
        assert settings.DEEPSEEK_MODEL == "deepseek-v4-flash"
        return AnswerWithCitations(
            answer="BM25 fallback answer [ref_1]",
            citations=citations[:1],
            retrieval_methods=[],
            chunk_count=len(citations),
        )

    monkeypatch.setattr(ask_api, "generate_embeddings", fail_embeddings)
    monkeypatch.setattr(ask_api, "generate_answer", fake_generate_answer)

    async def fake_retrieve_chunks(
        question: str,
        query_embedding: list[float] | None,
        session: object,
        settings: object = None,
    ) -> tuple[list, list]:
        del question, query_embedding, session, settings
        return [], [_ranked_chunk(1, "doc-1", 0.8)]

    def fake_rrf_fusion(dense_results: list, bm25_results: list, k: int, top_k: int) -> list[RankedChunk]:
        del dense_results, bm25_results, k, top_k
        return [_ranked_chunk(1, "doc-1", 0.8)]

    monkeypatch.setattr(ask_api, "_retrieve_chunks", fake_retrieve_chunks)
    monkeypatch.setattr(ask_api, "rrf_fusion", fake_rrf_fusion)

    async def fake_do_rerank(
        query: str,
        chunks: list[RankedChunk],
        top_k: int = 10,
        timeout_seconds: float = 15.0,
    ) -> list[RankedChunk]:
        del query, top_k, timeout_seconds
        return [chunk.model_copy(update={"rerank_score": None}) for chunk in chunks]

    monkeypatch.setattr(ask_api, "do_rerank", fake_do_rerank)
    monkeypatch.setattr(ask_api, "expand_to_parent_chunks", fake_expand)

    with _client() as client:
        response = client.post("/ask", json={"question": "OSPF 邻居状态有哪些？"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "BM25 fallback answer [ref_1]"
    assert body["metadata"]["retrieval_methods"] == ["bm25"]
    assert body["metadata"]["chunk_count"] > 0


def test_ask_degradation_reranker(monkeypatch) -> None:
    monkeypatch.setattr(ask_api, "get_settings", _settings)

    async def fake_expand(chunks, session, settings):
        return chunks

    async def fake_embed_question(question: str, settings: Settings) -> list[float] | None:
        del question, settings
        return [0.1] * 1024

    async def fake_retrieve_chunks(
        question: str,
        query_embedding: list[float] | None,
        session: object,
        settings: object = None,
    ) -> tuple[list, list]:
        del question, query_embedding, session, settings
        return [_ranked_chunk(1, "doc-1", 0.7)], [_ranked_chunk(1, "doc-1", 0.6)]

    def fake_rrf_fusion(dense_results: list, bm25_results: list, k: int, top_k: int) -> list[RankedChunk]:
        del dense_results, bm25_results, k, top_k
        return [_ranked_chunk(1, "doc-1", 0.7)]

    async def fake_do_rerank(
        query: str,
        chunks: list[RankedChunk],
        top_k: int = 10,
        timeout_seconds: float = 15.0,
    ) -> list[RankedChunk]:
        assert query
        assert timeout_seconds == 30.0
        return [chunk.model_copy(update={"rerank_score": None}) for chunk in chunks[:top_k]]

    def fake_generate_answer(
        question: str,
        context: str,
        citations: list[Citation],
        settings: Settings,
    ) -> AnswerWithCitations:
        assert question
        assert context
        assert settings.DEEPSEEK_MODEL == "deepseek-v4-flash"
        return AnswerWithCitations(
            answer="RRF fallback answer [ref_1]",
            citations=citations[:1],
            retrieval_methods=[],
            chunk_count=len(citations),
        )

    monkeypatch.setattr(ask_api, "generate_answer", fake_generate_answer)
    monkeypatch.setattr(ask_api, "_embed_question", fake_embed_question)
    monkeypatch.setattr(ask_api, "_retrieve_chunks", fake_retrieve_chunks)
    monkeypatch.setattr(ask_api, "rrf_fusion", fake_rrf_fusion)
    monkeypatch.setattr(ask_api, "do_rerank", fake_do_rerank)
    monkeypatch.setattr(ask_api, "expand_to_parent_chunks", fake_expand)

    with _client() as client:
        response = client.post("/ask", json={"question": "BGP 路由反射器的作用是什么？"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "RRF fallback answer [ref_1]"
    assert "dense" in body["metadata"]["retrieval_methods"]
    assert "bm25" in body["metadata"]["retrieval_methods"]
    assert "reranker" not in body["metadata"]["retrieval_methods"]


def test_ask_streaming_returns_sse(monkeypatch) -> None:
    monkeypatch.setattr(ask_api, "get_settings", _settings)

    async def fake_embed_question(question: str, settings: Settings) -> list[float] | None:
        del question, settings
        return [0.1] * 1024

    async def fake_retrieve_chunks(
        question: str,
        query_embedding: list[float] | None,
        session: object,
        settings: object = None,
    ) -> tuple[list, list]:
        del question, query_embedding, session, settings
        return [], []

    monkeypatch.setattr(ask_api, "_embed_question", fake_embed_question)
    monkeypatch.setattr(ask_api, "_retrieve_chunks", fake_retrieve_chunks)

    with _client() as client:
        response = client.post(
            "/ask",
            json={"question": "BGP 邻居为何无法建立", "stream": True},
        )

    assert response.status_code == 200
    assert "text/event-stream" in response.headers.get("content-type", "")
