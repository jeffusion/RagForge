import asyncio
from uuid import UUID, uuid4

import asyncpg
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.api import ask
from app.generation.generator import AnswerWithCitations
from app.ingestion import db as ingestion_db
from app.main import app


DATABASE_URL = "postgresql+asyncpg://rag:devpassword@localhost:5433/rag_qa"


def _async_database_url(database_url: str) -> str:
    if database_url.startswith("postgresql+asyncpg://"):
        return database_url
    if database_url.startswith("postgresql://"):
        return database_url.replace("postgresql://", "postgresql+asyncpg://", 1)
    return database_url


@pytest.fixture
def created_conversation_ids(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DATABASE_URL", DATABASE_URL)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")

    async def verify_connection() -> None:
        connection = await asyncpg.connect(DATABASE_URL.replace("+asyncpg", ""))
        try:
            await connection.execute("SELECT 1")
        finally:
            await connection.close()

    try:
        asyncio.run(verify_connection())
    except (OSError, asyncpg.PostgresError) as exc:
        pytest.skip(f"database not available: {exc}")

    conversation_ids: list[UUID] = []
    yield conversation_ids

    async def cleanup() -> None:
        connection = await asyncpg.connect(DATABASE_URL.replace("+asyncpg", ""))
        try:
            for conversation_id in conversation_ids:
                await connection.execute(
                    "DELETE FROM messages WHERE conversation_id = $1",
                    conversation_id,
                )
                await connection.execute(
                    "DELETE FROM conversations WHERE id = $1",
                    conversation_id,
                )
        finally:
            await connection.close()

    asyncio.run(cleanup())


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    async def fake_generate_answer(
        question: str,
        context: str,
        citations: list,
        settings: object,
    ) -> AnswerWithCitations:
        del context
        del citations
        del settings
        return AnswerWithCitations(
            answer=f"answer:{question}",
            citations=[],
            retrieval_methods=[],
            chunk_count=0,
        )

    monkeypatch.setattr(ask, "_generate_answer", fake_generate_answer)

    async def override_get_session():
        engine = create_async_engine(_async_database_url(DATABASE_URL))
        session_factory = async_sessionmaker(engine, expire_on_commit=False)
        async with session_factory() as session:
            yield session
        await engine.dispose()

    app.dependency_overrides[ingestion_db.get_session] = override_get_session
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_list_conversations(
    client: TestClient,
    created_conversation_ids: list[UUID],
) -> None:
    del created_conversation_ids
    response = client.get("/conversations")

    assert response.status_code == 200
    assert isinstance(response.json(), list)


def test_create_conversation(client: TestClient, created_conversation_ids: list[UUID]) -> None:
    response = client.post("/conversations", json={"title": "My convo"})

    assert response.status_code == 200
    body = response.json()
    created_conversation_ids.append(UUID(body["id"]))
    assert body["title"] == "My convo"
    assert body["created_at"]
    assert body["updated_at"]


def test_rename_conversation(client: TestClient, created_conversation_ids: list[UUID]) -> None:
    create_response = client.post("/conversations", json={"title": "Old title"})
    conversation_id = UUID(create_response.json()["id"])
    created_conversation_ids.append(conversation_id)

    response = client.patch(f"/conversations/{conversation_id}", json={"title": "New title"})

    assert response.status_code == 200
    body = response.json()
    assert body["id"] == str(conversation_id)
    assert body["title"] == "New title"


def test_delete_conversation(client: TestClient, created_conversation_ids: list[UUID]) -> None:
    create_response = client.post("/conversations", json={"title": "Delete me"})
    conversation_id = UUID(create_response.json()["id"])
    created_conversation_ids.append(conversation_id)

    response = client.delete(f"/conversations/{conversation_id}")

    assert response.status_code == 200
    assert response.json() == {"ok": True}


def test_search_conversations(client: TestClient, created_conversation_ids: list[UUID]) -> None:
    first = client.post("/conversations", json={"title": "Alpha topic"})
    second = client.post("/conversations", json={"title": "Beta topic"})
    first_id = UUID(first.json()["id"])
    second_id = UUID(second.json()["id"])
    created_conversation_ids.extend([first_id, second_id])

    response = client.get("/conversations", params={"q": "Alpha"})

    assert response.status_code == 200
    conversations = response.json()
    assert [item["id"] for item in conversations] == [str(first_id)]


def test_create_and_list(
    client: TestClient,
    created_conversation_ids: list[UUID],
) -> None:
    conversation_id = uuid4()
    created_conversation_ids.append(conversation_id)

    ask_response = client.post(
        "/ask",
        json={"question": "first question", "conversation_id": str(conversation_id)},
    )
    list_response = client.get("/conversations")

    assert ask_response.status_code == 200
    assert list_response.status_code == 200
    conversations = list_response.json()
    created = next(item for item in conversations if item["id"] == str(conversation_id))
    assert created["title"] == "first question"


def test_message_history(
    client: TestClient,
    created_conversation_ids: list[UUID],
) -> None:
    conversation_id = uuid4()
    created_conversation_ids.append(conversation_id)

    first_response = client.post(
        "/ask",
        json={"question": "first turn", "conversation_id": str(conversation_id)},
    )
    second_response = client.post(
        "/ask",
        json={"question": "second turn", "conversation_id": str(conversation_id)},
    )
    history_response = client.get(f"/conversations/{conversation_id}/messages")

    assert first_response.status_code == 200
    assert second_response.status_code == 200
    assert history_response.status_code == 200
    messages = history_response.json()
    assert len(messages) == 4
    assert [message["role"] for message in messages] == ["user", "assistant", "user", "assistant"]
    assert messages[0]["content"] == "first turn"
    assert messages[1]["content"] == "answer:first turn"
    assert messages[2]["content"] == "second turn"
    assert messages[3]["content"] == "answer:second turn"
