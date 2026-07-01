from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from app.config import Settings
from app.retrieval.query_rewriter import rewrite_query


def _settings() -> Settings:
    return Settings(
        DATABASE_URL="postgresql://test:test@localhost:5432/test",
        DASHSCOPE_API_KEY="test-dashscope-key",
        DEEPSEEK_API_KEY="test-deepseek-key",
        DEEPSEEK_BASE_URL="https://api.deepseek.com",
        DEEPSEEK_MODEL="deepseek-v4-flash",
    )


def _mock_client(content: str):
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )
    completions = SimpleNamespace(create=AsyncMock(return_value=response))
    chat = SimpleNamespace(completions=completions)
    return SimpleNamespace(chat=chat, close=AsyncMock())


@pytest.mark.asyncio
async def test_rewrite_count():
    client = _mock_client(
        "How to troubleshoot OSPF neighbor adjacency failures?\n"
        "What causes OSPF peers to stay down?"
    )

    with patch("app.retrieval.query_rewriter.openai.AsyncOpenAI", return_value=client):
        rewrites = await rewrite_query("Why is my OSPF neighbor down?", settings=_settings())

    assert len(rewrites) == 3


@pytest.mark.asyncio
async def test_rewrite_preserves_original():
    question = "Why is my BGP route not advertised?"
    client = _mock_client(
        "Why is the BGP prefix missing from updates?\n"
        "What prevents BGP from announcing this route?"
    )

    with patch("app.retrieval.query_rewriter.openai.AsyncOpenAI", return_value=client):
        rewrites = await rewrite_query(question, settings=_settings())

    assert rewrites[0] == question


@pytest.mark.asyncio
async def test_rewrite_degradation():
    completions = SimpleNamespace(create=AsyncMock(side_effect=RuntimeError("LLM unavailable")))
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=completions),
        close=AsyncMock(),
    )
    question = "How do I diagnose packet loss on an interface?"

    with patch("app.retrieval.query_rewriter.openai.AsyncOpenAI", return_value=client):
        rewrites = await rewrite_query(question, settings=_settings())

    assert rewrites == [question]


@pytest.mark.asyncio
async def test_rewrite_variant_quality():
    client = _mock_client(
        "How can I verify interface congestion and drops?\n"
        "What counters indicate network packet loss on a port?\n"
        ""
    )

    with patch("app.retrieval.query_rewriter.openai.AsyncOpenAI", return_value=client):
        rewrites = await rewrite_query(
            "Why are packets dropping on this network interface?",
            settings=_settings(),
        )

    assert all(rewrite.strip() for rewrite in rewrites)
