from __future__ import annotations

from collections.abc import AsyncGenerator
from dataclasses import dataclass
from json import dumps as json_dumps
from re import findall
from time import sleep
from typing import Final

import httpx
from openai import APIError, APITimeoutError, AsyncOpenAI, OpenAI

from app.config import Settings, get_settings
from app.models.retrieval import Citation


SYSTEM_PROMPT: Final[str] = """You are a network operations knowledge assistant. Answer the user's question based ONLY on the provided reference context.

Rules:
- Every factual claim must be tagged with [ref_N] referencing the source context block
- If the context does not contain enough information, respond: "根据现有知识库内容，无法回答该问题"
- Be concise and accurate. Use technical terms appropriately.
- Do NOT hallucinate or add information not present in the context
- Answer in the same language as the question (Chinese question → Chinese answer)
"""

_REFERENCE_PATTERN: Final[str] = r"\[ref_(\d+)\]"
_BACKOFF_SECONDS: Final[tuple[int, int, int]] = (1, 2, 4)


@dataclass(frozen=True, slots=True)
class AnswerWithCitations:
    answer: str
    citations: list[Citation]
    retrieval_methods: list[str]
    chunk_count: int


@dataclass(frozen=True, slots=True)
class GenerationError(Exception):
    message: str

    def __str__(self) -> str:
        return self.message


@dataclass(frozen=True, slots=True)
class GenerationTimeoutError(Exception):
    message: str = "LLM generation request timed out"

    def __str__(self) -> str:
        return self.message


def generate_answer(
    question: str,
    context: str,
    citations: list[Citation],
    settings: Settings | None = None,
) -> AnswerWithCitations:
    active_settings = settings if settings is not None else get_settings()
    normalized_context = context.strip()
    if not normalized_context:
        return AnswerWithCitations(
            answer="未找到相关信息",
            citations=[],
            retrieval_methods=[],
            chunk_count=0,
        )

    client = OpenAI(
        base_url=active_settings.DEEPSEEK_BASE_URL,
        api_key=active_settings.DEEPSEEK_API_KEY,
    )
    try:
        answer = _request_answer(client, question, normalized_context, active_settings)
    finally:
        client.close()

    referenced_citations = _select_citations(answer, citations)
    return AnswerWithCitations(
        answer=answer,
        citations=referenced_citations,
        retrieval_methods=[],
        chunk_count=len(citations),
    )


def _request_answer(
    client: OpenAI,
    question: str,
    context: str,
    settings: Settings,
) -> str:
    last_error: APIError | None = None
    for attempt, backoff_seconds in enumerate(_BACKOFF_SECONDS, start=1):
        try:
            response = client.chat.completions.create(
                model=settings.DEEPSEEK_MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": f"Reference Context:\n{context}\n\nQuestion: {question}",
                    },
                ],
                temperature=0.1,
                max_tokens=2048,
            )
            content = response.choices[0].message.content
            if content is None or not content.strip():
                raise GenerationError("LLM returned an empty answer")
            return content.strip()
        except (httpx.TimeoutException, APITimeoutError) as exc:
            raise GenerationTimeoutError() from exc
        except APIError as exc:
            last_error = exc
            if attempt == len(_BACKOFF_SECONDS):
                break
            sleep(backoff_seconds)
    if last_error is not None:
        raise GenerationError(f"LLM generation failed after retries: {last_error}") from last_error
    raise GenerationError("LLM generation failed for an unknown reason")


def _select_citations(answer: str, citations: list[Citation]) -> list[Citation]:
    valid_citations = {index: citation for index, citation in enumerate(citations, start=1)}
    referenced_indexes: list[int] = []
    for ref_number_text in findall(_REFERENCE_PATTERN, answer):
        ref_number = int(ref_number_text)
        if ref_number not in valid_citations:
            raise GenerationError(f"LLM returned invalid citation [ref_{ref_number}]")
        if ref_number not in referenced_indexes:
            referenced_indexes.append(ref_number)
    return [valid_citations[index] for index in referenced_indexes]


async def generate_answer_stream(
    question: str,
    context: str,
    citations: list[Citation],
    retrieval_methods: list[str],
    settings: Settings | None = None,
) -> AsyncGenerator[str, None]:
    """Yield SSE events: content deltas, then metadata+citations, then [DONE]."""
    active_settings = settings if settings is not None else get_settings()
    normalized_context = context.strip()
    if not normalized_context:
        yield f"data: {json_dumps({'event': 'content', 'text': '未找到相关信息'})}\n\n"
        yield "data: [DONE]\n\n"
        return

    client = AsyncOpenAI(
        base_url=active_settings.DEEPSEEK_BASE_URL,
        api_key=active_settings.DEEPSEEK_API_KEY,
    )
    full_answer = ""
    try:
        for attempt, backoff_seconds in enumerate(_BACKOFF_SECONDS, start=1):
            try:
                stream = await client.chat.completions.create(
                    model=active_settings.DEEPSEEK_MODEL,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": f"Reference Context:\n{normalized_context}\n\nQuestion: {question}",
                        },
                    ],
                    temperature=0.1,
                    max_tokens=2048,
                    stream=True,
                )
                async for chunk in stream:
                    delta = chunk.choices[0].delta
                    if delta.content:
                        full_answer += delta.content
                        yield f"data: {json_dumps({'event': 'content', 'text': delta.content})}\n\n"
                break
            except (httpx.TimeoutException, APITimeoutError) as exc:
                raise GenerationTimeoutError() from exc
            except APIError as exc:
                if attempt == len(_BACKOFF_SECONDS):
                    raise GenerationError(f"LLM generation failed after retries: {exc}") from exc
                import asyncio
                await asyncio.sleep(backoff_seconds)
    finally:
        await client.close()

    referenced_citations = _select_citations(full_answer, citations)
    yield f"data: {json_dumps({'event': 'citations', 'citations': [_citation_to_dict(c) for c in referenced_citations]})}\n\n"
    yield "data: [DONE]\n\n"


def _citation_to_dict(citation: Citation) -> dict:
    return {
        "chunk_id": citation.chunk_id,
        "source_doc": citation.source_doc,
        "section_path": citation.section_path,
        "chunk_index": citation.chunk_index,
        "display_label": citation.display_label,
        "heading": citation.heading,
        "start_char": citation.start_char,
        "end_char": citation.end_char,
        "document_id": citation.document_id,
        "content_preview": citation.content_preview,
        "score": citation.score,
    }
