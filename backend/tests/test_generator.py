import re

from app.config import Settings
from app.generation.generator import generate_answer
from app.models.retrieval import Citation


def _settings() -> Settings:
    return Settings(
        DEEPSEEK_API_KEY="12345678",
        DEEPSEEK_BASE_URL="http://nuc8.lan:8088/ds/oai/v1",
        DEEPSEEK_MODEL="deepseek-v4-flash",
        DATABASE_URL="postgresql+asyncpg://rag:devpassword@localhost:5433/rag_qa",
        DASHSCOPE_API_KEY="placeholder",
        RERANKER_MODEL_PATH="placeholder",
    )


def _bgp_context() -> tuple[str, list[Citation]]:
    context = (
        "[ref_1] frr-bgp.md [§11-§12]\n"
        "A route reflector can advertise routes learned from one IBGP client to other IBGP clients. "
        "Clients do not need a full mesh when they peer with the route reflector.\n\n"
        "[ref_2] rfc4271-bgp4.txt [§78]\n"
        "BGP speakers select and advertise routes according to routing policy. Route reflection is used "
        "to reduce the number of IBGP sessions in large autonomous systems."
    )
    citations = [
        Citation(
            chunk_id=101,
            source_doc="frr-bgp.md",
            chunk_index=11,
            display_label="[frr-bgp.md § 11]",
        ),
        Citation(
            chunk_id=102,
            source_doc="rfc4271-bgp4.txt",
            chunk_index=78,
            display_label="[rfc4271-bgp4.txt § 78]",
        ),
    ]
    return context, citations


def test_generate_with_context() -> None:
    context, citations = _bgp_context()

    result = generate_answer(
        question="BGP route reflector 的作用是什么？",
        context=context,
        citations=citations,
        settings=_settings(),
    )

    assert result.answer.strip()
    assert re.search(r"\[ref_\d+\]", result.answer) is not None
    assert result.citations
    assert result.chunk_count == len(citations)


def test_generate_no_context() -> None:
    result = generate_answer(
        question="BGP route reflector 的作用是什么？",
        context="",
        citations=[],
        settings=_settings(),
    )

    assert "未找到相关信息" in result.answer
    assert result.citations == []
    assert result.chunk_count == 0


def test_citation_format() -> None:
    context, citations = _bgp_context()
    result = generate_answer(
        question="Please explain what a BGP route reflector does.",
        context=context,
        citations=citations,
        settings=_settings(),
    )

    refs = [int(match) for match in re.findall(r"\[ref_(\d+)\]", result.answer)]
    assert refs
    assert all(1 <= ref_number <= len(citations) for ref_number in refs)
    assert all(citation.source_doc in {"frr-bgp.md", "rfc4271-bgp4.txt"} for citation in result.citations)


def test_out_of_domain() -> None:
    context, citations = _bgp_context()
    result = generate_answer(
        question="莎士比亚写过哪些四大悲剧？",
        context=context,
        citations=citations,
        settings=_settings(),
    )

    assert "无法回答" in result.answer or "未找到" in result.answer
