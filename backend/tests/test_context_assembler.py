import re

from app.generation.context_assembler import assemble_context
from app.models.retrieval import RankedChunk


def _chunk(
    chunk_id: int,
    source_doc: str = "ospf.txt",
    chunk_index: int = 0,
    content: str = "OSPF neighbor reaches full adjacency.",
    rrf_score: float = 0.5,
    rerank_score: float | None = None,
) -> RankedChunk:
    return RankedChunk(
        chunk_id=chunk_id,
        chunk_index=chunk_index,
        content=content,
        source_doc=source_doc,
        section_path="Routing > OSPF",
        start_char=chunk_index * 100,
        end_char=chunk_index * 100 + len(content),
        rrf_score=rrf_score,
        rerank_score=rerank_score,
    )


def _count_tokens(text: str) -> int:
    if any("\u4e00" <= char <= "\u9fff" for char in text):
        return int(len(text) / 1.5)
    return len(text.split())


def test_token_budget() -> None:
    chunks = [
        _chunk(
            chunk_id=index,
            source_doc=f"doc-{index}.txt",
            content=" ".join(f"token-{index}-{word}" for word in range(20)),
            rrf_score=1.0 - index * 0.01,
        )
        for index in range(10)
    ]

    context, citations = assemble_context(chunks, max_context_tokens=2_060)

    assert _count_tokens(context) <= 60
    assert citations


def test_citation_mapping() -> None:
    chunks = [
        _chunk(1, source_doc="rfc2328-ospfv2.txt", chunk_index=0),
        _chunk(2, source_doc="cisco-ospf-neighbor.txt", chunk_index=0, rrf_score=0.4),
    ]

    context, citations = assemble_context(chunks)

    refs = re.findall(r"\[ref_\d+\]", context)
    assert len(refs) == len({citation.source_doc for citation in citations})
    for citation in citations:
        assert citation.display_label is not None
        assert citation.source_doc in context
        assert citation.source_doc in citation.display_label
        assert citation.chunk_index is not None


def test_adjacent_merge() -> None:
    chunks = [
        _chunk(1, chunk_index=0, content="first adjacent chunk", rrf_score=0.9),
        _chunk(2, chunk_index=1, content="second adjacent chunk", rrf_score=0.8),
        _chunk(3, chunk_index=2, content="third adjacent chunk", rrf_score=0.7),
    ]

    context, citations = assemble_context(chunks)

    assert context.count("[ref_1]") == 1
    assert "[§0-§2]" in context
    assert "first adjacent chunk\n\nsecond adjacent chunk\n\nthird adjacent chunk" in context
    assert "..." not in context
    assert [citation.chunk_index for citation in citations] == [0, 1, 2]


def test_truncation() -> None:
    chunks = [
        _chunk(
            chunk_id=index,
            source_doc=f"doc-{index}.txt",
            content=" ".join(f"word{word}" for word in range(40)),
            rrf_score=1.0 - index * 0.001,
        )
        for index in range(100)
    ]

    context, citations = assemble_context(chunks, max_context_tokens=2_120)

    assert _count_tokens(context) <= 120
    assert 0 < len(citations) < len(chunks)
    assert "doc-99.txt" not in context


def test_deduplication() -> None:
    chunks = [
        _chunk(7, content="lower score duplicate", rrf_score=0.2),
        _chunk(7, content="higher score duplicate", rrf_score=0.9),
    ]

    context, citations = assemble_context(chunks)

    assert "higher score duplicate" in context
    assert "lower score duplicate" not in context
    assert [citation.chunk_id for citation in citations] == [7]
    assert citations[0].display_label is not None
    assert "ospf.txt" in citations[0].display_label


def test_non_adjacent_separator() -> None:
    chunks = [
        _chunk(1, chunk_index=0, content="chunk zero", rrf_score=0.9),
        _chunk(2, chunk_index=2, content="chunk two", rrf_score=0.8),
        _chunk(3, chunk_index=5, content="chunk five", rrf_score=0.7),
    ]

    context, _ = assemble_context(chunks)

    assert "[§0, §2, §5]" in context
    assert context.count("...") == 2
    assert "chunk zero\n...\nchunk two\n...\nchunk five" in context
