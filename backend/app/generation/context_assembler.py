from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

from app.models.retrieval import Citation, RankedChunk


SYSTEM_PROMPT_TOKEN_RESERVE = 2_000


@dataclass(frozen=True)
class _DocumentGroup:
    source_doc: str
    chunks: list[RankedChunk]
    score: float


def assemble_context(
    ranked_chunks: list[RankedChunk], max_context_tokens: int = 90_000
) -> tuple[str, list[Citation]]:
    budget = max(0, max_context_tokens - SYSTEM_PROMPT_TOKEN_RESERVE)
    if not ranked_chunks or budget == 0:
        return "", []

    groups = _group_chunks(_deduplicate_chunks(ranked_chunks))
    included_groups = _fit_groups_to_budget(groups, budget)
    context = _build_context(included_groups)

    citations = [
        _build_citation(chunk)
        for group in included_groups
        for chunk in group.chunks
    ]
    return context, citations


def _deduplicate_chunks(ranked_chunks: list[RankedChunk]) -> list[RankedChunk]:
    chunks_by_id: OrderedDict[int, RankedChunk] = OrderedDict()
    for chunk in ranked_chunks:
        existing = chunks_by_id.get(chunk.chunk_id)
        if existing is None:
            chunks_by_id[chunk.chunk_id] = chunk
            continue
        if _relevance_score(chunk) > _relevance_score(existing):
            chunks_by_id[chunk.chunk_id] = chunk
    return sorted(chunks_by_id.values(), key=_relevance_score, reverse=True)


def _group_chunks(chunks: list[RankedChunk]) -> list[_DocumentGroup]:
    grouped: OrderedDict[str, list[RankedChunk]] = OrderedDict()
    for chunk in chunks:
        grouped.setdefault(chunk.source_doc, []).append(chunk)

    groups = []
    for source_doc, doc_chunks in grouped.items():
        sorted_chunks = sorted(doc_chunks, key=lambda chunk: chunk.chunk_index)
        groups.append(
            _DocumentGroup(
                source_doc=source_doc,
                chunks=sorted_chunks,
                score=max(_relevance_score(chunk) for chunk in sorted_chunks),
            )
        )
    return sorted(groups, key=lambda group: group.score, reverse=True)


def _fit_groups_to_budget(
    groups: list[_DocumentGroup], budget: int
) -> list[_DocumentGroup]:
    included_groups = list(groups)
    while included_groups and _count_tokens(_build_context(included_groups)) > budget:
        included_groups.pop()

    if included_groups:
        return included_groups

    if not groups:
        return []

    return _fit_single_group_to_budget(groups[0], budget)


def _fit_single_group_to_budget(
    group: _DocumentGroup, budget: int
) -> list[_DocumentGroup]:
    chunks = list(group.chunks)
    while chunks and _count_tokens(_build_context([_replace_chunks(group, chunks)])) > budget:
        lowest_score_chunk = min(chunks, key=_relevance_score)
        chunks.remove(lowest_score_chunk)

    if chunks:
        return [_replace_chunks(group, chunks)]

    highest_chunk = max(group.chunks, key=_relevance_score)
    truncated_chunk = highest_chunk.model_copy(
        update={"content": _truncate_to_token_budget(highest_chunk.content, budget)}
    )
    if not truncated_chunk.content:
        return []
    fitted_group = _replace_chunks(group, [truncated_chunk])
    while _count_tokens(_build_context([fitted_group])) > budget and truncated_chunk.content:
        truncated_chunk = truncated_chunk.model_copy(
            update={"content": truncated_chunk.content[:-1].rstrip()}
        )
        fitted_group = _replace_chunks(group, [truncated_chunk])
    return [fitted_group] if truncated_chunk.content else []


def _replace_chunks(group: _DocumentGroup, chunks: list[RankedChunk]) -> _DocumentGroup:
    sorted_chunks = sorted(chunks, key=lambda chunk: chunk.chunk_index)
    return _DocumentGroup(
        source_doc=group.source_doc,
        chunks=sorted_chunks,
        score=max(_relevance_score(chunk) for chunk in sorted_chunks),
    )


def _build_context(groups: list[_DocumentGroup]) -> str:
    blocks = []
    for ref_index, group in enumerate(groups, start=1):
        header = f"[ref_{ref_index}] {group.source_doc} {_format_chunk_range(group.chunks)}"
        blocks.append(f"{header}\n{_merge_chunk_content(group.chunks)}")
    return "\n\n".join(blocks)


def _merge_chunk_content(chunks: list[RankedChunk]) -> str:
    parts = []
    previous_index: int | None = None
    for chunk in chunks:
        if previous_index is not None:
            parts.append("\n\n" if chunk.chunk_index == previous_index + 1 else "\n...\n")
        parts.append(chunk.content.strip())
        previous_index = chunk.chunk_index
    return "".join(parts).strip()


def _format_chunk_range(chunks: list[RankedChunk]) -> str:
    indexes = [chunk.chunk_index for chunk in chunks]
    ranges: list[str] = []
    start = previous = indexes[0]
    for index in indexes[1:]:
        if index == previous + 1:
            previous = index
            continue
        ranges.append(_format_single_range(start, previous))
        start = previous = index
    ranges.append(_format_single_range(start, previous))
    return f"[{', '.join(ranges)}]"


def _format_single_range(start: int, end: int) -> str:
    if start == end:
        return f"§{start}"
    return f"§{start}-§{end}"


def _build_citation(chunk: RankedChunk) -> Citation:
    score = _relevance_score(chunk)
    preview = chunk.content[:200].replace("\n", " ").strip() if chunk.content else None
    return Citation(
        chunk_id=chunk.chunk_id,
        document_id=chunk.document_id,
        source_doc=chunk.source_doc,
        section_path=chunk.section_path,
        chunk_index=chunk.chunk_index,
        display_label=f"[{chunk.source_doc} §{chunk.chunk_index}]",
        content_preview=preview,
        score=round(score, 4) if score is not None else None,
        start_char=chunk.start_char,
        end_char=chunk.end_char,
    )


def _relevance_score(chunk: RankedChunk) -> float:
    return chunk.rerank_score if chunk.rerank_score is not None else chunk.rrf_score


def _count_tokens(text: str) -> int:
    if not text:
        return 0
    if _contains_cjk(text):
        return int(len(text) / 1.5)
    return len(text.split())


def _contains_cjk(text: str) -> bool:
    return any(
        "\u4e00" <= char <= "\u9fff"
        or "\u3040" <= char <= "\u30ff"
        or "\uac00" <= char <= "\ud7af"
        for char in text
    )


def _truncate_to_token_budget(text: str, budget: int) -> str:
    if budget <= 0:
        return ""
    if not _contains_cjk(text):
        return " ".join(text.split()[:budget])
    return text[: int(budget * 1.5)]
