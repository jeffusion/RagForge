#!/usr/bin/env python3
"""Export retrieval results for human annotation.

For each question in eval_set.json, runs hybrid retrieval top-20
and exports a structured file for domain experts to review.

Usage:
    python -m app.evaluation.export_annotation_sheet > annotation_sheet.json
"""

from __future__ import annotations

import asyncio
import json
import pathlib

from app.config import get_settings
from app.ingestion.db import get_session_factory
from app.ingestion.embedder import generate_embeddings
from app.retrieval.dense import dense_search
from app.retrieval.bm25 import bm25_search
from app.retrieval.fusion import rrf_fusion


_EVAL_PATH = pathlib.Path(__file__).parent / "eval_set.json"
_TOP_K = 20
_RRF_K = 60


async def _retrieve_top_chunks(question: str) -> list[dict]:
    """Run hybrid retrieval and return top-20 chunks with metadata."""
    settings = get_settings()

    # Embed question
    embeddings = await generate_embeddings([question], settings)
    query_embedding = embeddings[0] if embeddings else None

    async with get_session_factory()() as session:
        # Dense retrieval
        if query_embedding:
            dense_results = await dense_search(
                query_embedding, top_k=_TOP_K, session=session
            )
        else:
            dense_results = []

        # BM25 retrieval
        bm25_results = await bm25_search(question, top_k=_TOP_K, session=session)

    # RRF fusion
    fused = rrf_fusion(dense_results, bm25_results, k=_RRF_K)

    # Take top-20 and format for annotation
    chunks = []
    for ranked_chunk in fused[:_TOP_K]:
        chunks.append({
            "chunk_id": ranked_chunk.chunk_id,
            "source_doc": ranked_chunk.source_doc,
            "chunk_index": ranked_chunk.chunk_index,
            "rrf_score": round(ranked_chunk.rrf_score, 4),
            "content_preview": ranked_chunk.content[:300] + "..."
            if len(ranked_chunk.content) > 300
            else ranked_chunk.content,
        })
    return chunks


async def export_for_annotation(
    eval_path: pathlib.Path = _EVAL_PATH,
    max_items: int | None = None,
) -> list[dict]:
    """Export annotation sheet with retrieval results for each question."""
    with open(eval_path) as f:
        eval_data = json.load(f)

    items = eval_data if max_items is None else eval_data[:max_items]
    sheet = []

    for i, item in enumerate(items):
        print(f"[{i + 1}/{len(items)}] Retrieving: {item['question'][:50]}...",
              flush=True)
        chunks = await _retrieve_top_chunks(item["question"])
        sheet.append({
            "question_id": item["id"],
            "question": item["question"],
            "source_path": item.get("source_path", ""),
            "current_relevant_chunk_ids": item.get("relevant_chunk_ids", []),
            "current_gold_answer": item.get("gold_answer", ""),
            "difficulty": item.get("difficulty", ""),
            "retrieved_top20": chunks,
            # Human annotator fills these:
            "annotated_relevant_chunk_ids": [],
            "annotated_gold_answer": "",
            "annotated_forbidden_claims": [],
            "annotation_notes": "",
        })

    return sheet


async def main() -> None:
    sheet = await export_for_annotation()
    output_path = pathlib.Path("/tmp/annotation_sheet.json")
    with open(output_path, "w") as f:
        json.dump(sheet, f, ensure_ascii=False, indent=2)
    print(f"Exported {len(sheet)} items to {output_path}")


if __name__ == "__main__":
    asyncio.run(main())
