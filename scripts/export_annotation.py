#!/usr/bin/env python3
"""Export top-20 retrieval results for each eval question to an annotation worksheet.

Usage:
    python scripts/export_annotation.py --output /tmp/annotation_worksheet.jsonl

Output format (JSONL, one line per question-chunk pair):
    {
        "question_id": 0,
        "question": "...",
        "rank": 1,
        "chunk_id": 123,
        "source_doc": "rfc4456-route-reflection.txt",
        "chunk_index": 5,
        "content_preview": "first 300 chars of chunk content...",
        "is_relevant": null
    }

After annotation, set is_relevant to true/false for each row,
then run scripts/import_annotation.py to update eval_set.json.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "backend"))

from app.config import get_settings
from app.evaluation.metrics import _retrieve_chunks_for_mode


async def export_worksheet(eval_set_path: str, output_path: str, top_k: int = 20) -> None:
    settings = get_settings()
    with open(eval_set_path) as f:
        data = json.load(f)

    rows: list[dict] = []
    for i, item in enumerate(data):
        question = item["question"]
        try:
            chunks = await _retrieve_chunks_for_mode(
                question=question,
                retrieval_mode="hybrid",
                top_k=top_k,
            )
        except Exception as e:
            print(f"[{i+1}/{len(data)}] ERROR for Q={question[:40]}: {e}", flush=True)
            continue

        for rank, chunk in enumerate(chunks, 1):
            rows.append({
                "question_id": i,
                "question": question,
                "rank": rank,
                "chunk_id": chunk.chunk_id,
                "source_doc": chunk.source_doc,
                "chunk_index": chunk.chunk_index,
                "content_preview": chunk.content[:300],
                "is_relevant": None,
            })
        print(f"[{i+1}/{len(data)}] Q={question[:40]} → {len(chunks)} chunks exported", flush=True)

    with open(output_path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"\nExported {len(rows)} rows to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export retrieval results for annotation")
    parser.add_argument("--eval-set", default="backend/app/evaluation/eval_set.json", help="Path to eval_set.json")
    parser.add_argument("--output", default="/tmp/annotation_worksheet.jsonl", help="Output JSONL path")
    parser.add_argument("--top-k", type=int, default=20, help="Number of chunks per question")
    args = parser.parse_args()
    asyncio.run(export_worksheet(args.eval_set, args.output, args.top_k))


if __name__ == "__main__":
    main()
