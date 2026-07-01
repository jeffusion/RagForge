#!/usr/bin/env python3
"""Import annotation results back into eval_set.json.

Usage:
    python scripts/import_annotation.py \
        --worksheet /tmp/annotation_worksheet_annotated.jsonl \
        --eval-set backend/app/evaluation/eval_set.json \
        --output backend/app/evaluation/eval_set_v2.json

The worksheet is the same JSONL file from export_annotation.py,
but with is_relevant fields filled in (true/false).

This script:
1. Groups rows by question_id
2. Collects chunk_ids where is_relevant=true → new relevant_chunk_ids
3. Preserves existing fields (question, gold_answer, etc.)
4. Writes updated eval_set to output path
"""
from __future__ import annotations

import argparse
import json
import pathlib


def import_annotations(worksheet_path: str, eval_set_path: str, output_path: str) -> None:
    # Load annotated worksheet
    rows_by_qid: dict[int, list[dict]] = {}
    with open(worksheet_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            qid = row["question_id"]
            rows_by_qid.setdefault(qid, []).append(row)

    # Load original eval_set
    with open(eval_set_path) as f:
        eval_data = json.load(f)

    updated_count = 0
    for qid, rows in rows_by_qid.items():
        if qid >= len(eval_data):
            continue

        relevant_ids = sorted(set(
            row["chunk_id"] for row in rows
            if row.get("is_relevant") is True
        ))

        if relevant_ids:
            eval_data[qid]["relevant_chunk_ids"] = relevant_ids
            updated_count += 1

        # Check if any row has manual gold_answer annotation
        # (optional field in worksheet for inline editing)
        gold_from_sheet = next(
            (row.get("gold_answer") for row in rows if row.get("gold_answer")),
            None,
        )
        if gold_from_sheet:
            eval_data[qid]["gold_answer"] = gold_from_sheet

    with open(output_path, "w") as f:
        json.dump(eval_data, f, indent=2, ensure_ascii=False)

    print(f"Updated {updated_count}/{len(eval_data)} questions")
    print(f"Output: {output_path}")

    # Summary stats
    total_relevant = sum(len(item.get("relevant_chunk_ids", [])) for item in eval_data)
    avg_relevant = total_relevant / len(eval_data) if eval_data else 0
    print(f"Average relevant_chunk_ids per question: {avg_relevant:.1f} (was ~1-2)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Import annotation results into eval_set.json")
    parser.add_argument("--worksheet", required=True, help="Annotated JSONL worksheet path")
    parser.add_argument("--eval-set", default="backend/app/evaluation/eval_set.json", help="Original eval_set.json")
    parser.add_argument("--output", default="backend/app/evaluation/eval_set_v2.json", help="Output path")
    args = parser.parse_args()
    import_annotations(args.worksheet, args.eval_set, args.output)


if __name__ == "__main__":
    main()
