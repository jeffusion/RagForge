#!/usr/bin/env python3
"""Re-import annotated eval set from annotation sheet.

Reads the annotated JSON file and updates eval_set.json with:
- expanded relevant_chunk_ids
- improved gold_answer
- additional forbidden_claims

Usage:
    python -m app.evaluation.import_annotations annotation_sheet_annotated.json
"""

from __future__ import annotations

import json
import pathlib
import sys

from app.evaluation.export_annotation_sheet import _EVAL_PATH


def import_annotations(annotated_path: pathlib.Path) -> None:
    """Merge annotated data back into eval_set.json."""
    with open(annotated_path) as f:
        annotations = json.load(f)

    with open(_EVAL_PATH) as f:
        eval_data = json.load(f)

    # Build lookup by question_id
    ann_lookup = {a["question_id"]: a for a in annotations}

    updated_count = 0
    for item in eval_data:
        ann = ann_lookup.get(item["id"])
        if not ann:
            continue

        # Only update if annotator provided values
        if ann.get("annotated_relevant_chunk_ids"):
            item["relevant_chunk_ids"] = ann["annotated_relevant_chunk_ids"]
            updated_count += 1

        if ann.get("annotated_gold_answer"):
            item["gold_answer"] = ann["annotated_gold_answer"]

        if ann.get("annotated_forbidden_claims"):
            item["forbidden_claims"] = ann["annotated_forbidden_claims"]

    # Write back
    with open(_EVAL_PATH, "w") as f:
        json.dump(eval_data, f, ensure_ascii=False, indent=2)

    print(f"Updated {updated_count}/{len(eval_data)} items in {_EVAL_PATH}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m app.evaluation.import_annotations <annotated_file>")
        sys.exit(1)
    import_annotations(pathlib.Path(sys.argv[1]))
