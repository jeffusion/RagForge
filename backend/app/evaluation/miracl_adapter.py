#!/usr/bin/env python3
"""MIRACL zh benchmark adapter for RAG QA evaluation.

Workflow:
1. Extract sub-corpus (docs referenced by qrels + random negatives)
2. Save as .txt files for /ingestion API
3. Build qrels → chunk_id mapping after ingestion
4. Run retrieval evaluation (Recall@5/10/20)

Usage:
    # Step 1: Extract sub-corpus
    python -m evaluation.miracl_adapter extract --max-negatives 2000

    # Step 2: Import via API (or use step 3 to auto-import)
    # Step 3: Map qrels + evaluate
    python -m evaluation.miracl_adapter evaluate
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

# ── Paths ──────────────────────────────────────────────

_DATA_DIR = Path(__file__).resolve().parent.parent.parent.parent / "data" / "miracl-zh"
_CORPUS_DIR = _DATA_DIR / "miracl-corpus-v1.0-zh"
_TOPICS_PATH = _DATA_DIR / "miracl-v1.0-zh" / "topics" / "topics.miracl-v1.0-zh-dev.tsv"
_QRELS_PATH = _DATA_DIR / "miracl-v1.0-zh" / "qrels" / "qrels.miracl-v1.0-zh-dev.tsv"
_OUTPUT_DIR = _DATA_DIR / "sub_corpus"
_EVAL_OUTPUT = Path(__file__).resolve().parent.parent.parent.parent / "reports" / "miracl_eval.json"

# ── Step 1: Load qrels ─────────────────────────────────


def load_queries(path: Path = _TOPICS_PATH) -> dict[str, str]:
    """Load query_id → query_text mapping."""
    queries = {}
    with open(path) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                queries[parts[0]] = parts[1]
    return queries


def load_qrels(path: Path = _QRELS_PATH) -> dict[str, list[str]]:
    """Load query_id → [relevant_doc_ids] mapping (only positive)."""
    qrels = defaultdict(list)
    with open(path) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 4 and parts[3] == "1":
                qrels[parts[0]].append(parts[2])
    return dict(qrels)


# ── Step 2: Extract sub-corpus ────────────────────────


def load_corpus_shard(shard_path: Path) -> dict[str, dict]:
    """Load a single corpus shard, return {docid: {title, text}}."""
    docs = {}
    with gzip.open(shard_path, "rt") as f:
        for line in f:
            doc = json.loads(line)
            docs[doc["docid"]] = {"title": doc.get("title", ""), "text": doc.get("text", "")}
    return docs


def find_corpus_shards() -> list[Path]:
    shards: list[Path] = []
    seen_names: set[str] = set()
    # Primary: local corpus dir (e.g. manually downloaded shard 0)
    for p in sorted(_CORPUS_DIR.glob("docs-*.jsonl.gz")):
        if p.name not in seen_names:
            shards.append(p)
            seen_names.add(p.name)
    # Secondary: HF cache snapshot dir (shards 1-9 downloaded via huggingface_hub)
    _HF_SNAPSHOT_DIR = _DATA_DIR / ".cache" / "huggingface" / "datasets--miracl--miracl-corpus"
    if _HF_SNAPSHOT_DIR.is_dir():
        for snap in sorted(_HF_SNAPSHOT_DIR.glob("snapshots/*/miracl-corpus-v1.0-zh")):
            for p in sorted(snap.glob("docs-*.jsonl.gz")):
                if p.name not in seen_names:
                    shards.append(p)
                    seen_names.add(p.name)
    return sorted(shards, key=lambda p: p.name)


def extract_sub_corpus(
    max_negatives: int = 2000,
    seed: int = 42,
) -> None:
    """Extract docs referenced by qrels + random negatives, save as .txt."""
    _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    queries = load_queries()
    qrels = load_qrels()

    # Collect all relevant doc IDs
    relevant_doc_ids = set()
    for doc_ids in qrels.values():
        relevant_doc_ids.update(doc_ids)

    print(f"Queries: {len(queries)}, Qrels: {len(qrels)}, Relevant docs: {len(relevant_doc_ids)}")

    # Load all shards and collect docs
    relevant_docs: dict[str, dict] = {}
    negative_docs: dict[str, dict] = {}
    remaining_negatives: dict[str, dict] = {}

    shards = find_corpus_shards()
    print(f"Found {len(shards)} corpus shards")

    for shard_path in shards:
        print(f"  Scanning {shard_path.name}...")
        docs = load_corpus_shard(shard_path)

        for docid, doc in docs.items():
            if docid in relevant_doc_ids:
                relevant_docs[docid] = doc
            else:
                remaining_negatives[docid] = doc

        del docs  # free memory

    # Sample negatives
    rng = random.Random(seed)
    neg_ids = rng.sample(list(remaining_negatives.keys()), min(max_negatives, len(remaining_negatives)))
    for docid in neg_ids:
        negative_docs[docid] = remaining_negatives[docid]

    print(f"\nSub-corpus: {len(relevant_docs)} relevant + {len(negative_docs)} negatives = {len(relevant_docs) + len(negative_docs)} total")

    # Save as .txt files (one per document)
    saved = 0
    for docid, doc in {**relevant_docs, **negative_docs}.items():
        # Use docid as filename (replace # with _)
        safe_id = docid.replace("#", "_")
        filepath = _OUTPUT_DIR / f"{safe_id}.txt"
        content = f"# {doc.get('title', '')}\n\n{doc.get('text', '')}"
        filepath.write_text(content, encoding="utf-8")
        saved += 1

    print(f"Saved {saved} documents to {_OUTPUT_DIR}")

    # Also save qrels mapping for evaluation
    qrels_data = {
        "queries": queries,
        "qrels": qrels,
        "docid_mapping": {},  # will be filled after ingestion
    }
    qrels_file = _DATA_DIR / "miracl_qrels.json"
    with open(qrels_file, "w") as f:
        json.dump(qrels_data, f, ensure_ascii=False, indent=2)
    print(f"Saved qrels data to {qrels_file}")


# ── Step 3: Map qrels → chunk_ids + evaluate ──────────


def map_qrels_and_evaluate(
    database_url: str,
) -> dict:
    """After ingestion, map qrels doc_ids to chunk_ids and run evaluation."""
    import asyncio
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import create_async_engine

    from app.evaluation.metrics import compute_recall_at_k
    from app.config import get_settings
    from app.ingestion.embedder import generate_embeddings
    from app.retrieval.dense import dense_search
    from app.retrieval.bm25 import bm25_search
    from app.retrieval.fusion import rrf_fusion
    from app.retrieval.reranker import do_rerank
    from app.ingestion.db import get_session_factory

    queries = load_queries()
    qrels = load_qrels()

    # Load qrels metadata
    qrels_file = _DATA_DIR / "miracl_qrels.json"
    if qrels_file.exists():
        with open(qrels_file) as f:
            qrels_meta = json.load(f)
    else:
        qrels_meta = {"queries": queries, "qrels": qrels}

    settings = get_settings()

    async def _run():
        engine = create_async_engine(database_url)

        # Step A: Build docid → source_path mapping from documents table
        async with engine.begin() as conn:
            rows = await conn.execute(text("SELECT id, source_path FROM documents"))
            doc_path_map = {row[1]: row[0] for row in rows}

            # Build source_path (safe_id) → db doc_id mapping
            # Our .txt filenames are "{docid_with_underscore}.txt"
            # source_path in DB is the relative path used during ingestion

        # Step B: Build docid → chunk_ids mapping
        miracl_to_chunks = defaultdict(list)
        async with engine.begin() as conn:
            rows = await conn.execute(
                text("SELECT c.id, c.document_id, d.source_path FROM chunks c JOIN documents d ON c.document_id = d.id")
            )
            for chunk_id, doc_db_id, source_path in rows:
                # Extract the MIRACL docid from source_path
                # e.g. "/app/samples/13_0.txt" → "13_0" → original "13#0"
                basename = Path(source_path).stem  # "13_0"
                miracl_id = basename.replace("_", "#", 1)  # "13#0"
                miracl_to_chunks[miracl_id].append(chunk_id)

        await engine.dispose()

        print(f"Built mapping for {len(miracl_to_chunks)} MIRACL docs")

        # Step C: Run retrieval evaluation
        results = {
            "recall_5_rerank": [],
            "recall_10_rerank": [],
            "recall_5_rrf": [],
            "recall_10_rrf": [],
            "recall_5_dense": [],
            "recall_5_bm25": [],
            "per_query": [],
        }

        eval_queries = list(qrels.items())
        print(f"\nEvaluating {len(eval_queries)} queries...")

        for i, (query_id, relevant_miracl_ids) in enumerate(eval_queries):
            query_text = queries.get(query_id, "")
            if not query_text:
                continue

            # Map MIRACL doc ids to our chunk ids
            relevant_chunk_ids = []
            for mid in relevant_miracl_ids:
                relevant_chunk_ids.extend(miracl_to_chunks.get(mid, []))

            if not relevant_chunk_ids:
                continue

            # Embed
            embeddings = await generate_embeddings([query_text], settings)
            query_embedding = embeddings[0] if embeddings else None

            if not query_embedding:
                continue

            # Retrieve
            async with get_session_factory()() as session:
                dense_results = await dense_search(query_embedding, top_k=50, session=session)
                bm25_results = await bm25_search(query_text, top_k=50, session=session)

            fused = rrf_fusion(dense_results, bm25_results, k=60)

            # Rerank
            try:
                reranked = await do_rerank(query_text, fused[:20], top_k=10)
            except Exception:
                reranked = None

            # Compute recalls
            fused_ids = [c.chunk_id for c in fused[:20]]
            dense_ids = [c.chunk_id for c in dense_results[:5]]
            bm25_ids = [c.chunk_id for c in bm25_results[:5]]

            if reranked:
                reranked_ids = [c.chunk_id for c in reranked]
            else:
                reranked_ids = fused_ids[:10]

            r5_rrf = compute_recall_at_k(fused_ids, relevant_chunk_ids, k=5)
            r10_rrf = compute_recall_at_k(fused_ids, relevant_chunk_ids, k=10)
            r5_rerank = compute_recall_at_k(reranked_ids, relevant_chunk_ids, k=5)
            r10_rerank = compute_recall_at_k(reranked_ids, relevant_chunk_ids, k=10)
            r5_dense = compute_recall_at_k(dense_ids, relevant_chunk_ids, k=5)
            r5_bm25 = compute_recall_at_k(bm25_ids, relevant_chunk_ids, k=5)

            results["recall_5_rrf"].append(r5_rrf)
            results["recall_10_rrf"].append(r10_rrf)
            results["recall_5_rerank"].append(r5_rerank)
            results["recall_10_rerank"].append(r10_rerank)
            results["recall_5_dense"].append(r5_dense)
            results["recall_5_bm25"].append(r5_bm25)

            results["per_query"].append({
                "query_id": query_id,
                "query": query_text,
                "relevant_chunks": len(relevant_chunk_ids),
                "recall_5_rrf": r5_rrf,
                "recall_5_rerank": r5_rerank,
                "recall_5_dense": r5_dense,
                "recall_5_bm25": r5_bm25,
            })

            if (i + 1) % 20 == 0:
                avg_r5 = sum(results["recall_5_rrf"]) / len(results["recall_5_rrf"])
                print(f"  [{i+1}/{len(eval_queries)}] Recall@5(RRF)={avg_r5:.4f}", flush=True)

        return results

    return asyncio.run(_run())


# ── CLI ────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="MIRACL zh benchmark adapter")
    sub = parser.add_subparsers(dest="command")

    extract_p = sub.add_parser("extract", help="Extract sub-corpus")
    extract_p.add_argument("--max-negatives", type=int, default=2000)

    eval_p = sub.add_parser("evaluate", help="Run evaluation after ingestion")
    eval_p.add_argument("--database-url", type=str, required=True)

    args = parser.parse_args()

    if args.command == "extract":
        extract_sub_corpus(max_negatives=args.max_negatives)
    elif args.command == "evaluate":
        results = map_qrels_and_evaluate(database_url=args.database_url)
        # Save and print summary
        _EVAL_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        with open(_EVAL_OUTPUT, "w") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        n = len(results["recall_5_rrf"])
        print(f"\n{'='*60}")
        print(f"MIRACL zh Benchmark Results ({n} queries)")
        print(f"{'='*60}")
        for mode in ["rrf", "rerank", "dense", "bm25"]:
            key = f"recall_5_{mode}"
            if key in results and results[key]:
                avg = sum(results[key]) / len(results[key])
                print(f"  Recall@5 ({mode:>6}): {avg:.4f}")
        for mode in ["rrf", "rerank"]:
            key = f"recall_10_{mode}"
            if key in results and results[key]:
                avg = sum(results[key]) / len(results[key])
                print(f"  Recall@10({mode:>6}): {avg:.4f}")
        print(f"\nDetailed results saved to {_EVAL_OUTPUT}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
