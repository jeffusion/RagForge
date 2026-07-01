-- Migration 004: create chunks BM25 index

CREATE EXTENSION IF NOT EXISTS pg_search;

-- pg_search BM25 索引（每表仅一个 BM25 索引，包含需要检索和过滤的字段）
CREATE INDEX IF NOT EXISTS idx_chunks_bm25 ON chunks
    USING bm25 (id, content, heading, section_path, source_type)
    WITH (key_field = 'id');
