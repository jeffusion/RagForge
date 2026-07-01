-- Migration 003: create chunk_embeddings table

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunk_embeddings (
    id              SERIAL PRIMARY KEY,
    chunk_id        INTEGER NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    embedding       VECTOR(1024) NOT NULL,   -- text-embedding-v4 默认维度
    model_name      VARCHAR(100) NOT NULL DEFAULT 'text-embedding-v4',

    UNIQUE(chunk_id)
);

-- HNSW 向量索引（余弦距离）
CREATE INDEX IF NOT EXISTS idx_chunk_embeddings_vector ON chunk_embeddings
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
