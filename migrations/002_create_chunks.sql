-- Migration 002: create chunks table

CREATE TABLE IF NOT EXISTS chunks (
    id              SERIAL PRIMARY KEY,
    document_id     INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index     INTEGER NOT NULL,         -- 文档内分块序号
    content         TEXT NOT NULL,
    token_count     INTEGER,
    heading         TEXT,                      -- 所属标题（无长度限制，man page 标题可能很长）
    section_path     TEXT,                      -- 标题层级路径，如 "3.2 > OSPF 邻居建立"
    start_char      INTEGER,                 -- 在源文档中的起始字符位置
    end_char        INTEGER,                 -- 在源文档中的结束字符位置
    source_type     VARCHAR(50),             -- 冗余自 documents，方便 BM25 过滤
    metadata        JSONB DEFAULT '{}',

    UNIQUE(document_id, chunk_index)
);

-- 按文档查块
CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);
-- 按来源类型过滤
CREATE INDEX IF NOT EXISTS idx_chunks_source_type ON chunks(source_type);
