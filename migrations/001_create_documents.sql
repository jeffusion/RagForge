-- Migration 001: create documents table

CREATE TABLE IF NOT EXISTS documents (
    id              SERIAL PRIMARY KEY,
    filename        VARCHAR(500) NOT NULL,
    source_path     VARCHAR(1000) NOT NULL,  -- 规范化路径，用作唯一标识
    source_url      VARCHAR(2000),
    content_hash    VARCHAR(64) NOT NULL,     -- SHA-256，检测内容变更
    file_size       INTEGER,                 -- 字节数
    content_type    VARCHAR(50),             -- markdown / txt / pdf
    title           VARCHAR(500),
    source_type     VARCHAR(50),             -- cisco / juniper / linux / rfc / opensource
    version         INTEGER NOT NULL DEFAULT 1, -- 文档版本号，re-ingest 时递增
    ingestion_status VARCHAR(20) DEFAULT 'pending', -- pending / processing / completed / failed
    metadata        JSONB DEFAULT '{}',
    created_at      TIMESTAMPTZ DEFAULT now(),
    updated_at      TIMESTAMPTZ DEFAULT now(),

    UNIQUE(source_path)                      -- 同一来源路径不重复导入
);

CREATE INDEX IF NOT EXISTS idx_documents_filename ON documents(filename);
CREATE INDEX IF NOT EXISTS idx_documents_content_type ON documents(content_type);
CREATE INDEX IF NOT EXISTS idx_documents_source_type ON documents(source_type);
CREATE INDEX IF NOT EXISTS idx_documents_ingestion_status ON documents(ingestion_status);
