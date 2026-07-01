-- Migration 007: create ingestion_jobs table

CREATE TABLE IF NOT EXISTS ingestion_jobs (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source_path     VARCHAR(1000) NOT NULL,
    status          VARCHAR(20) NOT NULL DEFAULT 'pending', -- pending/processing/completed/failed
    documents_total INTEGER DEFAULT 0,
    documents_imported INTEGER DEFAULT 0,
    chunks_created  INTEGER DEFAULT 0,
    errors          JSONB DEFAULT '[]',      -- [{"filename": "...", "error": "..."}]
    created_at      TIMESTAMPTZ DEFAULT now(),
    updated_at      TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_ingestion_jobs_status ON ingestion_jobs(status);
CREATE INDEX IF NOT EXISTS idx_ingestion_jobs_created_at ON ingestion_jobs(created_at DESC);
