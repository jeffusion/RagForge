-- Migration 008: add parent document / small-to-big support + contextual retrieval

-- Parent document: leaf chunks reference their parent via parent_chunk_index
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS parent_chunk_index INTEGER;
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS chunk_role VARCHAR(10) DEFAULT 'leaf';
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS context_prefix TEXT;

-- Index for parent-child lookups (leaf -> parent)
CREATE INDEX IF NOT EXISTS idx_chunks_parent_chunk ON chunks(document_id, parent_chunk_index)
    WHERE parent_chunk_index IS NOT NULL;

-- Index for role-based queries (find all parents)
CREATE INDEX IF NOT EXISTS idx_chunks_role ON chunks(document_id, chunk_role)
    WHERE chunk_role = 'parent';

-- Set default role for existing rows
UPDATE chunks SET chunk_role = 'leaf' WHERE chunk_role IS NULL;
