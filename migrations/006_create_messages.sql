-- Migration 006: create messages table

CREATE TABLE IF NOT EXISTS messages (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    conversation_id UUID NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role            VARCHAR(20) NOT NULL,     -- user / assistant / system
    content         TEXT NOT NULL,
    citations       JSONB DEFAULT '[]',       -- assistant 消息的引用
    model           VARCHAR(100),             -- assistant 消息使用的模型
    latency_ms      INTEGER,                  -- assistant 消息的生成延迟
    created_at      TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_messages_conversation_id ON messages(conversation_id);
CREATE INDEX IF NOT EXISTS idx_messages_created_at ON messages(created_at);
