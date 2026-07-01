# 数据模型

> 数据库 Schema + Python 类型定义 = 模块间契约。
> 任何 Schema 变更必须先更新本文档，再写 migration。

---

## 1. 数据库 Schema

### 1.1 documents 表

```sql
CREATE TABLE documents (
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

CREATE INDEX idx_documents_filename ON documents(filename);
CREATE INDEX idx_documents_content_type ON documents(content_type);
CREATE INDEX idx_documents_source_type ON documents(source_type);
CREATE INDEX idx_documents_ingestion_status ON documents(ingestion_status);
```

### Re-ingest 语义

1. 导入时计算 `source_path`（规范化后），如已存在且 `content_hash` 未变 → 跳过
2. 如 `content_hash` 变化 → `version` 递增，删除旧版 chunks + embeddings（CASCADE），重建
3. 如 `source_path` 不存在 → 新文档，`version = 1`
4. `ingestion_status` 跟踪进度：pending → processing → completed/failed

### 1.2 chunks 表

```sql
CREATE TABLE chunks (
    id              SERIAL PRIMARY KEY,
    document_id     INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index     INTEGER NOT NULL,         -- 文档内分块序号
    content         TEXT NOT NULL,
    token_count     INTEGER,
    heading         VARCHAR(500),             -- 所属标题
    section_path    VARCHAR(1000),            -- 标题层级路径，如 "3.2 > OSPF 邻居建立"
    start_char      INTEGER,                 -- 在源文档中的起始字符位置
    end_char        INTEGER,                 -- 在源文档中的结束字符位置
    source_type     VARCHAR(50),             -- 冗余自 documents，方便 BM25 过滤
    metadata        JSONB DEFAULT '{}',

    UNIQUE(document_id, chunk_index)
);

-- 按文档查块
CREATE INDEX idx_chunks_document_id ON chunks(document_id);
-- 按来源类型过滤
CREATE INDEX idx_chunks_source_type ON chunks(source_type);
```

### 1.3 chunk_embeddings 表

```sql
CREATE TABLE chunk_embeddings (
    id              SERIAL PRIMARY KEY,
    chunk_id        INTEGER NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    embedding       VECTOR(1024) NOT NULL,   -- text-embedding-v4 默认维度
    model_name      VARCHAR(100) NOT NULL DEFAULT 'text-embedding-v4',

    UNIQUE(chunk_id)
);

-- HNSW 向量索引（余弦距离）
CREATE INDEX idx_chunk_embeddings_vector ON chunk_embeddings
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
```

### 1.4 chunks BM25 索引（pg_search）

```sql
-- pg_search BM25 索引（每表仅一个 BM25 索引，包含需要检索和过滤的字段）
CREATE INDEX idx_chunks_bm25 ON chunks
    USING bm25 (id, content, heading, section_path, source_type)
    WITH (key_field = 'id');

-- 扩展启用（Docker 镜像已预装，需在启动时加载）
-- shared_preload_libraries = 'pg_search,pg_cron'
-- CREATE EXTENSION pg_search;
```

### 1.5 conversations + messages 表

```sql
CREATE TABLE conversations (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    title           VARCHAR(500),
    created_at      TIMESTAMPTZ DEFAULT now(),
    updated_at      TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX idx_conversations_created_at ON conversations(created_at DESC);

CREATE TABLE messages (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    conversation_id UUID NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role            VARCHAR(20) NOT NULL,     -- user / assistant / system
    content         TEXT NOT NULL,
    citations       JSONB DEFAULT '[]',       -- assistant 消息的引用
    model           VARCHAR(100),             -- assistant 消息使用的模型
    latency_ms      INTEGER,                  -- assistant 消息的生成延迟
    created_at      TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX idx_messages_conversation_id ON messages(conversation_id);
CREATE INDEX idx_messages_created_at ON messages(created_at);
```

### 1.6 ingestion_jobs 表

```sql
CREATE TABLE ingestion_jobs (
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

CREATE INDEX idx_ingestion_jobs_status ON ingestion_jobs(status);
CREATE INDEX idx_ingestion_jobs_created_at ON ingestion_jobs(created_at DESC);
```

### 1.6 查询时参数

```sql
-- 查询时设置 ef_search（每次查询前执行）
SET LOCAL hnsw.ef_search = 100;

-- 有过滤条件时启用迭代扫描
SET hnsw.iterative_scan = strict_order;
```

---

## 2. 混合检索 RRF SQL

> 向量检索：pgvector HNSW（cosine distance）
> 稀疏检索：pg_search BM25（`|||` 操作符 + `pdb.score()`）
> 融合算法：RRF k=60
> 来源：[pg_search 查询文档](https://docs.paradedb.com/documentation/getting-started/queries.md) / [pgvector README](https://github.com/pgvector/pgvector/blob/7d067d7b8390f61f3e7c5aa5fc2b32edcc3a99d3/README.md#L627-L632)

```sql
WITH query AS (
    SELECT
        $1::vector(1024) AS qvec,
        $2 AS qtext
),
dense_ranked AS (
    SELECT
        c.id,
        c.content,
        c.document_id,
        c.chunk_index,
        c.metadata,
        row_number() OVER (ORDER BY e.embedding <=> query.qvec) AS rank
    FROM chunks c
    JOIN chunk_embeddings e ON e.chunk_id = c.id, query
    ORDER BY e.embedding <=> query.qvec
    LIMIT 50
),
sparse_ranked AS (
    SELECT
        c.id,
        c.content,
        c.document_id,
        c.chunk_index,
        c.metadata,
        row_number() OVER (ORDER BY pdb.score(c.id) DESC) AS rank
    FROM chunks c, query
    WHERE c.content ||| query.qtext
    ORDER BY pdb.score(c.id) DESC
    LIMIT 50
),
rrf AS (
    SELECT id, SUM(1.0 / (60 + rank)) AS rrf_score
    FROM (
        SELECT id, rank FROM dense_ranked
        UNION ALL
        SELECT id, rank FROM sparse_ranked
    ) combined
    GROUP BY id
)
SELECT
    c.*,
    r.rrf_score,
    d.filename AS source_doc
FROM rrf r
JOIN chunks c ON c.id = r.id
JOIN documents d ON d.id = c.document_id
ORDER BY r.rrf_score DESC
LIMIT 50;
```

> **RRF k=60**：多个生产 RAG 项目的默认值。
> **pg_search `|||`**：match-disjunction 操作符，匹配包含任意查询词的文档。v0.24.0 源码定义：[ororor.rs](https://github.com/paradedb/paradedb/blob/67ee3931be188b482424ca4f4aceddc78907a00c/pg_search/src/api/operator/ororor.rs#L27-L29)
> **`pdb.score(id)`**：返回 BM25 评分（包含 IDF + 文档长度归一化）。v0.24.0 源码定义：[score.rs](https://github.com/paradedb/paradedb/blob/67ee3931be188b482424ca4f4aceddc78907a00c/pg_search/src/postgres/customscan/basescan/projections/score.rs#L24-L58)
> **版本锁定**：以上 SQL 基于 ParadeDB v0.24.x（tag v0.24.0, commit 67ee3931）。升级版本时需重新验证 DDL + 查询语法。

---

## 3. Python 核心类型（Pydantic 契约）

### 3.1 Ingestion 数据流

```python
from pydantic import BaseModel
from typing import Optional


class RawFile(BaseModel):
    path: str
    content_type: str  # markdown / txt / pdf


class ParsedDocument(BaseModel):
    filename: str
    source_path: str                  # 规范化路径，用作唯一标识
    content_hash: str                 # SHA-256，检测内容变更
    title: Optional[str] = None
    content: str                      # 经 normalize() 处理后的清洗内容
    metadata: dict = {}

# normalize() 在 parser.py 内实现，分块前自动调用
# 规则：压缩连续空行、去零宽字符、strip 行尾空白、统一换行为 LF
# 原则：只做无损格式清理，不做语义修改


class Chunk(BaseModel):
    document_id: int
    chunk_index: int
    content: str
    token_count: int
    heading: Optional[str] = None
    section_path: Optional[str] = None
    start_char: Optional[int] = None
    end_char: Optional[int] = None
    source_type: Optional[str] = None
    metadata: dict = {}


class EmbeddedChunk(BaseModel):
    chunk_id: int
    embedding: list[float]
    model_name: str = "text-embedding-v4"
```

### 3.2 Retrieval 数据流

```python
class Query(BaseModel):
    text: str


class RewrittenQuery(BaseModel):
    original: str
    rewrites: list[str]
    expansion_method: str  # "rag_fusion" / "query_rewriting"


class RetrievedChunk(BaseModel):
    chunk_id: int
    chunk_index: int
    content: str
    source_doc: str
    section_path: Optional[str] = None
    start_char: Optional[int] = None
    end_char: Optional[int] = None
    score: float
    retrieval_method: str  # "vector" / "bm25" / "rrf"


class RankedChunk(BaseModel):
    chunk_id: int
    chunk_index: int
    content: str
    source_doc: str
    section_path: Optional[str] = None
    start_char: Optional[int] = None
    end_char: Optional[int] = None
    rrf_score: float
    rerank_score: Optional[float] = None
```

### 3.3 Generation 数据流

```python
class Citation(BaseModel):
    chunk_id: int
    document_name: str
    chunk_index: int
    content_snippet: str
    display_label: str       # 展示格式：[文档名 § chunk_index]
    section_path: Optional[str] = None
    start_char: Optional[int] = None
    end_char: Optional[int] = None
    relevance_score: float


class AnswerWithCitations(BaseModel):
    answer: str
    citations: list[Citation]
    model: str = "deepseek-v4-flash"
    latency_ms: int
```

### 3.4 API 请求/响应

```python
class AskRequest(BaseModel):
    question: str
    conversation_id: Optional[str] = None


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    model: str
    latency_ms: int


class IngestRequest(BaseModel):
    source_path: str
    recursive: bool = True


class IngestAccepted(BaseModel):
    job_id: str
    status: str = "processing"


class IngestJob(BaseModel):
    job_id: str
    source_path: str
    status: str                   # pending / processing / completed / failed
    documents_total: int = 0
    documents_imported: int = 0
    chunks_created: int = 0
    errors: list[dict] = []       # [{"filename": "...", "error": "..."}]


class EvalQuestion(BaseModel):
    question: str
    expected_answer: str
    relevant_chunk_ids: list[int]
    required_facts: list[str]
    forbidden_claims: list[str]
    difficulty: str             # easy / medium / hard
    category: str               # routing / security / linux / protocol / monitoring
```

---

## 4. 设计决策记录

| 决策 | 选择 | 理由 | 日期 |
|------|------|------|------|
| 向量维度 | 1024 | text-embedding-v4 默认维度（可选 64-2048） | 2025-01 |
| 距离度量 | cosine | 语义检索标准选择 | 2025-01 |
| HNSW m | 16 | pgvector 默认，100k 规模够用 | 2025-01 |
| HNSW ef_construction | 64 | pgvector 默认，构建速度与精度平衡 | 2025-01 |
| RRF k | 60 | 生产 RAG 通用默认值 | 2025-01 |
| 全文检索 | pg_search BM25 | 真 BM25（含 IDF + 文档长度归一化），ts_rank_cd 无 IDF 在稀有词场景排名严重失真；AGPL 仅使用不修改则无影响 | 2025-01 |
| 分块 overlap | 20% | DESIGN.md 规定 | 2025-01 |
| 元数据存储 | 高频字段独立列 + 长尾字段 JSONB | 便于索引和过滤 | 2025-01 |
| Conversations 多轮 | conversations + messages 两表 | 单表不支持多轮消息 | 2025-01 |
| Re-ingest | content_hash 检测变更 + version 递增 + 旧 chunks CASCADE 删除 | 修改文档后可更新知识库 | 2025-01 |
| Ingestion 异步 | ingestion_jobs 表 + job_id 轮询 | 大文档导入不阻塞 API | 2025-01 |
| Chunk 位置信息 | heading, section_path, start_char, end_char | 支持引用跳转到源文档位置 | 2025-01 |
| BM25 索引涵盖 | content + heading + section_path + source_type | 一表只能一个 BM25 索引，需提前纳入过滤字段 | 2025-01 |
| Context assembly | max 90K tokens (128K×70%), top10 after rerank, 相邻chunk合并, 去重按chunk_id, oldest-first截断, [ref_N] 标记 | 防止 LLM 输入超长和引用错位 | 2025-01 |
| RAG-Fusion | 3 rewrites, 每路 top50, query内合并后跨query去重, 并行执行 | 明确延迟和成本 | 2025-01 |
