# 开发环境搭建

> 从零搭建 RAG 知识库问答系统的开发环境。
> 前置条件：Docker + Docker Compose + Python 3.12+

---

## 1. 目录结构

```
rag-knowledge-qa/
├── backend/
│   ├── pyproject.toml          # uv 依赖管理
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py             # FastAPI 入口
│   │   ├── config.py           # 配置管理（环境变量）
│   │   ├── models/             # Pydantic 数据模型
│   │   │   ├── __init__.py
│   │   │   ├── document.py     # Document, Chunk, EmbeddedChunk
│   │   │   └── retrieval.py    # RetrievedChunk, RankedChunk, Citation
│   │   ├── ingestion/          # Phase 1: 文档导入
│   │   │   ├── __init__.py
│   │   │   ├── parser.py       # 文档解析器
│   │   │   ├── chunker.py      # 递归分块器
│   │   │   └── embedder.py     # Embedding 生成
│   │   ├── retrieval/          # Phase 2: 检索
│   │   │   ├── __init__.py
│   │   │   ├── dense.py        # 向量检索（pgvector HNSW）
│   │   │   ├── bm25.py         # BM25 检索（pg_search）
│   │   │   ├── fusion.py       # RRF 融合
│   │   │   ├── reranker.py     # Cross-encoder 重排序
│   │   │   └── query_rewriter.py  # 查询重写 + RAG-Fusion
│   │   ├── generation/         # Phase 3: 生成
│   │   │   ├── __init__.py
│   │   │   ├── context_assembler.py  # 上下文组装（token budget + 引用映射）
│   │   │   └── generator.py    # LLM 生成层
│   │   ├── evaluation/        # Phase 4: 评估
│   │   │   ├── __init__.py
│   │   │   ├── metrics.py     # Recall@5 / Precision（自建，chunk-level）
│   │   │   ├── llm_judge.py   # Ragas AnswerCorrectness + Faithfulness
│   │   │   └── compare.py     # 对比实验（纯向量 vs 混合 vs 无RAG）
│   │   └── api/                # API 路由
│   │       ├── __init__.py
│   │       ├── ask.py          # POST /ask
│   │       ├── ingest.py       # POST /ingestion
│   │       └── conversations.py  # GET /conversations, GET /conversations/{id}/messages
│   └── tests/
│       ├── conftest.py
│       ├── test_parser.py
│       ├── test_chunker.py
│       ├── test_embedder.py
│       ├── test_dense_retrieval.py
│       ├── test_bm25_retrieval.py
│       ├── test_rrf_fusion.py
│       ├── test_reranker.py
│       ├── test_query_rewriter.py
│       ├── test_context_assembler.py
│       ├── test_generator.py
│       ├── test_ask_degradation.py
│       └── test_metrics.py
├── frontend/                    # React 对话界面（Phase 4）
├── docs/
│   ├── samples/                 # 网络运维样本文档（50+ 篇）
│   ├── architecture.md
│   ├── data-model.md
│   ├── development.md           # 本文件
│   └── samples-inventory.md
├── data/                        # 评估数据集（50 条测试问题）
├── migrations/                  # SQL 迁移脚本
│   ├── 001_create_documents.sql
│   ├── 002_create_chunks.sql
│   ├── 003_create_chunk_embeddings.sql
│   ├── 004_create_bm25_index.sql    # pg_search BM25 索引
│   ├── 005_create_conversations.sql
│   ├── 006_create_messages.sql
│   └── 007_create_ingestion_jobs.sql
├── docker-compose.yml
├── .env.example
└── DESIGN.md
```

---

## 2. Docker Compose

```yaml
services:
  postgres:
    image: paradedb/paradedb:v0.24.1-pg17
    ports:
      - "5432:5432"
    environment:
      POSTGRES_DB: rag_qa
      POSTGRES_USER: rag
      POSTGRES_PASSWORD: ${POSTGRES_PASSWORD:-devpassword}
      # pg_search + pg_cron 需要在 shared_preload_libraries 中加载
    command: >
      postgres
      -c shared_preload_libraries='pg_search,pg_cron'
    volumes:
      - pgdata:/var/lib/postgresql/data
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U rag -d rag_qa"]
      interval: 5s
      timeout: 5s
      retries: 5

volumes:
  pgdata:
```

> **镜像说明**：`paradedb/paradedb:pg17` 内置 pg_search（BM25）+ pgvector，一个容器同时提供向量检索和全文检索。

启动：`docker compose up -d`

---

## 3. 环境变量

```bash
# .env.example — 复制为 .env 后填入真实值

# PostgreSQL
POSTGRES_PASSWORD=devpassword
DATABASE_URL=postgresql+asyncpg://rag:devpassword@localhost:5433/rag_qa

# 千问 / DashScope（Embedding）
DASHSCOPE_API_KEY=sk-...
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
EMBEDDING_MODEL=text-embedding-v4
EMBEDDING_DIMENSIONS=1024

# DeepSeek（LLM 生成）
DEEPSEEK_API_KEY=sk-...
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-v4-flash

# 可选：OpenAI 兼容模式（如用户想用 OpenAI 生成）
# OPENAI_BASE_URL=https://api.openai.com/v1
# OPENAI_GENERATION_MODEL=gpt-4o
```

---

## 4. Python 依赖

```toml
# pyproject.toml 核心依赖

[project]
name = "rag-knowledge-qa"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = [
    "fastapi>=0.115",
    "uvicorn[standard]>=0.34",
    "pydantic>=2.10",
    "pydantic-settings>=2.7",
    "sqlalchemy>=2.0",
    "asyncpg>=0.30",
    "pgvector>=0.3",
    "openai>=1.60",             # Embedding 生成（DashScope 兼容模式）
    "httpx>=0.28",              # DeepSeek HTTP 客户端
    "python-dotenv>=1.0",
    "ragas>=0.4.3",            # RAG 评估框架（AnswerCorrectness + Faithfulness）
]

[project.optional-dependencies]
reranker = [
    "FlagEmbedding>=1.2",       # Cross-encoder reranker (bge-reranker-v2-m3)
    "torch>=2.1",               # Reranker 模型推理（CPU-only，见 [tool.uv] 配置）
    "transformers>=4.40",       # Reranker 模型加载
]
dev = [
    "pytest>=8.0",
    "pytest-asyncio>=0.24",
    "pytest-cov>=6.0",
    "ruff>=0.8",
    "mypy>=1.14",
]

[tool.uv]
# torch 使用 CPU-only 版本（cross-encoder reranker 仅需 CPU 推理，避免 ~4GB CUDA 依赖）
find-links = ["https://download.pytorch.org/whl/cpu/torch_stable.html"]
[tool.uv.sources]
torch = [{ index = "pytorch-cpu" }]

[[tool.uv.index]]
name = "pytorch-cpu"
url = "https://download.pytorch.org/whl/cpu"
explicit = true
```

---

## 5. 数据库迁移

迁移脚本按 `migrations/` 目录编号执行：

```bash
# 连接到 PG 并执行迁移
psql $DATABASE_URL -f migrations/001_create_documents.sql
psql $DATABASE_URL -f migrations/002_create_chunks.sql
psql $DATABASE_URL -f migrations/003_create_chunk_embeddings.sql
psql $DATABASE_URL -f migrations/004_create_bm25_index.sql
psql $DATABASE_URL -f migrations/005_create_conversations.sql
psql $DATABASE_URL -f migrations/006_create_messages.sql
psql $DATABASE_URL -f migrations/007_create_ingestion_jobs.sql
```

> Phase 1 完成前不引入迁移框架（Alembic 等），直接用 SQL 文件。
> 当 Schema 变更频率上升时再迁移到 Alembic。

> **pg_search + pgvector 扩展启用**：首次连接数据库后需执行：
> ```sql
> CREATE EXTENSION pg_search;   -- 已在初始化时自动创建
> CREATE EXTENSION vector;       -- pgvector 扩展名是 vector（不是 pgvector）
> ```
> Docker 镜像已预装扩展二进制，`shared_preload_libraries` 在 docker-compose.yml 中已配置。
> **注意**：`shared_preload_libraries` 必须包含 `pg_cron`，否则初始化脚本报错退出。

---

## 6. 常用命令

```bash
# 启动基础设施
docker compose up -d

# 安装依赖（uv）
uv sync

# 运行测试
uv run pytest

# 启动后端
uv run uvicorn app.main:app --reload --port 8000

# 执行文档导入
uv run python -m app.ingest --source docs/samples/

# 代码检查
uv run ruff check .
uv run mypy app/
```
