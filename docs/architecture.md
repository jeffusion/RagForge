# 系统架构

> **提示**：关于本项目的整体概述、核心挑战与解决方案、性能指标及快速开始指南，请优先参阅项目根目录下的 [README.md](../README.md)。本文档主要记录底层的详细架构决策、选型依据和模块间接口契约。

---

> 本文档记录所有架构决策、选型依据和模块间接口契约。
> 任何架构变更必须先更新本文档，再改代码。

---

## 1. 技术选型（已确认）

| 层 | 技术 | 版本/规格 | 选型依据 |
|---|------|----------|---------|
| 后端框架 | Python + FastAPI | — | AI 方向主力语言，异步原生 |
| 数据库 | PostgreSQL + pgvector + pg_search | PG17 + pgvector 0.8.x + pg_search 0.24.x | pgvector 向量检索 + pg_search 真 BM25，同一 PG 实例，不引入独立服务 |
| Embedding | 千问 text-embedding-v4 | 1024 维 | OpenAI 兼容 API（DashScope），国内延迟低、价格优；默认 1024 维可选 64-2048 |
| LLM（生成） | DeepSeek v4 Flash | 模型 ID: `deepseek-v4-flash` | 兼容 OpenAI API；1M 上下文；input $0.14/M, output $0.28/M |
| LLM（查询改写） | DeepSeek v4 Flash | 同上 | 查询重写 + RAG-Fusion |
| 重排序（Cross-encoder） | bge-reranker-v2-m3 | BAAI, Apache-2.0 | 本地部署，568M，降级→RRF |
| 前端 | React | — | 生态主流 |
| 部署 | Docker Compose | `paradedb/paradedb:v0.24.1-pg17` | 开发环境一键启动，内置 pg_search + pgvector |

### DeepSeek v4 Flash 关键参数

| 参数 | 值 | 来源 |
|------|---|------|
| API base URL | `https://api.deepseek.com` | [官方 API 文档](https://api-docs.deepseek.com/) |
| API 兼容性 | OpenAI 兼容 | 同上 |
| Context window | 1M tokens | [Models & Pricing](https://api-docs.deepseek.com/quick_start/pricing) |
| Max output tokens | 384K tokens | 同上 |
| Input price (cache miss) | $0.14 / 1M tokens | 同上 |
| Input price (cache hit) | $0.0028 / 1M tokens | 同上 |
| Output price | $0.28 / 1M tokens | 同上 |
| 旧别名 | `deepseek-chat`（2026-07-24 废弃） | [Changelog](https://api-docs.deepseek.com/updates) |

### pgvector HNSW 配置

| 参数 | 推荐值 | 说明 |
|------|-------|------|
| m | 16 | pgvector 默认值，100k 规模起点 |
| ef_construction | 64 | pgvector 默认值，构建时精度 |
| ef_search | 80~100 | 查询时精度，`SET LOCAL` 按查询调 |
| 维度 | 1024 | text-embedding-v4 默认维度（可选 64-2048） |
| 索引构建 | maintenance_work_mem 8GB, 7 parallel workers | 按机器内存收缩 |

> 参考点：召回率不满足时，先调 `ef_search` 到 200+，再考虑提 `m` 到 24/32。
> 来源：[pgvector README HNSW tuning](https://github.com/pgvector/pgvector/blob/7d067d7b8390f61f3e7c5aa5fc2b32edcc3a99d3/README.md#L289-L315)

---

## 2. 系统架构图

```
用户提问
   │
   ▼
┌──────────────┐
│   Web UI     │  React 对话界面
│              │  - 输入问题
│              │  - 展示答案 + 引用来源（点击跳转源文档）
└──────┬───────┘
       │
       ▼
┌──────────────┐
│   API 层      │  FastAPI
│              │  POST /ask              接收问题，返回答案+引用
│              │  GET  /conversations    对话列表
│              │  GET  /conversations/{id}/messages  对话消息历史
│              │  POST /ingestion        触发文档导入
│              │  GET  /ingestion/jobs/{job_id}  轮询导入状态
│              │  GET  /health            健康检查
└──────┬───────┘
       │
       ▼
┌──────────────────────────────────────┐
│            RAG Pipeline              │
│                                      │
│  ① 查询处理                          │
│     - 问题重写（Query Rewriting）     │  DeepSeek v4 Flash
│     - 查询扩展（RAG-Fusion）          │  生成多角度检索 query
│                                      │
│  ② 混合检索（Retrieval）             │
│     ┌──────────┐  ┌──────────┐      │
│     │ 向量检索  │  │ 关键词检索│      │
│     │(pgvector │  │(pg_search│      │
│     │ HNSW)    │  │  BM25)   │      │
│     └────┬─────┘  └────┬─────┘      │
│          └──────┬───────┘            │
│                 ▼                    │
│          ③ RRF 融合排序              │  k=60，SQL 内完成
│                 │                    │
│                 ▼                    │
│          ④ Cross-encoder 重排序      │  bge-reranker-v2-m3, top50→top10
│                 │                    │
│                 ▼                    │
│          ⑤ 上下文组装                │  拼接 top-K 文档片段
│                 │                    │
│                 ▼                    │
│          ⑥ LLM 生成                  │  DeepSeek v4 Flash
│             System Prompt: 基于文档   │
│             要求引用具体来源           │
└──────────────────────────────────────┘
       │
       ▼
┌──────────────┐
│  知识库       │
│              │
│ 文档摄入流水线 │
│ ① 文档解析    │  Markdown / TXT / PDF
│ ② 文本规范化  │  压缩空行、去零宽字符、strip 空白、统一换行
│ ③ 递归分块    │  按标题→段落→句子，overlap 20%
│ ④ 向量嵌入    │  千问 text-embedding-v4 (1024维，DashScope API)
│ ④ 索引存储    │  pgvector HNSW + pg_search BM25 + 元数据
└──────────────┘
```

### 2.1 RAG-Fusion 细节

| 参数 | 值 | 说明 |
|------|---|------|
| num_rewrites | 3 | 生成 3 个不同角度的检索 query |
| 每路 topN | 50 | 每个 query 的 dense/sparse 各取 50 条 |
| 去重 | chunk_id 去重 | 多个 query 返回相同 chunk 只保留最高分 |
| RRF 作用域 | 先 query 内合并 dense+sparse，再跨 query 去重后统一 RRF | 避免 query 间分数漂移 |
| query 并发 | 并行执行 | 3 个 query 同时发出 embedding + BM25 |

### 2.2 上下文组装规则

| 参数 | 值 | 说明 |
|------|---|------|
| max_context_tokens | 90,000 | DeepSeek v4 Flash 1M context × 70% ≈ 90K tokens |
| system_prompt 预留 | 2,000 tokens | 角色 + 引用指令固定消耗 |
| rerank 截断 | top 10 after rerank | 按 rerank_score 取前 10 |
| 相邻 chunk 合并 | 同文档相邻 chunk（chunk_index 差 ≤ 1）合并为一段 | 减少上下文碎片化 |
| 引用映射 | 每段前面插入 `[ref_N]` 标记 | LLM 输出引用 `[ref_N]` 映射回 Citation |
| 去重 | 按 chunk_id 去重，同 chunk 取最高分 | 多路/多 query 返回相同 chunk 只保留一次 |
| 截断策略 | oldest-first（从最低分 chunk 开始丢弃直到满足 budget） | 保留最相关的 |

```python
# 上下文组装伪代码
MAX_CONTEXT_TOKENS = 90000  # DeepSeek v4 Flash 1M context × 70%
SYSTEM_PROMPT_RESERVED = 2000
available_budget = MAX_CONTEXT_TOKENS - SYSTEM_PROMPT_RESERVED

context = ""
ref_id = 1
visited = set()  # 防止重复加入已合并的 chunk
for chunk in sorted(ranked_chunks, key=lambda c: c.rerank_score, reverse=True):
    if chunk.chunk_id in visited:
        continue
    segment = chunk.content
    span_start = chunk  # 合并段的引用指向第一个 chunk
    # 合并同文档相邻 chunk（chunk_index 差 ≤ 1）
    while next_adjacent_exists(chunk) and next_chunk.chunk_id not in visited:
        segment += "\n" + next_chunk.content
        visited.add(next_chunk.chunk_id)
        chunk = next_chunk
    # 插入引用标记
    context += f"[ref_{ref_id}] {segment}\n\n"
    citation_map[ref_id] = span_start  # 引用跳转指向合并段的第一个 chunk
    visited.add(span_start.chunk_id)
    ref_id += 1
    if count_tokens(context) >= available_budget:
        break
```

---

## 3. 知识库领域

**领域**：网络运维

目标文档来源（公开、权威、可追溯）：
- Cisco 故障排查指南
- Juniper TechLibrary
- Linux 网络诊断手册（man pages, kernel-doc）
- RFC 关键篇（如 RFC 792 ICMP、RFC 768 UDP）
- 开源网络工具文档（Wireshark、tcpdump、nmap）

---

## 4. 模块间接口契约

### 4.1 Ingestion Pipeline 数据流

```
RawFile → ParsedDocument → NormalizedDocument → Chunk → EmbeddedChunk
```

| 类型 | 字段 | 类型 | 说明 |
|------|------|------|------|
| `RawFile` | path, content_type | `str, str` | 原始文件 |
| `ParsedDocument` | filename, source_path, content_hash, title, content, metadata | `str, str, str, str, str, dict` | 解析后文档 |
| `NormalizedDocument` | （同 ParsedDocument，content 经规范化处理） | `str, str, str, str, str, dict` | 清洗后文档 |
| `Chunk` | document_id, chunk_index, content, token_count, heading, section_path, start_char, end_char, source_type, metadata | `int, int, str, int, str, str, int, int, str, dict` | 分块结果 |
| `EmbeddedChunk` | chunk_id, embedding, model_name | `int, list[float], str` | 带向量的块 |

**文本规范化规则**（`normalize()`，在 `parser.py` 输出后、`chunker.py` 输入前执行）：

| # | 规则 | 输入示例 | 输出 |
|---|------|---------|------|
| 1 | 压缩连续空行（≥3 行 → 2 行） | `\n\n\n\n` | `\n\n` |
| 2 | 去零宽字符（U+200B/FEFF/2028/2029） | `Hello\u200bWorld` | `HelloWorld` |
| 3 | strip 每行尾部空白 | `config \n` | `config\n` |
| 4 | 统一换行符为 LF | `\r\n` → `\n` | `\n` |
| 5 | 保留原文不做语义修改 | — | — |

> **原则**：只做无损格式清理，不做去停用词、词干化等语义修改——BM25 自己做这些。
> **不独立模块**：normalize() 是 parser.py 的一个内函数，不单独建文件。

### 4.2 Retrieval Pipeline 数据流

```
Query → RewrittenQuery → RetrievedChunk → RankedChunk
```

| 类型 | 字段 | 类型 | 说明 |
|------|------|------|------|
| `Query` | text | `str` | 用户原始问题 |
| `RewrittenQuery` | original, rewrites, expansion_method | `str, list[str], str` | 改写+扩展后查询 |
| `RetrievedChunk` | chunk_id, chunk_index, content, source_doc, section_path, start_char, end_char, score, retrieval_method | `int, int, str, str, str, int, int, float, str` | 检索结果（含来源路径和位置） |
| `RankedChunk` | chunk_id, chunk_index, content, source_doc, section_path, start_char, end_char, rrf_score, rerank_score | `int, int, str, str, str, int, int, float, float` | 排序后结果 |

### 4.3 Generation Pipeline 数据流

```
(query: str, ranked_chunks: list[RankedChunk]) → AnswerWithCitations
```

| 类型 | 字段 | 类型 | 说明 |
|------|------|------|------|
| `AnswerWithCitations` | answer, citations, model, latency_ms | `str, list[Citation], str, int` | 带引用的答案 |
| `Citation` | chunk_id, document_name, chunk_index, content_snippet, display_label, section_path, start_char, end_char, relevance_score | `int, str, int, str, str, str, int, int, float` | 引用来源 |

---

## 5. API 契约

### 统一响应信封

```json
{
  "request_id": "uuid",
  "status": "success | error | partial",
  "data": { ... },
  "error": {
    "code": "EMBEDDING_TIMEOUT",
    "message": "OpenAI embedding API timed out after 30s",
    "details": {}
  }
}
```

### 错误码体系

| 错误码 | HTTP | 触发条件 | 响应行为 |
|--------|------|---------|---------|
| `EMBEDDING_TIMEOUT` | 503 | DashScope embedding API 超时（30s） | 降级为仅 BM25 检索 |
| `EMBEDDING_API_ERROR` | 503 | DashScope API 返回非 200 | 同上 |
| `LLM_TIMEOUT` | 504 | DeepSeek API 超时（60s） | 返回检索结果 + 提示"生成超时" |
| `LLM_API_ERROR` | 502 | DeepSeek API 返回非 200 | 同上 |
| `RERANKER_FAILURE` | 200 | Reranker 超时/失败 | 降级为 RRF 原始排序 |
| `NO_RESULTS` | 200 | 检索返回 0 条 chunk | 返回 no-answer 响应 |
| `NO_ANSWER` | 200 | 检索有结果但 LLM 判断无法回答 | 返回"未在知识库找到依据" |
| `INVALID_QUESTION` | 400 | 空问题/超长问题(>500字) | 返回验证错误 |
| `PARSE_ERROR` | 422 | 文档解析失败 | 记录错误，跳过该文档 |
| `INGESTION_PARTIAL` | 200 | 部分文档导入失败 | 返回成功数 + 失败详情 |

### 降级策略

```
/ask 正常链路: query_rewrite → hybrid_retrieval → RRF → reranker → context_assembly → LLM

降级路径:
- reranker 失败 → 跳过 reranker，用 RRF 排序直接进入 context_assembly
- DashScope embedding 失败 → 仅 BM25 检索，跳过 RRF，返回 BM25 top-K
- LLM 失败 → 返回检索结果 + citation，提示用户"生成失败，请查看检索结果"
- 无相关 chunk → 返回 NO_ANSWER："未在知识库中找到与您问题相关的依据"
```

### POST /ask

```json
{
  "question": "怎么排查服务器连不上的问题",
  "conversation_id": "uuid-optional"
}
```

Response:
```json
{
  "request_id": "uuid",
  "status": "success",
  "data": {
    "answer": "根据文档，排查步骤如下：...",
    "citations": [
      {
        "chunk_id": 42,
        "document_name": "network-troubleshooting.md",
        "chunk_index": 3,
        "content_snippet": "使用 ping 和 traceroute 逐步排查...",
        "display_label": "[network-troubleshooting.md § 3]",
        "section_path": "3.2 > OSPF 邻居建立",
        "start_char": 1024,
        "end_char": 1580,
        "relevance_score": 0.92
      }
    ],
    "model": "deepseek-v4-flash",
    "latency_ms": 1234
  }
}
```

No-answer Response:
```json
{
  "request_id": "uuid",
  "status": "success",
  "data": {
    "answer": "抱歉，未在知识库中找到与您问题相关的依据。",
    "citations": [],
    "model": "deepseek-v4-flash",
    "latency_ms": 500
  }
}
```

### POST /ingestion

```json
{
  "source_path": "/docs/samples/",
  "recursive": true
}
```

Response (202 Accepted):
```json
{
  "request_id": "uuid",
  "status": "accepted",
  "data": {
    "job_id": "uuid",
    "status": "pending"
  }
}
```

### GET /ingestion/jobs/{job_id}

```json
{
  "request_id": "uuid",
  "status": "success",
  "data": {
    "job_id": "uuid",
    "status": "completed | processing | failed",
    "source_path": "/docs/samples/",
    "documents_total": 52,
    "documents_imported": 50,
    "chunks_created": 312,
    "errors": [
      {"filename": "bad.pdf", "error": "PARSE_ERROR", "message": "Unsupported encoding"}
    ]
  }
}
```

### GET /conversations?page=1&size=20

```json
{
  "request_id": "uuid",
  "status": "success",
  "data": {
    "conversations": [
      {
        "id": "uuid",
        "title": "OSPF 排查",
        "created_at": "2025-01-15T10:30:00Z",
        "updated_at": "2025-01-15T10:35:00Z"
      }
    ],
    "page": 1,
    "size": 20,
    "total": 156
  }
}
```

### GET /conversations/{id}/messages?page=1&size=50

```json
{
  "request_id": "uuid",
  "status": "success",
  "data": {
    "messages": [
      {"role": "user", "content": "怎么排查OSPF邻居建立失败", "created_at": "..."},
      {"role": "assistant", "content": "根据文档，排查步骤如下：...", "citations": [...], "model": "deepseek-v4-flash", "latency_ms": 1234, "created_at": "..."}
    ],
    "page": 1,
    "size": 50,
    "total": 4
  }
}
```

---

## 6. 稀疏检索选型：pg_search (BM25) vs tsvector (FTS)

### 决策：选用 pg_search（真 BM25）

### 否决 tsvector + GIN 的理由

| 维度 | ts_rank_cd (PG 原生 FTS) | pg_search (真 BM25) |
|------|-------------------------|-------------------|
| 排序算法 | 词频 + cover density | tf + IDF + 文档长度归一化 |
| IDF（逆文档频率） | ❌ 无 | ✅ 有——稀有词自动提权 |
| 文档长度归一化 | ❌ 无 | ✅ 有——长短文档公平竞争 |
| SciFact nDCG@10 基准 | ~0.07 (ts_rank) | 0.69 |

> "RAG 混合检索中，如果 sparse leg 本身就弱，RRF 融合的天花板也低。"
> 来源：[Pedro Alonso benchmark](https://www.pedroalonso.net/blog/postgres-bm25-search/)
> 来源：[T2-RAGBench — BM25 R@5=0.644, Hybrid+Rerank R@5=0.816](https://arxiv.org/html/2604.01733v1)
> LangChain 生态验证：`BM25Retriever` 用 `rank_bm25.BM25Okapi`（真 BM25），不是 FTS。

### pg_search 关键参数

| 参数 | 值 | 来源 |
|------|---|------|
| Docker 镜像 | `paradedb/paradedb:v0.24.1-pg17` | 实际验证通过 |
| 当前版本 | 0.24.1 | 实际容器内 `SELECT extversion FROM pg_extension WHERE extname='pg_search'` 验证 |
| pgvector 共存 | ✅ 同一实例，官方支持 hybrid | [第三方扩展文档](https://docs.paradedb.com/deploy/third-party-extensions.md) |
| BM25 索引 | `CREATE INDEX idx USING bm25 (id, content) WITH (key_field='id')` | [创建索引文档](https://docs.paradedb.com/documentation/indexing/create-index.md) |
| BM25 查询 | `WHERE content ‖‖ 'query'` + `pdb.score(id)` | [查询文档](https://docs.paradedb.com/documentation/getting-started/queries.md) |
| 许可证 | **AGPL-3.0** | [LICENSE](https://github.com/paradedb/paradedb/blob/1644c92bb210448a4151c77a32b4dad967119627/LICENSE#L1-L3) |

### AGPL-3.0 风险声明

pg_search 社区版为 AGPL-3.0 许可。**仅使用不修改** pg_search 代码时，AGPL 不要求开放你的项目源码。
仅当你修改了 pg_search 本身的代码并对外提供网络服务时，才需要开放修改部分的源码。
本项目不修改 pg_search，仅作为扩展使用，**不影响项目自身许可证**。

---

## 7. 答案引用展示格式

来源引用格式：**`[文档名 § chunk_index]`**

示例：
```
根据文档，排查步骤如下：
1. 使用 ping 和 traceroute 逐步排查 [network-troubleshooting.md § 3]
2. 检查防火墙规则是否阻断 [firewall-acl-guide.md § 7]
```

前端渲染规则：
- 引用标签渲染为可点击卡片，显示文档名和片段摘要
- 点击跳转到源文档对应位置

---

## 8. 成功指标

| 指标 | 目标 | 基线 | 计算方法 | 实现 |
|------|------|------|---------|------|
| 召回率 (Recall@5) | ≥ 85% | ~60%（纯关键词搜索） | Top-5 结果中包含正确答案的比例 | 自建 `recall_at_5()` |
| 准确率 (Precision) | ≥ 80% | ~50% | 返回结果中真正相关的比例 | 自建 `precision_at_k()` |
| 答案正确率 | ≥ 90% | ~70%（无 RAG 的 LLM 直接回答） | 用户/评估员评判答案是否解决了问题 | Ragas `AnswerCorrectness` |
| 幻觉率 | ≤ 5% | ~15% | 答案中包含文档未提及的虚假信息的比例 | Ragas `1 - Faithfulness` + 自建 `forbidden_claims` 兜底 |

评估方法：
- **Recall@5 / Precision**：自建 Python 脚本，`relevant_chunk_ids` 与检索结果做集合运算，不需要 LLM
- **答案正确率**：Ragas `AnswerCorrectness`（TP/FP/FN + 语义相似度），补充人工打分校准
- **幻觉率**：Ragas `Faithfulness` 取反为主指标，自建 `forbidden_claims` 正则/LLM 检查为兜底
- **对比实验**：纯向量 vs 混合检索 vs 无 RAG baseline，验证各组件贡献

### 评估集 Schema

```python
class EvalQuestion(BaseModel):
    question: str
    expected_answer: str          # 人工编写的参考答案
    relevant_chunk_ids: list[int] # 金标准相关 chunk ID（qrels）
    required_facts: list[str]    # 答案必须包含的事实
    forbidden_claims: list[str]   # 答案不应出现的声明（检测幻觉）
    difficulty: str               # easy / medium / hard
    category: str                 # routing / security / linux / protocol / monitoring
```

### 指标计算定义

| 指标 | 公式 | 数据来源 | 实现 |
|------|------|---------|------|
| Recall@5 | `relevant_chunk_ids ∩ top5_chunk_ids ≠ ∅` 的比例 | qrels + 检索结果 | **自建** |
| Precision | 返回结果中 `relevant_chunk_ids` 占比 | qrels + 检索结果 | **自建** |
| 答案正确率 | 答案覆盖 `required_facts` 的比例 | 人工打分 + Ragas `AnswerCorrectness` | **Ragas** |
| 幻觉率 | `1 - Faithfulness`（Ragas）+ `forbidden_claims` 兜底校验 | Ragas `Faithfulness` + 自建兜底 | **Ragas + 自建兜底** |

> **为什么不全部用 Ragas？** Ragas 的 `ContextRecall` 是答案覆盖度（声明级），不是 chunk 命中率（检索级）。
> Ragas 的 `ContextPrecision` 是上下文有用性（位置加权），不是 chunk 相关比例。
> Recall@5 和 Precision 是信息检索经典指标，必须用我们定义的精确语义计算，Ragas 没有这个。

```python
# Recall@5 / Precision 自建实现（10 行）
def recall_at_5(retrieved_ids: list[int], relevant_ids: list[int]) -> float:
    return 1.0 if set(relevant_ids) & set(retrieved_ids[:5]) else 0.0

def precision_at_k(retrieved_ids: list[int], relevant_ids: list[int], k: int = 5) -> float:
    return len(set(relevant_ids) & set(retrieved_ids[:k])) / k
```

### 幻觉判定规则

1. 答案中的任何事实性声明，必须能在返回的引用 chunk 中找到依据
2. 答案中出现 `forbidden_claims` 中列出的声明，直接标记为幻觉
3. LLM Judge 逐句检查：每句话是否有引用 chunk 支持？无支持=幻觉
4. 边界情况：部分正确的声明（正确的结论但错误的推理路径）标记为"不准确"而非幻觉

### 评估框架选型：Ragas + 自建补充

**选型决策：** Ragas（答案正确率 + 幻觉率）+ 自建脚本（Recall@5 + Precision）

**否决方案：**

| 方案 | 否决理由 |
|------|---------|
| 纯 Ragas | `ContextRecall` 是答案覆盖度（声明级），不是 chunk 命中率（检索级）；`ContextPrecision` 是上下文有用性（位置加权），不是 chunk 相关比例。无法产出 `Recall@5 ≥ 85%` |
| 纯 DeepEval | `ContextualRecall/Precision` 语义同 Ragas 偏移问题；答案正确率无原生指标需自定义 GEval；虽然 HallucinationMetric 原生，但整体覆盖率不如 Ragas |
| 纯 TruLens | 主要是 tracing + feedback 层，非 RAG 指标库；无 Recall@5 / Precision / Answer Correctness 原生指标 |
| 纯自建 | LLM Judge prompt 调优代价高（答案正确率 + 幻觉判定），不值得重复造轮子 |

**Ragas 关键参数：**

| 参数 | 值 | 来源 |
|------|---|------|
| 版本 | >= 0.4.3 | [GitHub Release](https://github.com/explodinggradients/ragas) |
| Stars | 14.6k | GitHub |
| AnswerCorrectness | TP/FP/FN + 语义相似度 | [源码](https://github.com/explodinggradients/ragas) |
| Faithfulness | 响应声明被上下文支持的比例 | [源码](https://github.com/explodinggradients/ragas) |
| 非 LLM 变体 | NonLLMContextPrecision / NonLLMContextRecall | [源码](https://github.com/explodinggradients/ragas) |
| 需要 LLM | ✅ 核心 metric 需要；非 LLM 变体不需要 | — |

---

## 9. Cross-encoder 重排序设计

### 模型选型：bge-reranker-v2-m3

| 参数 | 值 | 来源 |
|------|---|------|
| 模型 | `BAAI/bge-reranker-v2-m3` | [HuggingFace](https://huggingface.co/BAAI/bge-reranker-v2-m3) |
| 参数量 | 568M | model card |
| 许可证 | Apache-2.0 | model card |
| max_length | 512 | model card |
| Python 集成 | `FlagEmbedding` / `sentence-transformers CrossEncoder` / `transformers` | [README](https://github.com/FlagOpen/FlagEmbedding) |
| 多语言 | ✅ 支持中/英/日/韩 | model card |

### 否决方案

| 方案 | 否决理由 |
|------|---------|
| jina-reranker-v2 | CC-BY-NC-4.0 许可，商用需商业授权 |
| Cohere rerank | 纯 API，网络延迟不可控，增加外部依赖 |
| bce-reranker-base_v1 | 社区规模较小，评估数据停留在 2024 |

### 运行规格

| 参数 | 值 | 说明 |
|------|---|------|
| input | RRF top-50 chunks | RRF 融合后的候选集 |
| output | top-10 chunks | 重排序后取前 10 |
| 批量大小 | 50 pairs | 一次推理处理全部候选 |
| 超时 | 5s | 超时后降级为 RRF 排序 |
| 部署位置 | 本地 Python 进程 | 加载模型到内存，FastAPI 同进程 |
| 硬件 | 优先 GPU（推荐），CPU 可用但需 INT8 量化 | CPU 下 50 pairs 预估 3-5s（未量化），量化后目标 <2s |

### 降级策略

```
reranker 正常: RRF top-50 → bge-reranker → top-10 → context assembly
reranker 超时: RRF top-50 → 取 RRF score top-10 → context assembly
reranker 加载失败: RRF top-50 → 取 RRF score top-10 → context assembly
```

### 伪代码

```python
from FlagEmbedding import FlagReranker
reranker = FlagReranker('BAAI/bge-reranker-v2-m3', use_fp16=True)

async def rerank(query: str, chunks: list[RankedChunk], top_k: int = 10) -> list[RankedChunk]:
    pairs = [(query, c.content) for c in chunks]
    try:
        scores = await asyncio.wait_for(
            asyncio.to_thread(reranker.compute_score, pairs, normalize=True),
            timeout=5.0
        )
        for chunk, score in zip(chunks, scores):
            chunk.rerank_score = score
        return sorted(chunks, key=lambda c: c.rerank_score, reverse=True)[:top_k]
    except asyncio.TimeoutError:
        logger.warning("Reranker timeout, falling back to RRF ranking")
        return chunks[:top_k]  # 已经是 RRF 排序
    except Exception as e:
        logger.error(f"Reranker failure: {e}, falling back to RRF ranking")
        return chunks[:top_k]
```
