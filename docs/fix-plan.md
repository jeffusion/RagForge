# 修复计划：RAG 系统完整性补齐

## 背景

系统核心管线已完整，但存在 3 个影响生产可用性的缺口：

| # | 问题 | 严重度 | 用户感知 |
|---|------|--------|---------|
| 1 | Ingestion 不写 embedding | 🔴 | 每次文档导入后需手动补写，流程断裂 |
| 2 | /ask 无流式输出 | 🔴 | 用户等待 5-30s 看不到任何反馈 |
| 3 | Query 改写未接入 /ask | 🟡 | 检索召回未利用多 query 扩展 |

---

## Fix 1：Ingestion 自动写入 Embedding

### 根因

`_run_ingestion_job`（`backend/app/api/ingest.py` L75-106）流程：
1. `_upsert_document` — 写 documents 表 ✅
2. `_replace_chunks` — 写 chunks 表 ✅
3. **无 embedding 生成步骤** ❌

导致每次 ingestion 后 `chunk_embeddings` 表为空，dense retrieval 不可用，必须手动跑补写脚本。

### 修复方案

在 `_run_ingestion_job` 的 `_replace_chunks` 之后，增加 embedding 生成和写入步骤：

```
_replace_chunks(session, document_id, chunks)
↓ 新增
chunks_with_ids = 查询刚写入的 chunks 获取 ID
embedded_chunks = await embed_chunks(chunks_with_ids, settings)
批量 INSERT INTO chunk_embeddings
```

### 涉及文件

| 文件 | 变更 |
|------|------|
| `backend/app/api/ingest.py` | `_run_ingestion_job` 增加 embedding 步骤 |
| `backend/app/api/ingest.py` | `_replace_chunks` 改为 RETURNING id 或写入后查回 ID |

### 关键实现细节

1. **获取新 chunk ID**：`_replace_chunks` 当前逐条 INSERT 无 RETURNING。改为 INSERT ... RETURNING id 收集所有新 chunk ID
2. **旧 embedding 清理**：`_upsert_document` 已在第 208-211 行先 DELETE FROM chunks WHERE document_id，但 chunk_embeddings 通过外键关联 chunks，需确认 CASCADE 删除是否生效。如果无外键约束，需手动 DELETE FROM chunk_embeddings
3. **批量写入**：使用 `generate_embeddings`（BATCH_SIZE=10），然后逐批 INSERT INTO chunk_embeddings
4. **错误处理**：embedding 失败不应阻塞整个 ingestion——chunks 已写入，标记 embedding_status='pending'，后续重试
5. **Schema 变更**：可能需要给 chunks 表增加 `embedding_status` 字段（pending/completed/failed），替代当前的隐式"无 embedding"

### 验证

**QA Scenario 1: 新文档导入自动写入 embedding**
```bash
# 1. 导入一篇测试文档
curl -X POST http://localhost:8888/api/ingestion \
  -H "Content-Type: application/json" \
  -d '{"path": "/app/samples/rfc/rfc2328.md"}'

# 2. 获取 job_id，轮询至 completed
curl http://localhost:8888/api/ingestion/jobs/{job_id}
# 预期: status="completed", chunks_created>0

# 3. 验证 chunk_embeddings 表有对应行
docker exec rag-knowledge-qa-backend-1 psql -h postgres -U rag -d rag_qa -c \
  "SELECT COUNT(*) FROM chunk_embeddings WHERE chunk_id IN (SELECT id FROM chunks WHERE document_id = (SELECT id FROM documents WHERE source_path LIKE '%rfc2328%'))"
# 预期: COUNT > 0，等于 chunks_created
```

**QA Scenario 2: re-ingest 同文档清除旧 embedding**
```bash
# 1. 重复导入
curl -X POST http://localhost:8888/api/ingestion \
  -H "Content-Type: application/json" \
  -d '{"path": "/app/samples/rfc/rfc2328.md"}'

# 2. 验证 embedding 数量与新 chunk 数一致（无残留旧 embedding）
docker exec rag-knowledge-qa-backend-1 psql -h postgres -U rag -d rag_qa -c \
  "SELECT c.document_id, COUNT(ch.id) as chunk_count, COUNT(ce.chunk_id) as embedding_count
   FROM chunks c LEFT JOIN chunk_embeddings ce ON c.id = ce.chunk_id
   WHERE c.document_id = (SELECT id FROM documents WHERE source_path LIKE '%rfc2328%')
   GROUP BY c.document_id"
# 预期: embedding_count = chunk_count（非 0）
```

**QA Scenario 3: 端到端 /ask dense retrieval 可用**
```bash
curl -X POST http://localhost:8888/api/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "OSPF DR选举规则是什么？"}'
# 预期: metadata.retrieval_methods 包含 "dense"
```

### 工作量估计

~0.5 天

---

## Fix 2：/ask 流式输出

### 当前状态

- `AskRequest` 已有 `stream: bool = False` 字段
- `ask.py` L62-66 直接 `raise HTTPException(422, "Streaming not yet supported")`
- `generator.py` 用同步 `OpenAI` client，`client.chat.completions.create(stream=False)`

### 修复方案

**后端**：

1. `generator.py` 新增 `generate_answer_stream` — async generator，使用 `AsyncOpenAI` + `stream=True`
2. `ask.py` 根据 `request.stream` 分两条路径：
   - `stream=False` → 现有同步逻辑不变
   - `stream=True` → 返回 `StreamingResponse`，SSE 格式

**SSE 协议设计**：

```
# 逐 token 推送
data: {"type": "content", "delta": "BGP"}

# 完成后推送元数据
data: {"type": "metadata", "processing_time_ms": 5230, "chunk_count": 10, "retrieval_methods": ["dense", "bm25", "reranker"]}

# 推送引用
data: {"type": "citations", "citations": [...]}

# 结束
data: [DONE]
```

**前端**：

1. `Chat.tsx` 检测到 stream mode 时使用 `fetch` + `ReadableStream` 读取 SSE
2. 逐步更新 assistant message 的 content 字段
3. 收到 citations 后拼接引用标签
4. 收到 metadata 后更新状态栏

### 涉及文件

| 文件 | 变更 |
|------|------|
| `backend/app/generation/generator.py` | 新增 `generate_answer_stream` async generator |
| `backend/app/api/ask.py` | `stream=True` 分支返回 StreamingResponse |
| `frontend/src/api.ts` | `askQuestion` 支持 SSE 解析 |
| `frontend/src/components/Chat.tsx` | 流式渲染 assistant message（增量更新 content） |
| `nginx/default.conf` | `/ask` SSE 路径添加 `proxy_buffering off` + `proxy_cache off` + `X-Accel-Buffering: no` |

### 关键实现细节

1. **DeepSeek API stream**：`client.chat.completions.create(stream=True)` 返回 `AsyncStream[ChatCompletionChunk]`，每个 chunk 包含 `choices[0].delta.content`
2. **引用提取延迟**：流式输出中引用标注 `[ref_1]` 逐字到达，需在流完成后统一提取 citations
3. **Vite/nginx 代理**：需确认 proxy 不缓冲 SSE——添加 `X-Accel-Buffering: no` 响应头 + nginx `proxy_buffering off`
4. **多轮对话持久化**：流式完成后仍需持久化完整 answer 到 messages 表
5. **降级一致性**：`stream=True` 和 `stream=False` 的降级路径必须完全一致

### 验证

**QA Scenario 1: SSE 流式输出**
```bash
# curl 逐行读取 SSE
curl -N -X POST http://localhost:8888/api/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "BGP路由反射器的作用是什么？", "stream": true}'
# 预期: 逐行输出 data: {"type":"content","delta":"..."} ...
# 最后输出 data: {"type":"metadata",...} + data: {"type":"citations",...} + data: [DONE]
# 全部输出耗时 < 同步模式（首 token 出现时间 < 3s）
```

**QA Scenario 2: 非流式模式无回归**
```bash
curl -X POST http://localhost:8888/api/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "BGP路由反射器的作用是什么？", "stream": false}'
# 预期: 正常返回完整 AskResponse JSON，与修复前行为一致
```

**QA Scenario 3: 前端流式渲染**
```bash
# 浏览器操作：打开 http://localhost:8888 → 输入问题 → 发送
# 预期: 回答逐字出现（而非等待全部完成后一次性显示）
# 预期: 引用标签 [1] 在回答完成后出现
# 预期: 状态栏显示 retrieval methods + 耗时 + chunks 数
```

**QA Scenario 4: 流式降级（DeepSeek API 不可用）**
```bash
# 临时设置错误 DEEPSEEK_API_KEY 导致 stream 启动失败
# 预期: 返回 HTTP 504（与现有降级路径一致），不返回部分流
```

### 工作量估计

~1-2 天（后端 0.5d + 前端 0.5-1d + 联调 0.5d）

---

## Fix 3：Query 改写接入 /ask

### 当前状态

- `backend/app/retrieval/query_rewriter.py` 已完整实现：
  - `rewrite_query` — LLM 生成 2 个 variant queries
  - `expand_search` — 多 query 并行检索 + merge_highest_score
- 未被 `ask.py` 引用
- 测试已通过（`backend/tests/test_query_rewriter.py`）

### 修复方案

在 `ask.py` 中增加配置开关 `QUERY_REWRITE_ENABLED`，启用时用 `expand_search` 替换 `_retrieve_chunks`。

### 涉及文件

| 文件 | 变更 |
|------|------|
| `backend/app/config.py` | 新增 `QUERY_REWRITE_ENABLED: bool = False` |
| `backend/app/api/ask.py` | 条件分支：启用走 `expand_search`，禁行走现有路径 |

### 关键实现细节

1. **expand_search 已含完整降级**：rewrite_query 失败时 fallback 到原 query（L52-53）
2. **延迟开销**：启用时额外 1 次 LLM 调用 (~0.5-2s) + 2-3 次 embedding 计算
3. **环境变量**：`.env` 添加 `QUERY_REWRITE_ENABLED=false`（默认关闭，需显式启用）
4. **前端无需改动**——这是后端检索优化，不影响 API 契约

### 验证

**QA Scenario 1: 启用 query 改写后多 query 生效**
```bash
# 1. 设置 QUERY_REWRITE_ENABLED=true，重启 backend
# 2. 发送请求 + 检查日志
curl -X POST http://localhost:8888/api/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "BGP路由反射器的作用是什么？"}'
# 预期: 后端日志中出现 rewrite_query 生成的 variant queries
# 预期: 回答内容与非启用模式质量相当或更好
```

**QA Scenario 2: 关闭时无变化**
```bash
# 1. 设置 QUERY_REWRITE_ENABLED=false（默认）
# 2. curl 请求
# 预期: 行为与修复前完全一致，日志无 rewrite_query 调用
```

**QA Scenario 3: DeepSeek API 不可用时降级**
```bash
# 1. QUERY_REWRITE_ENABLED=true
# 2. 临时设置错误 DEEPSEEK_API_KEY
# 3. curl 请求
# 预期: 回答仍正常返回（fallback 到原单一 query），不报错
# 预期: 日志中有 "Query rewrite failed; falling back to original question"
```

### 工作量估计

~0.5 天

---

## 执行顺序

```
Fix 1 (ingestion embedding) → 无依赖，立即修复
Fix 2 (streaming)           → 独立于 Fix 1
Fix 3 (query rewrite)       → 独立于 Fix 1/2
```

三个任务互不依赖，可并行执行。建议按严重度顺序：Fix 1 → Fix 2 → Fix 3。

## 风险评估

| 风险 | Fix | 缓解措施 |
|------|-----|---------|
| DashScope embedding API 限流 | Fix 1 | 保留 BATCH_SIZE=10 限速 + embedding_status 标记待重试 |
| DeepSeek stream API 兼容性 | Fix 2 | 已有非流式降级路径，stream 失败降级为同步 |
| nginx 缓冲 SSE | Fix 2 | `X-Accel-Buffering: no` + `proxy_buffering off` |
| Query 改写延迟叠加 | Fix 3 | 默认关闭，需显式启用；降级逻辑已内置 |
