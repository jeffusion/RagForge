# RAG 知识库问答系统 — 部署指南

## 环境要求

| 项目 | 最低要求 | 推荐 |
|------|---------|------|
| Docker | ≥ 24.0 | 最新稳定版 |
| Docker Compose | ≥ 2.20 (V2) | 最新稳定版 |
| 磁盘空间 | ≥ 10 GB（含镜像+模型） | 20 GB |
| 内存 | ≥ 4 GB | 8 GB |
| GPU | 无（RERANKER_MODE=api） | NVIDIA GPU + CUDA 驱动（RERANKER_MODE=local） |

## 快速启动

### 1. 配置环境变量

```bash
cp .env.example .env
```

编辑 `.env`，填入必要值：

```env
# 必填
DASHSCOPE_API_KEY=sk-your-dashscope-api-key    # 阿里云百炼 API Key（embedding + reranker）
DEEPSEEK_API_KEY=sk-your-deepseek-api-key       # DeepSeek LLM API Key

# 可选（有默认值）
POSTGRES_PASSWORD=devpassword                    # PostgreSQL 密码
DEEPSEEK_BASE_URL=https://api.deepseek.com       # DeepSeek API 地址
DEEPSEEK_MODEL=deepseek-v4-flash                 # LLM 模型名
EMBEDDING_MODEL=text-embedding-v4                # 嵌入模型名
EMBEDDING_DIMENSIONS=1024                         # 嵌入维度
RERANKER_MODE=api                                 # api（云端）或 local（本地 GPU）
RERANKER_API_MODEL=qwen3-rerank                  # API 模式下 reranker 模型名
PORT=8888                                        # 对外暴露端口
```

### 2. 启动服务

```bash
docker compose up -d --build
```

首次构建需要下载基础镜像 + Python 依赖 + reranker 模型（~2.2 GB），约 5-10 分钟。

### 3. 验证启动

```bash
# 等待后端就绪（API 模式 ~10s，local 模式 ~90s）
curl http://localhost:${PORT:-8888}/api/health
# 期望: {"status":"ok"}
```

### 4. 导入文档

```bash
# 导入单个文件
curl -X POST http://localhost:${PORT:-8888}/api/ingestion \
  -H "Content-Type: application/json" \
  -d '{"source_path": "/app/samples/rfc/rfc2328-ospfv2.txt"}'

# 导入目录下全部文档
for f in /app/samples/rfc/*.txt /app/samples/cisco/*.md /app/samples/linux/*.md; do
  curl -s -X POST http://localhost:${PORT:-8888}/api/ingestion \
    -H "Content-Type: application/json" \
    -d "{\"source_path\": \"$f\"}"
done
```

### 5. 问答

```bash
curl -X POST http://localhost:${PORT:-8888}/api/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "OSPF DR 选举规则是什么？"}'
```

或直接在浏览器打开 `http://localhost:${PORT:-8888}/` 使用对话 UI。

---

## 架构

```
                    ┌─────────────┐
                    │   Nginx     │ :${PORT}
                    │   :80       │
                    └──────┬──────┘
                           │
                 ┌─────────┴─────────┐
                 │                   │
            /api/* →             / → 前端静态文件
                 │                   │
          ┌──────┴──────┐     ┌──────┴──────┐
          │  Backend     │     │  Frontend   │
          │  FastAPI     │     │  React      │
          │  :8000       │     │  (构建产物) │
          └──────┬──────┘     └─────────────┘
                 │
          ┌──────┴──────┐
          │  PostgreSQL  │
          │  ParadeDB   │
          │  :5432      │
          └─────────────┘

          ─── internal 网络 ───
```

**三容器架构**：
- **nginx:alpine** — 统一入口，前端静态文件 + `/api/` 反代后端
- **python:3.12-slim** — FastAPI 后端 + reranker 模型
- **paradedb:v0.24.1-pg17** — PostgreSQL + pgvector + pg_search

所有服务在 `internal` 网络中通信，仅 nginx 暴露端口到宿主机。

---

## Reranker 模式

| 模式 | 环境变量 | 启动时间 | 问答延迟 | 要求 |
|------|---------|---------|---------|------|
| **api**（推荐） | `RERANKER_MODE=api` | ~10s | ~6s | DashScope API Key |
| **local** | `RERANKER_MODE=local` | ~90s | CPU 80s+ / GPU <2s | GPU + CUDA 推荐 |

`api` 模式使用阿里百炼 `qwen3-rerank` 云端推理，不依赖本地 GPU，适合开发和演示环境。
`local` 模式使用 `bge-reranker-v2-m3` 本地推理，GPU 下性能最佳，CPU 下不推荐。

---

## GPU 支持

如需本地 GPU 推理（RERANKER_MODE=local）：

```bash
# 1. 确保宿主机已安装 NVIDIA 驱动 + nvidia-container-toolkit
nvidia-smi  # 验证 GPU 可用

# 2. 构建时启用 CUDA
BUILDKIT_GPU=true docker compose build backend

# 3. docker-compose.yml 中添加 GPU 资源分配
#    backend.services.deploy.resources.reservations.devices:
#      - driver: nvidia
#        count: 1
#        capabilities: [gpu]

# 4. 启动
RERANKER_MODE=local docker compose up -d
```

---

## 数据持久化

| 数据 | 存储方式 | 说明 |
|------|---------|------|
| PostgreSQL 数据 | named volume `pgdata` | `docker compose down` 不会删除，`docker compose down -v` 会删除 |
| 样本文档 | bind mount `./data/samples:ro` | 只读挂载，修改宿主机文件即生效 |

**备份数据库**：
```bash
docker compose exec postgres pg_dump -U rag rag_qa > backup.sql
```

**恢复数据库**：
```bash
cat backup.sql | docker compose exec -T postgres psql -U rag rag_qa
```

---

## 常见问题 FAQ

### Q: 启动后 API 返回 502

后端可能还在启动中（local 模式需 ~90s 加载 reranker 模型）。查看日志：

```bash
docker compose logs backend --tail 20
```

等待 `Uvicorn running on http://0.0.0.0:8000` 出现后再访问。

### Q: 导入文档返回 500

检查 DashScope API Key 是否有效（embedding 调用依赖此 Key）：

```bash
docker compose exec backend python3 -c "
from openai import OpenAI
c = OpenAI(api_key='$(grep DASHSCOPE_API_KEY .env | cut -d= -f2)',
           base_url='https://dashscope.aliyuncs.com/compatible-mode/v1')
r = c.embeddings.create(model='text-embedding-v4', input=['test'], dimensions=1024)
print(f'OK: {len(r.data[0].embedding)} dims')
"
```

### Q: 问答响应很慢（>60 秒）

如果 `RERANKER_MODE=local` 且无 GPU，reranker 在 CPU 上推理极慢（20 pairs ~82 秒）。解决方案：

1. 切换到 API 模式：`.env` 中设置 `RERANKER_MODE=api`
2. 提供 GPU 部署环境
3. 重启服务：`docker compose restart backend`

### Q: 如何重新导入文档

重新导入会自动替换旧数据（级联删除旧 chunks → 插入新 chunks，documents.version 递增）：

```bash
curl -X POST http://localhost:${PORT:-8888}/api/ingestion \
  -H "Content-Type: application/json" \
  -d '{"source_path": "/app/samples/rfc/rfc2328-ospfv2.txt"}'
```

### Q: 如何修改对外端口

修改 `.env` 中的 `PORT` 值，然后重启：

```bash
# .env
PORT=9999

docker compose up -d
```

### Q: 数据库 migration 失败

后端容器启动时自动执行 `backend/migrations/` 下的 SQL 文件。所有 DDL 使用 `IF NOT EXISTS`，幂等执行。如遇问题：

```bash
docker compose logs backend --tail 30 | grep -i migrat
```

### Q: 如何完全重置

```bash
docker compose down -v   # 停止容器 + 删除数据卷
docker compose up -d      # 重新启动（空数据库）
```

### Q: 样本文档如何添加

将文档放入 `data/samples/` 目录（按来源分子目录），然后通过 API 导入：

```bash
# 容器内路径是 /app/samples/
curl -X POST http://localhost:${PORT:-8888}/api/ingestion \
  -H "Content-Type: application/json" \
  -d '{"source_path": "/app/samples/your-category/your-file.md"}'
```

---

## 端口与网络

| 服务 | 内部端口 | 宿主机暴露 | 说明 |
|------|---------|-----------|------|
| nginx | 80 | `${PORT:-8888}` | 唯一对外入口 |
| backend | 8000 | 无 | 仅内部网络 |
| postgres | 5432 | 无 | 仅内部网络 |
