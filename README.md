# RagForge — RAG 知识库问答系统

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111.0-009688.svg)](https://fastapi.tiangolo.com/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-17-316192.svg)](https://www.postgresql.org/)
[![pgvector](https://img.shields.io/badge/pgvector-0.8.x-blue.svg)](https://github.com/pgvector/pgvector)
[![React](https://img.shields.io/badge/React-18-61DAFB.svg)](https://react.dev/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED.svg)](https://www.docker.com/)
[![DeepSeek](https://img.shields.io/badge/DeepSeek-v4_Flash-0052CC.svg)](https://www.deepseek.com/)
[![DashScope](https://img.shields.io/badge/DashScope-Alibaba_Cloud-FF6600.svg)](https://help.aliyun.com/zh/dashscope/)

## 项目概述

RagForge 是一个企业级 RAG（检索增强生成）知识库问答系统，专为解决通用领域与特定垂直领域（如网络运维、电信标准）下的高精度知识检索与智能问答而设计。系统采用混合检索（Dense + BM25）与双模重排（Local/API Reranker）架构，在通用评测集（MIRACL zh）上实现了 Recall@5 = 0.9676 的极高召回率，并针对垂直领域中的“领域偏移（Domain Shift）”与“CPU 推理瓶颈”提供了生产级的工程解决方案。

---

## 项目演示

<table>
  <tr>
    <td align="center"><b>💬 智能问答（流式输出 + 引用标注）</b></td>
    <td align="center"><b>📋 引用详情面板</b></td>
  </tr>
  <tr>
    <td><img src="docs/screenshots/chat.png" alt="智能问答" width="400"/></td>
    <td><img src="docs/screenshots/citation.png" alt="引用详情" width="400"/></td>
  </tr>
  <tr>
    <td align="center"><b>📚 知识库管理</b></td>
    <td align="center"><b>📄 文档详情与 Chunk 列表</b></td>
  </tr>
  <tr>
    <td><img src="docs/screenshots/knowledge.png" alt="知识库管理" width="400"/></td>
    <td><img src="docs/screenshots/document-detail.png" alt="文档详情" width="400"/></td>
  </tr>
</table>

---

## 核心挑战与解决方案

### 挑战 1: 混合检索架构设计

* **问题背景**: 纯向量检索（Dense Retrieval）依赖语义相似度，在面对特定术语、设备型号、RFC 协议编号等精确匹配场景时表现较差；而纯关键字检索（BM25）无法理解同义词和上下文语义，导致召回率受限。
* **解决方案**: 采用双路混合检索架构。
  * **Dense 向量检索**: 基于阿里 DashScope `text-embedding-v4`（1024维），使用 PostgreSQL 的 `pgvector` 插件进行 HNSW 索引加速。
  * **稀疏检索 (BM25)**: 使用 PostgreSQL 的 `pg_search` 插件（基于 ParadeDB）实现原生、高性能的真 BM25 检索，避免引入独立的 Elasticsearch 服务，降低系统复杂度。
  * **混合融合 (RRF)**: 使用倒数排名融合（Reciprocal Rank Fusion, RRF）算法对两路检索结果进行无监督融合。
  * **重排 (Reranking)**: 引入 Cross-Encoder 架构的 Reranker 对融合结果进行二次精排，最大化 Top-K 召回精度。
* **量化效果**: 在中文 Wikipedia 标准评测集 **MIRACL zh**（393 queries）上，该架构表现出极高的检索质量：
  * 纯向量检索 Recall@5 为 **0.9444**
  * 纯 BM25 检索 Recall@5 为 **0.8150**
  * RRF 融合后 Recall@5 为 **0.9163**，Recall@10 达到 **0.9758**，Recall@20 达到 **0.9977**
  * 经过 Reranker 重排后，Recall@5 提升至 **0.9676**（相比 RRF 提升 5.13%），Recall@10 达到 **0.9952**。这证明了混合检索与重排管线在通用领域的卓越性能。

### 挑战 2: Reranker 领域偏移 (Domain Shift)

* **问题背景**: 在网络运维垂直领域（包含 Cisco/Juniper 配置、FRR 路由协议、IETF RFC 等碎片化、高度专业化文档）进行评测时，发现引入通用的 Reranker 反而导致检索质量严重下滑。
  * 评估数据显示，在 50 个网络运维真实 Query 下，RRF 融合直取的 Recall@5 为 **0.39**，而经过 Reranker 重排后的 Recall@5 降低至 **0.31**（下滑 20.5%），Recall@10 为 **0.52**。
  * 在 10 个网络运维 Query 的 Reranker 横向对比中，通用多语言模型 `bge-reranker-v2-m3` 导致 Recall@5 降低 **40%**，6/6 的 Query 产生负面重排；即使是针对电信领域预训练（包含 IETF RFC 数据）的 `OTel-Reranker-0.6B`，其 Top-5 保留率也仅为 **54%**（2.7/5），且在 7/10 的 Query 上表现为负面干扰；云端 `qwen3-rerank` API 同样表现出已知的负面重排效果。
* **根因分析**: 垂直领域的“领域偏移（Domain Shift）”。通用 Reranker 的训练数据未覆盖高度碎片化的网络配置、私有协议命令行及 RFC 规范，导致其交叉注意力机制在计算专业术语与上下文的相关性时产生偏差，将真正相关的 chunk 排在了后面。
* **解决方案**:
  * **双模重排策略 (Dual-Mode Reranking)**: 系统设计了 `RERANKER_MODE=api/local` 环境变量，支持动态切换云端 API 与本地模型。
  * **领域自适应路由 (Domain-Adaptive Routing)**: 针对网络运维等高度专业、未经过微调的垂直领域，实施“跳过重排”策略，直接采用 RRF 融合的 Top-5 结果作为上下文，从而规避 Reranker 的负面干扰，使 Recall@5 恢复至 **0.39** 的基线水平。
  * **微调路线规划**: 在 `docs/roadmap.md` 中规划了路线 B，通过构建领域标注数据集，对 `OTel-Reranker-0.6B` 进行硬负例微调，以实现垂直领域的正向重排。

### 挑战 3: CPU 推理瓶颈 (CPU Inference Bottleneck)

* **问题背景**: 在无 GPU 加速的 CPU 环境下部署时，本地运行 `bge-reranker-v2-m3`（568M 参数）面临严重的计算瓶颈。
  * 对 20 个 Document-Query 对进行重排耗时高达 **~82s**。
  * 导致系统冷启动后的第一问（Cold Start）响应时间高达 **~105s**。
  * 即使是简单的问候语（Simple Greeting），由于触发了检索与本地重排管线，响应时间也高达 **142s**，严重影响用户体验。
* **解决方案**:
  * **云端 API 旁路加速 (Cloud API Bypass)**: 引入云端 `qwen3-rerank` API（单次查询耗时仅 **~100ms**），通过 `RERANKER_MODE=api` 环境变量进行一键切换。
  * **极速启动优化**: 切换至 API 模式后，本地无需加载数百兆的重排模型，系统启动时间从 **~90s** 缩短至 **~10s**。
* **量化效果**:
  * 简单问候语响应时间从 **142s** 骤降至 **4.7s**（实现 **30倍** 的极致加速）。
  * 冷启动首问响应时间从 **~105s** 缩短至 **~5s**。
  * 在 50 个 Query 的端到端测试中，API 成功率达到 **100%**（50/50），平均响应时间稳定在 **6.2s**（含 LLM 生成时间），P50 响应时间约 **5s**。

### 挑战 4: 评估数据质量与标注瓶颈

* **问题背景**: 传统的 RAG 评估依赖 GPT 自动生成的标注，但生成的数据极其稀疏（每个问题仅标注 1-2 个相关 chunk）。当系统调整 `chunk_size`（如从 512 调至 1024）并重建索引后，原有的 chunk ID 映射全部失效，导致评估无法进行。
* **解决方案**:
  * **检索辅助标注工具链 (Retrieval-Assisted Annotation Pipeline)**: 开发并交付了 `export_annotation_sheet.py` 与 `import_annotations.py` 脚本。系统自动跑完 Hybrid 检索并导出 Top-20 候选 chunk，由领域专家进行高效的逐 chunk 审核标注（Y/N），最后回写至 `eval_set.json`。
  * **来源文档聚类标注法 (Source Document Clustering)**: 在专家审核前，采用半自动聚类算法：对每个 Query 运行 Hybrid 检索，找出 Top-20 中出现 ≥2 次的强相关来源文档，取这些文档中 RRF 得分最高的前 5 个 chunk 标为 relevant。
* **量化效果**:
  * 标注密度大幅提升：平均每个 Query 的相关 chunk 数量从 **1.48个** 提升至 **12.7个**，彻底解决了标注稀疏问题。
  * 基于高质量标注，使用 Ragas 评测套件对系统进行了端到端深度评估，测得系统的 **Faithfulness（忠实度）达到 0.96**，**Hallucination Rate（幻觉率）仅为 0.04**，**Answer Correctness（回答准确率）为 0.65**（受限于上游检索召回率，已在 Roadmap 中规划微调方案）。

### 挑战 5: 高级分块策略实现

* **问题背景**: 传统 RAG 系统使用固定长度分块 + token 级重叠（overlap），存在三大缺陷：① 句子被截断破坏语义完整性；② 重叠文本跨越标题边界污染上下文；③ 检索命中的碎片化 chunk 缺乏文档级上下文，导致 LLM 无法生成高质量回答。
* **解决方案**: 实现四项生产级分块增强策略。
  * **Parent Document / Small-to-Big**: 两遍分块——先生成大粒度父块（parent_chunk_size=2048），再拆分为小粒度叶块（chunk_size=512）用于精确检索；检索命中叶块后扩展到父块提供给 LLM，兼顾检索精度与上下文完整性。Dense 和 BM25 检索限定 `chunk_role='leaf'`，Rerank 后自动扩展。
  * **Contextual Retrieval (Anthropic)**: 入库时对每个叶块调用 LLM 生成 2-3 句上下文前缀（context_prefix），拼接后同时参与 embedding 和 BM25 索引，使检索能捕获文档级语义而非仅局部文本。按 Anthropic 实验结果，top-20 retrieval failure 可下降 **35-67%**。
  * **句子级 Overlap + 标题边界隔离**: 重叠从 token 级改为句子级，避免句子截断；在标题边界重置 overlap 上下文，消除跨章节污染。
  * **语义元数据标注**: 自动从 chunk 内容提取协议实体（OSPF/BGP/RFC 等）、主题分类（ospf/bgp/mpls 等）和文档类型（rfc/config/tutorial 等），写入 chunk metadata，支持后续细粒度检索过滤。

---

## 技术架构

```mermaid
flowchart TD
    subgraph Frontend [前端展示]
        UI[Web UI / React]
    end

    subgraph Backend [后端服务 - FastAPI]
        API[API 路由 /ask]
        
        subgraph Ingestion [知识库导入管线]
            Parser[文档解析器 - 支持 MD, TXT, PDF, HTML, HTM, DOCX, PPTX]
            Chunker[递归分块器 - Parent Doc + Sentence Overlap + Contextual Retrieval + 语义元数据]
            Embedder[向量生成 - text-embedding-v4]
        end

        subgraph RAG_Pipeline [RAG 核心检索与生成管线]
            QR[查询改写 / RAG-Fusion - DeepSeek v4 Flash]
            
            subgraph Retrieval [双路混合检索]
                Dense[向量检索 - pgvector HNSW]
                Sparse[稀疏检索 - pg_search BM25]
            end
            
            RRF[混合融合 - RRF 算法]
            
            subgraph Rerank_Module [双模重排模块]
                R_Mode{RERANKER_MODE}
                LocalR[本地重排 - bge/OTel CPU推理]
                APIR[云端重排 - qwen3-rerank API]
                SkipR[跳过重排 - 垂直领域自适应]
            end
            
            Context[上下文组装与引用标注]
            LLM[答案生成 - DeepSeek v4 Flash]
        end
    end

    subgraph Database [数据存储 - PostgreSQL]
        PG[(PostgreSQL 17)]
        PGV[pgvector 插件]
        PGS[pg_search 插件]
    end

    %% 数据流向
    UI -->|发起提问| API
    API -->|1. 查询改写| QR
    QR -->|2. 检索请求| Dense & Sparse
    
    %% 数据库交互
    Dense -->|向量相似度检索| PGV
    Sparse -->|全文检索| PGS
    PGV & PGS -->|返回候选 chunks| RRF
    
    %% 重排流向
    RRF -->|3. 融合排序| R_Mode
    R_Mode -->|local| LocalR
    R_Mode -->|api| APIR
    R_Mode -->|skip| SkipR
    
    LocalR & APIR & SkipR -->|4. 最终 Top-K| Context
    Context -->|5. 提示词组装| LLM
    LLM -->|6. 流式回答与引用| UI

    %% 导入流向
    Docs[54篇原始文档] --> Parser
    Parser --> Chunker
    Chunker --> Embedder
    Embedder -->|写入向量与文本| PG
```

---

## 性能指标

### 1. MIRACL zh 标准基准评估 (393 Queries, Wikipedia)

| 检索模式 | Recall@5 | Recall@10 | Recall@20 |
| :--- | :---: | :---: | :---: |
| 纯向量检索 (Dense) | 0.9444 | - | - |
| 纯关键字检索 (BM25) | 0.8150 | - | - |
| 混合检索 (RRF) | 0.9163 | 0.9758 | 0.9977 |
| 混合检索 + 重排 (Rerank) | **0.9676** | **0.9952** | - |

### 2. 网络运维垂直领域评估 (50 Queries, 真实文档)

| 评估指标 | 评测结果 | 评测说明 |
| :--- | :---: | :--- |
| 混合检索直取 Recall@5 (RRF only) | **0.39** | 垂直领域基线召回率 |
| 重排后 Recall@5 (after rerank) | **0.31** | 通用 Reranker 产生负面干扰，导致召回率下降 20.5% |
| 重排后 Recall@10 (after rerank) | **0.52** | Top-10 覆盖率 |
| 答案忠实度 (Faithfulness) | **0.96** | 答案完全基于检索上下文，无幻觉 |
| 幻觉率 (Hallucination Rate) | **0.04** | 远低于 5% 的生产级安全线 |
| 回答准确率 (Answer Correctness) | **0.65** | 受限于上游检索召回率 |
| API 问答成功率 | **100% (50/50)** | 50 次端到端测试无一失败 |
| 平均响应时间 (Avg Response Time) | **6.2s** | 采用 API 重排模式下的端到端耗时 |

### 3. Reranker 模型对比 (网络运维领域, 10 Queries)

| 重排模型 | 平均保留率 (Preserve@5) | 负面重排比例 | 单次重排耗时 (CPU) | 领域适配情况 |
| :--- | :---: | :---: | :---: | :--- |
| **RRF only** (无重排) | 5/5 (100%) | 0% (基线) | 0s | 垂直领域推荐模式 |
| **OTel-Reranker-0.6B** | 2.7/5 (54%) | 7/10 (70%) | ~47s | 电信领域专用，包含 IETF RFC 训练 |
| **bge-reranker-v2-m3** | Recall@5 降低 40% | 6/6 (100%) | ~85s | 通用多语言模型，无领域微调 |
| **qwen3-rerank** (API) | 产生负面重排 | 已知负面 | ~0.1s | 通用云端 API |

### 4. 运行性能对比 (CPU 环境)

| 性能指标 | 本地重排模式 (bge CPU) | 云端 API 重排模式 (qwen3) | 性能提升 |
| :--- | :---: | :---: | :---: |
| 20个候选对重排耗时 | ~82s | ~100ms | **820倍加速** |
| 服务启动耗时 | ~90s | ~10s | **9倍加速** |
| 冷启动首问耗时 | ~105s | ~5s | **21倍加速** |
| 简单问候语响应时间 | 142s | 4.7s | **30倍加速** |

### 5. 数据规模

| 数据维度 | 规格 / 数量 | 详细说明 |
| :--- | :---: | :--- |
| 原始文档数 | 54 篇 | 涵盖 Cisco, Juniper, Linux, RFC, 开源网络软件等专业文档 |
| 文本分块数 (Chunks) | 2,373 个 | 递归分块 + Parent Doc + 句子级 Overlap |
| 支持文档格式 | 7 种 | MD, TXT, PDF, HTML, HTM, DOCX, PPTX |

---

## 技术栈

| 架构分层 | 核心技术 | 选型依据与版本说明 |
| :--- | :--- | :--- |
| **前端展示** | React + TypeScript + Vite | 现代化单页应用，响应式 UI，支持流式问答渲染 |
| **后端服务** | Python 3.12 + FastAPI | 异步高性能 Web 框架，原生支持流式响应 (SSE) |
| **向量检索** | PostgreSQL 17 + pgvector 0.8.x | 原生向量检索，支持 HNSW 索引，避免引入独立向量库 |
| **全文检索** | PostgreSQL 17 + pg_search 0.24.x | 基于 ParadeDB 的真 BM25 检索，与向量库合二为一 |
| **向量模型** | text-embedding-v4 (DashScope) | 1024 维，国内低延迟、高性价比的商业级 Embedding |
| **重排模型** | qwen3-rerank (API) / bge-reranker-v2-m3 | 双模重排，支持本地 CPU 推理与云端 API 旁路加速 |
| **大语言模型** | DeepSeek v4 Flash | 模型 ID: `deepseek-v4-flash`，1M 上下文，极低推理成本 |
| **容器化部署** | Docker + Docker Compose | 一键启动，使用 `paradedb/paradedb:v0.24.1-pg17` 镜像 |

---

## 快速开始

### 1. 环境准备

确保本地已安装 Docker 和 Docker Compose。

### 2. 配置环境变量

在项目根目录下创建 `.env` 文件（可参考 `backend/.env.example`）：

```env
# 数据库配置
POSTGRES_DB=rag_db
POSTGRES_USER=postgres
POSTGRES_PASSWORD=postgres_secure_pwd
POSTGRES_HOST=db
POSTGRES_PORT=5432

# API Keys
DASHSCOPE_API_KEY=your_dashscope_api_key
DEEPSEEK_API_KEY=your_deepseek_api_key

# Reranker 配置 (api 或 local)
RERANKER_MODE=api
```

### 3. 一键启动

使用 Docker Compose 启动所有服务：

```bash
docker compose up -d
```

启动后，系统会自动运行数据库迁移并初始化 pgvector 与 pg_search 索引。

### 4. 访问系统

* **前端 Web UI**: [http://localhost:8888](http://localhost:8888)（默认端口，可通过 `.env` 中 `PORT` 变量修改）
* **后端 API 文档**: 通过前端统一入口 `/api/docs` 访问

---

## 项目结构

```text
rag-knowledge-qa/
├── backend/                  # 后端服务 (FastAPI)
│   ├── app/
│   │   ├── api/              # API 路由 (问答、文档管理、统计等)
│   │   ├── ingestion/        # 文档摄入（解析、分块、嵌入）
│   │   ├── generation/       # LLM 生成层（流式输出、上下文组装）
│   │   ├── retrieval/        # 检索管线 (Dense, BM25, RRF, Reranker)
│   │   └── evaluation/       # 评估框架与标注工具
│   ├── entrypoint.sh         # 容器启动脚本
│   └── Dockerfile
├── frontend/                 # 前端服务 (React + Vite)
│   ├── src/
│   │   ├── components/       # UI 组件 (聊天窗口、侧边栏等)
│   │   ├── pages/            # 页面 (聊天页、知识库管理页)
│   │   └── App.tsx
│   └── Dockerfile
├── docs/                     # 项目文档
│   ├── architecture.md       # 系统架构设计决策
│   ├── roadmap.md            # 后续优化路线图
│   └── data-model.md         # 数据模型定义
├── reports/                  # 评估报告与基准测试数据
├── nginx/                    # Nginx 反向代理配置
└── docker-compose.yml        # 容器编排定义
```

---

## 评估与基准

系统内置了完整的评估与基准测试框架，支持：
1. **MIRACL zh 标准基准测试**: 运行 `backend/app/evaluation/miracl_adapter.py`，在中文 Wikipedia 标准数据集上评估检索管线。
2. **垂直领域端到端评估**: 运行 `backend/app/evaluation/compare.py`，对比不同检索模式与重排模型在网络运维领域下的表现。
3. **检索辅助标注流程**:
   * 导出待标注数据：`python backend/app/evaluation/export_annotation_sheet.py`
   * 专家审核后导入标注：`python backend/app/evaluation/import_annotations.py`

---

## 后续优化路线图

关于系统在特定垂直领域（如网络运维、电信标准）下的深度适配与优化，请参阅 [docs/roadmap.md](docs/roadmap.md) 中的 **路线 B：领域适配优化**。核心规划包括：
* **B1. 领域路由**: 自动识别 Query 领域，对专业领域跳过 Reranker，直接使用 RRF 结果，消除负面干扰。
* **B2. 领域标注数据集构建**: 使用已交付的标注工具，构建 ≥500 条专业领域标注对。
* **B3. 微调 Reranker**: 基于标注数据对 `OTel-Reranker-0.6B` 进行硬负例微调，实现垂直领域的正向重排。
* **B4. 微调 Embedding 模型**: 提升 Dense 检索对领域术语的理解，解决 Recall@5 = 0.31 的根因。
* **B5. GenEval 端到端评估增强**: 引入 Ragas 完整评估套件，确保评估可信度。

---

## License

[MIT](LICENSE)
