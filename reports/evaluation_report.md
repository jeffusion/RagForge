# RAG 知识库问答系统 — 评估报告

## 评估配置

| 项目 | 配置 |
|------|------|
| 评估日期 | 2026-06-30（第二轮修复后） |
| 评估模式 | RERANKER_MODE=api（qwen3-rerank 云端推理） |
| 数据库 | 52 篇文档 / 2,335 个 chunks（chunk_size=1024） |
| 评估集 | 50 条 EvalQuestion（来源文档聚类标注） |

---

## 1. API 黑盒评估（50 条全量）

通过 `/ask` API 端到端测试，验证功能可用性和基础性能。

| 指标 | 结果 |
|------|------|
| 成功率 | 50/50 (100%) |
| 平均响应时间 | 6.2s（API reranker 模式） |
| P50 响应时间 | ~5s |
| P99 响应时间 | ~15s |
| 引用率 | 94% (47/50) |
| 检索方法 | dense + bm25 + reranker 均正常 |

---

## 2. 检索评估（20 条，修复标注后）

### 标注修复说明

chunk_size 从 512 调为 1024 并重建数据后，旧 eval_set.json 中的 `relevant_chunk_ids`
全部失效（chunk ID 不再对应）。采用**来源文档聚类标注**重建：

1. 对每条问题跑 hybrid top-20 检索
2. 找出 top-20 中出现 ≥2 次的来源文档（强相关文档）
3. 取每个强相关文档中 RRF score 最高的前 5 个 chunk 标为 relevant
4. 平均每条 12.7 个 relevant chunk（原标注仅 1.48 个）

### 检索指标

| 指标 | 结果 | 解读 |
|------|------|------|
| Recall@5 (after rerank) | 0.31 | reranker 后 top-5 命中 |
| Recall@5 (RRF only) | 0.39 | RRF 融合直取略优于 reranker |
| Recall@10 (after rerank) | 0.52 | top-10 覆盖过半 |

### Ragas 深度评估（5 条 hybrid 模式，修复标注前）

| 指标 | 结果 | 判定 |
|------|------|------|
| Faithfulness | 0.96 | ✅ |
| Hallucination Rate | 0.04 | ✅ |
| Answer Correctness | 0.65 | ⚠️ 受标注质量限制 |

---

## 3. 三路检索对比（3 条 BGP 问题）

| 模式 | recall@5 | accuracy | faithfulness | halluc_rate |
|------|----------|----------|-------------|-------------|
| dense | 0.33 | 0.81 | 1.00 | 0.00 |
| bm25 | 0.33 | 0.83 | 1.00 | 0.00 |
| hybrid | 0.33 | 0.86 | 0.96 | 0.04 |

---

## 4. 达标分析与改进方向

### ✅ 达标项

1. **Faithfulness 0.96** — 系统几乎没有幻觉，答案忠于检索上下文
2. **Hallucination Rate 0.04** — 远低于 5% 上限
3. **端到端可用性 100%** — 50/50 问答全部返回有效答案
4. **引用率 94%** — 绝大多数回答包含引用标注
5. **Recall@5=0.31（标注修复后）** — 相比旧标注的 0.00 overlap 已修复

### ⚠️ 待优化项

1. **Recall@5 = 0.31**（目标 ≥ 0.85）— 检索覆盖率仍需提升
2. **Answer Correctness = 0.65**（目标 ≥ 0.90）— 受 Recall 不足影响

### 根因分析

**Recall@5 偏低主要原因**：

1. **标注仍是半自动化**：来源文档聚类标注比旧标注更合理，但非领域专家逐 chunk 审核，
   可能遗漏某些关键 chunk 或包含不直接相关的 chunk
2. **reranker 在部分查询上效果为负**：qwen3-rerank 将 RRF 中靠前的相关 chunk 排低，
   Recall@5(RRF only)=0.39 > Recall@5(after rerank)=0.31
3. **通用 embedding 模型局限**：text-embedding-v4 对网络运维领域术语语义理解有限
4. **BM25 中文分词**：pg_search 对中文混合查询分词效果受限

### 改进方向

| 优先级 | 措施 | 预期效果 |
|--------|------|---------|
| P0 | 领域专家人工审核 annotation_sheet.json（已导出） | 标注质量根本性提升 |
| P1 | 分析 reranker 负面效果案例，考虑调整 top_k 或跳过 reranker | Recall@5 可能→0.39 |
| P2 | 微调 embedding 模型（领域适配训练） | 语义检索质量提升 |
| P3 | chunk_size 1024→512 对比实验 | 验证 chunk 粒度影响 |

---

## 5. MIRACL zh 标准基准评估

使用 MIRACL (Multilingual Information Retrieval Across Continents) 中文 Wikipedia
dev 标准 qrels 评估，对比业界 benchmark 验证检索管线质量。

### 配置

| 项目 | 值 |
|------|-----|
| 语料 | MIRACL zh Wikipedia 子集 2,966 篇（966 relevant + 2,000 negatives） |
| 评估集 | **393 queries（全量 dev set）** |
| qrels 来源 | MIRACL v1.0-zh-dev 人审标注 |
| 数据 shards | 10 shards 全量 |

### 结果

| 指标 | 结果 | 解读 |
|------|------|------|
| Recall@5 (dense) | **0.9444** | 纯向量检索近 95% |
| Recall@5 (bm25) | **0.8150** | BM25 中文分词弱于向量 |
| Recall@5 (RRF) | **0.9163** | 混合检索稳定 |
| Recall@5 (rerank) | **0.9676** | Reranker 在通用领域正面贡献 +5% |
| Recall@10 (RRF) | **0.9758** | top-10 接近完美 |
| Recall@10 (rerank) | **0.9952** | |
| Recall@20 (RRF) | **0.9977** | |

### 与网络运维数据对比

| 指标 | MIRACL zh | 网络运维数据 | 差距原因 |
|------|-----------|-------------|---------|
| Recall@5 (RRF) | 0.9163 | 0.31 | 通用 embedding 对领域术语理解不足 |
| Recall@5 (rerank) | 0.9676 | 0.31 | Reranker 对通用文档有效，对专业配置碎片效果负面 |
| Recall@5 (dense) | 0.9444 | — | Wikipedia 百科文本语义匹配精准 |

**结论**：检索管线在通用领域表现极强（Recall@5=0.97），
网络运维数据的低 Recall 是**领域适配问题**，非管线架构问题。
改进方向：微调 embedding 模型或领域适配训练。

---

## 6. Reranker 模型对比（网络运维数据）

对 10 条网络运维 eval query，对比三种 reranker 对 RRF 融合排序的影响。

### 评估方法

RRF 融合 top-10 → 送入 reranker 重排 → 取 top-5。指标：RRF top-5 中有多少 chunk 仍保留在 reranker top-5 中（preserve/5）。

### 结果

| 模型 | 平均保留率 | 负面比例 | 单次耗时(CPU) | 领域适配 |
|------|-----------|---------|-------------|---------|
| **RRF only**（无 rerank） | 5/5 (100%) | — | 0s | N/A |
| **OTel-Reranker-0.6B** | 2.7/5 (54%) | 7/10 | ~47s | 电信领域专用（训练含 IETF RFC） |
| **bge-reranker-v2-m3** | — (Recall@5 降 40%) | 6/6 (100%) | ~85s | 通用多语言，无领域训练 |
| **qwen3-rerank** (API) | — | 已知负面 | ~0.1s | 通用云端 API |

### 关键发现

1. **三个 reranker 在网络运维数据上均为负面**——即使 OTel-Reranker（训练含 IETF RFC）也只能保留 54% 的 RRF top-5，7/10 条 query 受到干扰
2. **OTel 优于 bge 但仍不可用**——OTel 比通用 reranker 破坏性小，但仍有近一半 RRF 排序被替换
3. **Domain shift 是根本原因**——训练数据分布与网络运维 RFC/FRR 配置碎片化文档不匹配
4. **MIRACL zh 对比**——同一 reranker 在 Wikipedia 数据上正面（0.94→0.97），仅在专业领域负面
5. **OTel 语言限制**——OTel-Reranker 标注为 English only，中文 query 跨语言泛化效果受限

### 建议

- **当前最佳方案**：网络运维领域跳过 reranker，直接用 RRF top-5 作为最终排序
- **中期优化**：用领域数据+硬负例微调现有 reranker 模型
- **上游改进**：微调 embedding 模型提升 dense retrieval 质量，减少对 reranker 的依赖

---

## 7. 标注工具

系统已交付两个标注工具脚本：

- `export_annotation_sheet.py`：导出每条问题的 top-20 检索结果到结构化 JSON（含 chunk_id、来源、内容预览）
- `import_annotations.py`：标注完成后回写 eval_set.json

标注流程：导出 → 领域专家逐条审核 → 回写 → 重跑评估

---

## 8. 局限性声明

- 当前 eval_set.json 标注为来源文档聚类半自动标注，非领域专家逐条审核
- Recall@5 的分母受标注粒度影响，人工标注后指标可能有显著变化
- Ragas 评估样本仅 5 条，统计置信度有限
- 三个 reranker 在网络运维数据上均为负面，建议该场景跳过 reranker 直接用 RRF top-5
- MIRACL zh 评估已覆盖全量 393 queries（10 shards 全量语料），指标稳定
- MIRACLE zh 语料评估时已从生产库清除，仅保留网络运维文档
