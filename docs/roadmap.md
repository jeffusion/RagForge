# Roadmap

## 当前状态

系统定位为**通用 RAG 平台**（路线A），核心管线已完成：

- 检索管线：Dense + BM25 + RRF 融合，通用领域 MIRACL zh Recall@5=0.97
- 生成管线：DeepSeek v4 Flash + RAG Prompt + 引用标注
- 容器化部署：docker compose 一键启动（nginx + backend + postgres）
- 评估框架：MIRACL zh benchmark + eval_set 50 条 + Ragas 评估

已验证的架构约束：**通用 reranker 在网络运维 RFC/FRR 配置碎片化文档上全部负面**（bge-reranker-v2-m3 -40%、OTel-Reranker-0.6B 54%保留率、qwen3-rerank 同样负面），根因是 domain shift。

---

## 路线B：领域适配优化

当需要将系统深度应用于特定领域（如网络运维、电信标准）时，以下任务可提升检索和生成质量。

### B1. 领域路由（低成本，避免负面干扰）

- **目标**：检测 query 是否属于已适配领域，若属于则跳过 reranker 直接用 RRF top-5
- **实现**：query 分类器（规则/LLM 判断），在 `ask.py` 中根据分类结果决定是否调用 `do_rerank`
- **预期效果**：消除 reranker 负面干扰，Recall@5 恢复到 RRF 基线水平
- **工作量**：~1 天
- **前置条件**：无

### B2. 领域标注数据集构建

- **目标**：构建 ≥500 条领域专业 query-passage 相关性标注对，作为微调训练数据
- **方法**：
  1. 从现有 53 篇文档中挖掘更多领域 query（结合实际运维工单/FAQ）
  2. 使用检索辅助标注流程：hybrid top-20 候选 → 领域专家逐 chunk 标注 Y/N
  3. 生成硬负例对（hard negatives）：相关 query + 不相关但检索命中的 passage
- **标注工具**：已交付 `export_annotation_sheet.py` + `import_annotations.py`
- **工作量**：~25 小时（50 条 × 30 分钟/条），500 条约 250 小时或多人并行
- **前置条件**：领域专家参与

### B3. 微调 Reranker

- **目标**：让 reranker 在领域数据上产生正面重排效果
- **方法**：基于 B2 的标注数据，对现有 reranker 底座（bge-reranker-v2-m3 或 OTel-Reranker-0.6B）做全参数微调
- **参考证据**：OTel 论文表明从通用模型到领域专用，MRR@10 从 ~0.35 跃升到 0.94（delta +0.6）
- **训练配置**：
  - 训练数据：B2 产出的 sentence_0/sentence_1/label 格式
  - 底座选择：OTel-Reranker-0.6B（已有电信领域预训练）优于 bge-reranker-v2-m3
  - 硬负例挖掘：RRF 检索 top-20 中的不相关 passage 作为负样本
- **验证**：微调后在 eval_set 上验证 Recall@5 是否超过 RRF baseline
- **工作量**：~3-5 天（含训练环境搭建、超参调优、评估）
- **前置条件**：B2 完成

### B4. 微调 Embedding 模型

- **目标**：提升 dense retrieval 对领域术语的理解（当前 Recall@5=0.31 的主因）
- **方法**：基于 B2 标注数据，微调 text-embedding-v4 或开源替代（BGE-M3 / OTel-Embedding）
- **注意**：
  - DashScope text-embedding-v4 为闭源 API，不可微调；需切换为开源 embedding 模型
  - OTel-Embedding-300M 已有电信领域预训练，NDCG@10=0.909
  - 微调后需重新计算全量 chunk embeddings（当前 2,373 个）
- **工作量**：~5-7 天
- **前置条件**：B2 完成

### B5. GenEval 端到端评估增强

- **目标**：建立领域专用的端到端评估基准
- **方法**：
  1. 人工审核当前 eval_set 的 50 条 QA，确保 gold_answer 质量
  2. 扩充至 200+ 条（覆盖网络运维各子域：BGP/OSPF/FRR/VPN/QoS）
  3. 引入 Ragas 完整评估套件（Faithfulness + AnswerCorrectness + ContextRelevancy）
- **工作量**：~10 天（含标注 + 自动化评估脚本优化）
- **前置条件**：B2 完成（标注流程已跑通）

---

## 任务依赖关系

```
B1 (领域路由) ────── 独立，随时可做
                       │
B2 (标注数据集) ──────┼── B3 (微调 Reranker)
                       │
                       └── B4 (微调 Embedding) ─── B5 (评估增强)
```

## 优先级建议

1. **B1** — 立即可做，低成本消除 reranker 负面干扰
2. **B2** — 所有后续优化的前置条件，需要领域专家投入
3. **B3** — B2 完成后的下一优先级，性价比最高（OTel 论文 delta +0.6）
4. **B4** — 工作量最大，但解决 Recall@5=0.31 的根因
5. **B5** — 与 B3/B4 并行，确保评估可信度

---

## 相关资源

- OTel-Reranker 模型：`data/model_cache/OTel-Reranker-0.6B/`（已下载，1.2G）
- OTel 项目：https://github.com/farbodtavakkoli/OTel
- OTel-Reranker 数据集：https://huggingface.co/datasets/farbodtavakkoli/OTel-Reranker
- 评估报告：`reports/evaluation_report.md`（含 reranker 三路对比第 6 章）
- 标注工具：`backend/app/evaluation/export_annotation_sheet.py` + `import_annotations.py`
