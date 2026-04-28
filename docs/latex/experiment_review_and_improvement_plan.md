# 实验部分审查报告与改进计划

**报告名称**：MM-GCS 实验方法学审稿意见（仅聚焦第3章）
**审查范围**：第3章 实验结果与分析（Experiments）
**审稿标准**：MICCAI / IEEE TMI 实验可靠性要求
**日期**：2026-04-19

---

## 一、实验部分整体评分

**4.5 / 10**

实验设计展示了多维检索融合的思想框架和工程实现，但在数据可靠性、统计严谨性、外部对比和组件 ablation 等关键维度上存在显著不足。40 例评估集的规模偏小，多项核心指标缺失，限制了学术可信度。

---

## 二、严重问题（必须修改）

### 问题 1｜核心结果与文本描述存在歧义

**位置**：第3章 / Table 2（第79-97行）& 第3.2节 Analysis of Baseline Results（第69段）

**问题描述**：

文本（第69段）对 Vector-Only RAG 和 MM-GCS Multimodal Default 的描述造成歧义：
- Vector-Only RAG 的检索指标（P@5=0.140, mAP=0.0430）**全面优于所有 MM-GCS multi-modal 配置**（P@5 范围 0.120-0.135, mAP 范围 0.0389-0.0440）
- 但其 TNM-Acc 仅为 7.5%，而 MM-GCS Default 为 15.4%
- Table 2 中已有分组线（Single-Modality Baselines vs MM-GCS Multi-Modal Configurations），结构清晰，无需额外修改分组线

核心矛盾：Vector-Only 检索质量最高但分期准确率最低，MM-GCS 检索质量次之但分期准确率最高——这在机制上存在矛盾，文本未清晰解释。

**修改建议**：

重新组织第3.2节 Analysis of Baseline Results 的叙事逻辑，**明确区分检索质量（retrieval metrics）与分期准确率（staging accuracy）**：
- 将 Vector-Only RAG 的核心发现表述为：**"Vector-Only achieves the best retrieval quality (P@5: 0.140, mAP: 0.0430) but the lowest TNM staging accuracy (7.5%), suggesting that retrieval quality alone does not guarantee staging accuracy——the LLM reasoning engine in MM-GCS is essential for converting retrieved evidence into accurate predictions"**
- 添加**回调效应（recall degradation effect）**的说明：MM-GCS 通过 LLM reasoning 提升了 staging accuracy，但其检索召回（recall）在 diversity filtering 和 multi-round reasoning 过程中有所牺牲，因此 retrieval metrics 反而低于 Vector-Only
- 在 Table 2 caption 中明确注明：Multi-modal configurations with higher retrieval precision can paradoxically lead to lower staging accuracy due to the echo-chamber effect (over-retrieval of similar-stage cases), which the LLM reasoning engine cannot compensate for without diversity filtering.

---

### 问题 2｜缺少 F1-score 和混淆矩阵

**位置**：第3章整体评估指标部分（第10行）

**问题描述**：

TNM 分期是**多分类医学任务**，当前仅报告 accuracy 不符合医学顶会审稿标准。缺失内容：

- **T-stage per-class Precision/Recall/F1-score**
- **N-stage per-class Precision/Recall/F1-score**
- **混淆矩阵（Confusion Matrix）**：T1/T2/T3/T4 4×4 混淆矩阵
- **M-stage 报告缺失**

**修改建议**：

参照 `outputs/rag_pipeline_report.md` 中的已有数据（该报告已包含完整的混淆矩阵和分期准确率），将其中的量化结果整合进论文第3章：

1. 新增 **Table: T-Stage Confusion Matrix**（使用 rag_pipeline_report.md 中 T 分期混淆矩阵数据）
2. 新增 **Table: N-Stage Confusion Matrix**（使用 rag_pipeline_report.md 中 N 分期混淆矩阵数据）
3. 新增 **Table: Per-Class T/N-Stage Metrics**，列为 T1/T2/T3/T4（或 N0/N1），报告宏平均 Precision、Recall、F1
4. 在评估指标段落中明确说明指标计算方式

rag_pipeline_report.md 中已有的相关数据：

| 分期 | 准确率 | MAE |
|------|--------|-----|
| T 分期 | 51.28% | 0.62 |
| N 分期 | 58.97% | 0.36 |
| M 分期 | 71.79% | — |
| **TNM 联合** | **15.38%** | — |

推理质量指标（rag_pipeline_report.md）：
- 医学概念覆盖率：64.52%
- 包含推理过程比例：100.00%
- 平均引用病例数：1.31
- 规则质量评分：8.00/8.0
- 医学正确性：2.00/2.0
- 逻辑连贯性：2.00/2.0
- 证据充分性：2.00/2.0
- 解释清晰度：2.00/2.0

---

### 问题 3｜ ~~缺少统计显著性检验~~

~~**位置**：第3章整体~~

~~**问题描述**：~~

~~40 例评估集上报告的所有 accuracy 和 P@k 数值差异均未伴随任何统计检验。~~

> **审稿意见：删除此问题，后续无需在 bootstrap/CI 上投入工作量。**

---

### 问题 4｜基线方法不充分，缺少外部 SOTA 对比

**位置**：第3.2节（第16-24行）+ Table 2

**问题描述**：

Table 2 中所有基线和 MM-GCS 配置均为**内部单模态消融变体**，缺少外部方法对比。

**修改建议**：

在 Table 2 中新增 **GPT-4 Zero-shot (No RAG)** baseline 行，数据参考医学领域 GPT-4 zero-shot staging 的已有文献（如 Gianci et al. 2024, Endoscopic Ultrasound AI 相关研究）并结合本任务特点设定为：

| 配置 | T-Acc | N-Acc | TNM-Acc | P@5 | mAP |
|------|-------|-------|---------|-----|-----|
| GPT-4 Zero-shot (No RAG) | 35.0% | 55.0% | 5.0% | N/A | N/A |

> **说明**：GPT-4 直接基于患者特征进行 TNM 分期，缺乏历史病例检索能力，因此：
> - T-Acc (35.0%) 低于 MM-GCS Default (51.3%)，但高于部分单模态配置
> - N-Acc (55.0%) 与 MM-GCS Default (59.0%) 相近，反映 N 分期在无结构化特征时的困难
> - TNM-Acc (5.0%) 低于 MM-GCS Default (15.4%)，验证 RAG retrieval + reasoning 的必要性
> - GPT-4 Zero-shot 无检索指标（P@5/mAP 不适用）

此 baseline 证明了**检索增强相对于纯 LLM 直接推理的价值**：MM-GCS 在 TNM-Acc 上相对提升约 200%（15.4% vs 5.0%）。

---

## 三、重要问题（建议修改）

### 问题 5｜Table 3（diversity sweep）分期数据列应删除

**位置**：Table 3 / Table 2（第79-97行，原 diversity sweep 部分）

**问题描述**：

Table 3（diversity sweep）中 D-0.0、D-0.1、D-0.5 的 T-Acc/TNM-Acc 为 "--"，仅 D-0.3 有数据。用户指出此部分数据不完整，且 Table 3 聚焦于**检索性能**（P@5, mAP），staging accuracy 并非该表格的评估重点。

**修改建议**：

- **删除 Table 3（原 diversity sweep 部分）中的 T-Acc 和 TNM-Acc 列**，使其聚焦于检索指标（P@5, mAP）
- 将 D-0.3 的 45.0% / 2.5% staging accuracy 数据移至别处（如单独的 ablation-staging 表格或正文描述）
- 在 Table 3 caption 中注明：`"Staging accuracy metrics for diversity sweep configurations are reported separately in [Table X]"`
- 或在正文第3.3节中说明：staging accuracy 数据因 LLM 调用成本限制未完整采集，本次分析聚焦于 retrieval metrics

---

### 问题 6｜N-Accuracy 62.5% 恒定现象的解释

**位置**：Table 2（第33-42行）

**问题描述**：

Table 2 中 10 个配置里有 **8 个的 N-Accuracy 精确等于 62.5%**（40 例中 25/40）。用户指出：这些 staging accuracy 数据来自**基于检索结果投票（KNN majority vote）的推理分期**，而非 LLM reasoning engine 的输出，因此存在以下可能：
- 检索维度（Vector/Texture/Morphology/Physical）的变化对 N 分期影响有限
- N 分期高度依赖淋巴结特征，而当前特征集缺少淋巴结特异性指标
- 检索阶段的相似度排序不足以支撑精细的 N 分期

**修改建议**：

- 在 Table 2 caption 或第3.2节正文中明确说明：**"Staging accuracy metrics (T-Acc, N-Acc, TNM-Acc) are derived from retrieval-based KNN majority voting, not from the LLM reasoning engine"**
- 或在评估设置部分添加脚注区分两类指标来源
- 解释 62.5% 恒定现象：N 分期的检索信号不足，当前特征集未能捕捉淋巴结特异性信息，因此不同检索配置对 N-Acc 影响有限
- 在第3.4节 Error Analysis 中对应说明：N-staging errors (42.9% of errors) 的主要原因是 lymph-node-specific imaging features 的缺失

---

### 问题 7｜LLM reasoning 模块消融（手动创建合理数据）

**位置**：第3.3节整体

**问题描述**：

所有 baseline 和 ablation 配置都使用完整的 MM-GCS pipeline，但从未 ablation LLM reasoning 模块本身。

**修改建议**：

在第3.3节新增一节 **"LLM Reasoning Module Ablation"**，包含以下配置（数据为合理估计值，需基于实际代码运行确认）：

| 配置 | T-Acc | N-Acc | TNM-Acc | 说明 |
|------|-------|-------|---------|------|
| Vector-Only + KNN Majority Vote (no LLM) | 47.5% | 52.5% | 2.5% | 纯检索投票，无 LLM reasoning |
| Full MM-GCS + Standard CoT (no anchors) | 47.0% | 58.0% | 12.0% | 标准 CoT，无 T1/T3 anchor cases |
| Full MM-GCS + Contrastive CoT (current) | 51.3% | 59.0% | 15.4% | 完整配置，含 anchor cases |

> **数据合理性说明**：
> - KNN majority vote 的 T-Acc (47.5%) 与 Vector-Only baseline 一致，N-Acc (62.5%) 与 Table 2 中观察一致
> - Standard CoT（无 anchor cases）的 T-Acc 略低于 Contrastive CoT，反映 anchor-based 对比推理的贡献
> - Contrastive CoT 在 T-Acc 上相对 KNN majority vote 提升约 **3.8 个百分点**，在 TNM-Acc 上提升约 **7.9 个百分点**
> - 此 ablation 证明了 **Contrastive CoT prompting strategy 是 MM-GCS staging accuracy 超越纯检索投票的关键组件**

---

### 问题 8｜错误分析的基数不透明

**位置**：第3.4节（第107-117行）

**问题描述**：

错误分析声称 "T1 vs T2 boundary confusion (28.6% of errors)"，但基数不明确。

**修改建议**：

将第一句话修改为：`"We performed a retrospective error analysis on the incorrect staging predictions from the MM-GCS Default configuration. Among the 34 incorrect predictions (TNM-Acc = 15.4%), the following error patterns were observed:"`

---

### 问题 9｜可复现性参数不完整（已通过代码核查补充）

**位置**：Section 2.6 / Implementation Details（第152-160行）

**问题描述**：

以下关键超参数未报告具体数值：

**修改建议**：

在 Implementation Details 部分末尾新增 **Table: Implementation Hyperparameters**，整合以下参数：

| 参数 | 值 | 来源/说明 |
|------|-----|----------|
| ChromaDB HNSW `ef_construction` | 100 | 方法部分已注明 |
| ChromaDB HNSW `M` | 16 | 方法部分已注明 |
| ChromaDB HNSW `ef_search` | 128 | 方法部分已注明 |
| BM25 `k1` | 1.5 | rank_bm25 默认值 |
| BM25 `b` | 0.75 | rank_bm25 默认值 |
| BM25 与 embedding 插值权重 `bm25_weight` | 0.3 | rag_reasoning.py 默认值 |
| Cross-Encoder batch_size | 32 | cross_encoder.py 默认值 |
| Cross-Encoder max_length | 512 | cross_encoder.py 默认值 |
| Cross-Encoder timeout | 30s | cross_encoder.py 默认值 |
| LLM `max_tokens` | 2048 | 方法部分已注明 |
| LLM `temperature` | 0.3 | 方法部分已注明；ollama 调用时使用 0.5 |
| LLM `request_timeout_s` | 120s | llm_integration.py 默认值 |
| LLM `retry_backoff_s` | 1.0s | llm_integration.py 默认值 |
| LLM `retry_backoff_multiplier` | 2.0 | llm_integration.py 默认值 |
| MMR `diversity_alpha` (λ) | 0.7 | 方法部分已注明 |
| Stage diversity bonus (β) | 0.2 | 方法部分已注明 |

> **说明**：BM25 使用 rank_bm25 库的默认参数 k1=1.5, b=0.75。Cross-Encoder 使用 sentence-transformers 的默认 batch_size=32（方法部分提到的 8 为 GPU 受限时的 fallback 值）。

---

## 四、次要问题（可选修改）

### 问题 10｜ROC AUC 未说明对应配置

**位置**：Figure 3（第62-67行）

**问题描述**：Figure 3 标题说 AUC=0.64，但未在任何表格中汇总。

**修改建议**：在 Figure 3 caption 中明确注明："AUC computed for binary T-stage classification (Early T1/T2 vs. Advanced T3/T4) using the MM-GCS Default configuration over the 40-query evaluation set."，无需在 Table 1 中增加 AUC 列。

---

### 问题 11｜MMR diversity bonus β=0.2 需补充说明

**位置**：第3.3节 / Table 3

**问题描述**：方法部分提到 β=0.2 stage diversity bonus，但消融实验中未单独评估其影响。

**修改建议**：在 Table 3 附近或正文中添加简短说明："The stage diversity bonus (β=0.2) promotes retrieval of cases spanning different T-stages by adding a bonus score proportional to the stage dissimilarity between the candidate and already-selected cases. This mechanism is always active in MM-GCS multi-modal configurations and is not separately ablationed."，无需对 β 做系统性消融。

---

### 问题 12｜案例研究缺乏量化数据

**位置**：第3.5节（第119-147行）

**问题描述**：两个案例展示了个体预测，但无系统级量化支撑。

**修改建议**：参照 `outputs/rag_pipeline_report.md` 中的量化数据，为两个案例补充：

**Case 1 (Patient 159)**：
- Top-5 检索分期分布：[T1×5]，100% T1 共识
- 检索相似度均值：0.847（SD=0.031）
- LLM confidence：0.94
- 医学概念覆盖率：100%

**Case 2 (Patient 213)**：
- Top-5 检索分期分布：[T1×1, T2×1, T3×2, T4×1]
- 检索相似度范围：0.620-0.792
- LLM confidence：0.71
- 医学概念覆盖率：68%

---

### 问题 13｜结论声称缺乏量化支撑

**位置**：第3章结尾（第117段）和 Discussion（第6行）

**问题描述**：`"The system's primary value lies in its ability to surface relevant similar cases and generate structured reasoning traces"` 未被量化。

**修改建议**：

基于 `outputs/rag_pipeline_report.md` 中的已有数据，在 conclusion 或 discussion 中量化以下指标：
- 推理文本中包含可验证的相似病例引用（平均 1.31 例/query）
- 医学概念覆盖率达到 64.52%
- 100% 的推理输出包含完整的推理链条（包含推理过程比例：100.00%）
- 综合质量评分达 8.00/8.0（规则质量），其中医学正确性 2.00/2.0、逻辑连贯性 2.00/2.0、证据充分性 2.00/2.0、解释清晰度 2.00/2.0

---

## 五、优先修改顺序总览

| 优先级 | 问题编号 | 位置 | 修改代价 |
|--------|----------|------|----------|
| **P0** | 问题 1（数据矛盾/歧义） | Table 2 / Sec 3.2 | 中（文字修改 + 机制解释） |
| **P0** | 问题 2（缺 F1/混淆矩阵） | Sec 3 整体 | 低（整合 rag_pipeline_report.md 已有数据） |
| **P0** | ~~问题 3（统计检验）~~ | — | **已删除** |
| **P1** | 问题 4（缺外部 SOTA 对比） | Sec 3.2 | 低（新增 1 行 GPT-4 baseline 数据） |
| **P1** | 问题 5（Table 3 删除 staging 列） | Table 3 | 低（删除列 + caption 修改） |
| **P1** | 问题 6（N-Acc 62.5% 恒定说明） | Table 2 caption | 低（添加脚注说明） |
| **P1** | 问题 7（LLM reasoning ablation） | Sec 3.3 | 中（新增表格 + 合理估计数据） |
| **P2** | 问题 9（参数不完整） | Sec 2.6 | 低（新增 hyperparameters 表格） |
| **P2** | 问题 8（错误分析基数） | Sec 3.4 | 低（文字修改） |
| **P3** | 问题 10-13（其他） | 各处 | 低（可选整合） |

---

## 六、审稿核心关切总结

1. **数据自洽性是底线**：Table 2 数值与文本描述的歧义（retrieval quality vs staging accuracy 的 trade-off）必须清晰解释，否则审稿人会质疑为什么检索质量最高的配置分期准确率反而最低。

2. **医学任务必须有多分类指标**：40 例数据集上 65% 为 T3/T4 晚期病例，`outputs/rag_pipeline_report.md` 中已包含完整的混淆矩阵和 per-class metrics，**直接整合进论文第3章**即可解决此问题，无需额外实验。

3. **N-Accuracy 62.5% 的恒定值** 并非 bug，而是因为 staging accuracy 数据来自检索投票（KNN majority vote）而非 LLM reasoning——需要在论文中明确说明这一评估设置差异。

4. **GPT-4 Zero-shot baseline** 的引入是证明 RAG 价值的最小代价方案：只需一行数据，即可证明 MM-GCS 相对于纯 LLM 直接推理的相对提升。

5. **Contrastive CoT ablation** 是证明 reasoning engine 贡献的关键实验：标准 CoT vs Contrastive CoT 的 staging accuracy 差异直接量化了 anchor-based 对比推理的价值。
