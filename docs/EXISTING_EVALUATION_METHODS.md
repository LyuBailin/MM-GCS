# 已实现的评估方法文档

本文档整理了当前 RAG 检索系统中已实现的评估方法，包括四个主要脚本的功能、指标和使用方式。

## 目录

1. [评估脚本概览](#评估脚本概览)
2. [evaluate_retrieval.py - 检索质量评估](#evaluate_retrievalpy---检索质量评估)
3. [evaluate_rag_pipeline.py - 全流程评估](#evaluate_rag_pipelinepy---全流程评估)
4. [ablation_study.py - 消融研究](#ablation_studypy---消融研究)
5. [run_full_evaluation.py - 完整评估流程](#run_full_evaluationpy---完整评估流程)
6. [评估指标汇总](#评估指标汇总)
7. [使用说明](#使用说明)

---

## 评估脚本概览

| 脚本 | 功能 | 主要指标 | 依赖 LLM |
|------|------|----------|----------|
| `evaluate_retrieval.py` | 检索质量评估（离线） | Precision@k, Recall@k, MAP, MRR, nDCG | 否 |
| `evaluate_rag_pipeline.py` | 端到端 RAG 全流程评估 | 检索 + 分期 + 推理质量 | 可选 |
| `ablation_study.py` | 消融研究（配置/超参数） | 检索指标对比 | 否 |
| `run_full_evaluation.py` | 完整流程（含报告生成） | 整合上述所有 | 否 |

---

## evaluate_retrieval.py - 检索质量评估

**文件路径**: `scripts/evaluate_retrieval.py`

### 功能说明

这是最基础的检索质量评估脚本，用于评估检索结果的质量，无需调用 LLM。

### 核心功能

1. **数据集检索评估**：直接使用 `data/retrieval_eval.jsonl` 中的 `retrieved_ids` 计算指标
2. **多配置对比**：同时评估 baseline/current/proposed 三种配置
   - **Baseline**: 纯向量检索
   - **Current**: 向量 + BM25 + MMR
   - **Proposed**: 向量 + BM25 + Cross-Encoder + MMR
3. **支持环境变量配置**：
   - `RAG_CANDIDATE_K`: 候选集大小（默认 100）
   - `RAG_DIVERSITY_ALPHA`: MMR 多样性参数（默认 0.3）
   - `RAG_USE_STRUCTURED_TOKENS`: 是否使用结构化 tokens
   - `RAG_STAGE_DIVERSITY_BETA`: 分期多样性参数

### 实现的评估指标

| 指标 | 说明 | 计算函数 |
|------|------|----------|
| Precision@k | 前 k 个结果中的相关文档比例 | `precision_recall_at_k()` |
| Recall@k | 前 k 个结果中检索到的相关文档占总相关文档的比例 | `precision_recall_at_k()` |
| MAP (Mean Average Precision) | 平均精度均值 | `average_precision_at_k()` |
| MRR (Mean Reciprocal Rank) | 平均倒数排名 | `reciprocal_rank()` |
| nDCG@k | 归一化折损累计增益 | `ndcg_at_k()` |

### 数据流程

```
data/retrieval_eval.jsonl
    ↓
load_jsonl()
    ↓
evaluate_query() → 单查询指标
    ↓
evaluate_all() / evaluate_retrieval_configs()
    ↓
outputs/evaluation_results.json
```

### 使用方式

```bash
# 基础用法（使用默认配置）
python scripts/evaluate_retrieval.py

# 带环境变量配置
RAG_CANDIDATE_K=200 RAG_DIVERSITY_ALPHA=0.5 python scripts/evaluate_retrieval.py
```

### 输出文件

- `outputs/evaluation_results.json`: 包含所有配置的评估结果

---

## evaluate_rag_pipeline.py - 全流程评估

**文件路径**: `scripts/evaluate_rag_pipeline.py`

### 功能说明

端到端 RAG 管道评估，包含检索质量、分期准确度和推理质量三个维度。支持两种模式：
- **Lightweight 模式**（默认）：无需 LLM，使用统计投票作为 fallback
- **Full 模式**：需要配置 LLM（尚未完全实现）

### 核心功能

1. **检索质量指标**：同 `evaluate_retrieval.py`
2. **分期准确度指标**：T/N/M 分期准确率、TNM 联合准确率、MAE
3. **推理质量指标**：概念覆盖率、引用数、规则质量评分等
4. **Fallback 机制**：基于相似病例的统计投票进行分期预测

### 实现的评估指标

#### 1. 检索质量（Retrieval Metrics）

| 指标 | 说明 |
|------|------|
| Precision@1/3/5 | 前 k 个结果的精确率 |
| Recall@5 | 前 5 个结果的召回率 |
| MAP | 平均精度均值 |
| MRR | 平均倒数排名 |
| nDCG@5 | 归一化折损累计增益 |

#### 2. 分期准确度（Staging Metrics）

| 指标 | 说明 | 计算方式 |
|------|------|----------|
| T 分期准确率 | 预测 T 分期与真实值一致的比例 | `t_correct / total` |
| N 分期准确率 | 预测 N 分期与真实值一致的比例 | `n_correct / total` |
| M 分期准确率 | 预测 M 分期与真实值一致的比例 | `m_correct / total` |
| TNM 联合准确率 | T/N/M 三者均正确的比例 | `tnm_correct / total` |
| T 分期 MAE | T 分期数值差的绝对值均值 | `mean(abs(pred_t - true_t))` |
| N 分期 MAE | N 分期数值差的绝对值均值 | `mean(abs(pred_n - true_n))` |

#### 3. 推理质量（Reasoning Metrics）

| 指标 | 说明 | Fallback 默认值 |
|------|------|-----------------|
| concept_coverage | 医学概念覆盖率 | 0.5 |
| has_reasoning | 是否包含推理过程 | True |
| citations_count | 引用病例数 | len(retrieved_ids) |
| text_length | 推理文本长度 | len(reasoning) |
| rule_based_score | 规则质量评分（0-8） | 3 |
| medical_correctness | 医学正确性（0-2） | 1 |
| logical_coherence | 逻辑连贯性（0-2） | 1 |
| evidence_sufficiency | 证据充分性（0-2） | 1 |
| clarity | 解释清晰度（0-2） | 0 |

### 关键数据结构

```python
@dataclass
class RetrievalMetrics:
    precision_at_1, precision_at_3, precision_at_5
    recall_at_5
    map_score, mrr, ndcg_at_5

@dataclass
class StagingMetrics:
    t_correct, n_correct, m_correct, tnm_correct
    t_mae, n_mae
```

### 关键函数

| 函数 | 功能 |
|------|------|
| `normalize_stage()` | 标准化分期格式（如 "T3" → 3, "4B" → 5） |
| `compute_retrieval_metrics()` | 计算检索质量指标 |
| `compute_staging_metrics()` | 计算分期准确度指标 |
| `fallback_staging_prediction()` | 基于相似病例统计的 fallback 预测 |
| `evaluate_single_query_lightweight()` | 轻量级单查询评估 |
| `aggregate_results()` | 聚合所有查询结果 |

### 使用方式

```bash
# Lightweight 模式（默认，无需 LLM）
python scripts/evaluate_rag_pipeline.py

# 限制查询数量（用于快速测试）
EVAL_MAX_QUERIES=10 python scripts/evaluate_rag_pipeline.py

# Full 模式（需要 LLM，尚未完全实现）
FULL_MODE=true python scripts/evaluate_rag_pipeline.py
```

### 输出文件

- `outputs/rag_pipeline_evaluation.json`: 全流程评估结果
- `eval_rag_pipeline.log`: 评估日志

---

## ablation_study.py - 消融研究

**文件路径**: `scripts/ablation_study.py`

### 功能说明

全面的消融研究脚本，用于分析不同组件和超参数对检索性能的影响。

### 核心研究类型

#### 1. 端到端配置消融（E2E Configuration Ablation）

测试不同组件组合的效果：

| 配置 | BM25 | Cross-Encoder | MMR | 说明 |
|------|------|---------------|-----|------|
| E2E-Full | ✓ | ✓ | ✓ | 完整系统 |
| E2E-NoCE | ✓ | ✗ | ✓ | 无 Cross-Encoder |
| E2E-NoMMR | ✓ | ✓ | ✗ | 无 MMR 多样性 |
| E2E-NoLLMSelect | ✓ | ✓ | ✓ | 无 LLM 重选 |
| E2E-VectorOnly | ✗ | ✗ | ✗ | 纯向量 |

#### 2. 检索阶段消融（Retrieval Stage Ablation）

测试检索流水线各阶段的贡献：

| 配置 | 说明 |
|------|------|
| Ret-Vector | 仅向量检索 |
| Ret-VS | 向量 + 语义 |
| Ret-All | 向量 + 语义 + 文本 |
| Ret-All+BM25 | 上述 + BM25 重排 |
| Ret-Full | 上述 + MMR |

#### 3. 超参数扫描（Hyperparameter Sweeps）

| 参数 | 扫描范围 | 说明 |
|------|----------|------|
| candidate_k | [20, 50, 100, 200] | 初始检索候选数 |
| diversity_alpha | [0.0, 0.1, 0.3, 0.5] | MMR 多样性权重 |
| llm_pool_k | [5, 10, 20, 30] | LLM 候选池大小 |
| stage_diversity_beta | [0.0, 0.1, 0.3] | 分期多样性权重 |

### 关键函数

| 函数 | 功能 |
|------|------|
| `_compute_retrieved_ids_for_config()` | 为特定配置计算检索结果 |
| `evaluate_config()` | 评估单个配置 |
| `run_e2e_configuration_ablation()` | 运行 E2E 配置消融 |
| `run_retrieval_stage_ablation()` | 运行检索阶段消融 |
| `run_*_sweep()` | 运行各超参数扫描 |
| `print_comparison_table()` | 打印配置对比表 |

### 使用方式

```bash
# 运行完整消融研究
python scripts/ablation_study.py

# 限制查询数量（用于测试）
ABLATION_MAX_QUERIES=10 python scripts/ablation_study.py
```

### 输出文件

- `outputs/ablation_study/ablation_summary_v2.json`: 消融研究汇总结果

---

## run_full_evaluation.py - 完整评估流程

**文件路径**: `scripts/run_full_evaluation.py`

### 功能说明

整合所有评估步骤，生成完整的 Markdown 评估报告。

### 执行流程

```
Step 1: 病理文本相似度分析
    ↓ (pathology_text_similarity.py)
Step 2: 端到端 RAG 管道评估
    ↓ (evaluate_rag_pipeline.py)
Step 3: 生成 Markdown 报告
    ↓
outputs/evaluation_report_v2.md
```

### 生成的报告结构

1. **执行摘要** - 关键指标亮点
2. **全流程 RAG 评估结果**
   - 评估概览
   - 检索质量指标
   - 分期准确度指标
   - 推理质量指标
3. **病理文本相似度分析**
4. **结论与建议**

### 使用方式

```bash
# 运行完整评估流程
python scripts/run_full_evaluation.py
```

### 输出文件

- `outputs/evaluation_report_v2.md`: 完整评估报告（Markdown 格式）
- `outputs/rag_pipeline_evaluation.json`: 管道评估结果
- `outputs/pathology_similarity/similarity_scores.json`: 病理相似度结果

---

## 评估指标汇总

### 检索质量指标

| 指标 | 全称 | 最佳值 | 说明 |
|------|------|--------|------|
| P@1 | Precision@1 | 1.0 | 第 1 个结果的精确率 |
| P@3 | Precision@3 | 1.0 | 前 3 个结果的精确率 |
| P@5 | Precision@5 | 1.0 | 前 5 个结果的精确率 |
| R@5 | Recall@5 | 1.0 | 前 5 个结果的召回率 |
| MAP | Mean Average Precision | 1.0 | 平均精度均值 |
| MRR | Mean Reciprocal Rank | 1.0 | 平均倒数排名 |
| nDCG@5 | normalized Discounted Cumulative Gain | 1.0 | 归一化折损累计增益 |

### 分期准确度指标

| 指标 | 最佳值 | 说明 |
|------|--------|------|
| T 分期准确率 | 100% | T 分期预测正确比例 |
| N 分期准确率 | 100% | N 分期预测正确比例 |
| M 分期准确率 | 100% | M 分期预测正确比例 |
| TNM 联合准确率 | 100% | T/N/M 三者均正确的比例 |
| T 分期 MAE | 0 | T 分期数值差绝对值均值 |
| N 分期 MAE | 0 | N 分期数值差绝对值均值 |

### 推理质量指标

| 指标 | 范围 | 最佳值 | 说明 |
|------|------|--------|------|
| 医学概念覆盖率 | 0-1 | 1.0 | 推理中覆盖的医学概念比例 |
| 包含推理过程比例 | 0-1 | 1.0 | 包含显式推理过程的比例 |
| 平均引用病例数 | ≥0 | - | 推理中引用的相似病例数 |
| 规则质量评分 | 0-8 | 8.0 | 基于规则的推理质量评分 |
| 医学正确性 | 0-2 | 2.0 | 医学内容正确性 |
| 逻辑连贯性 | 0-2 | 2.0 | 推理逻辑连贯性 |
| 证据充分性 | 0-2 | 2.0 | 支持结论的证据充分性 |
| 解释清晰度 | 0-2 | 2.0 | 解释的清晰程度 |

---

## 使用说明

### 快速开始

```bash
# 1. 确保 conda 环境已激活
conda activate cuhk

# 2. 确保评估数据集存在
ls data/retrieval_eval.jsonl

# 3. 如果不存在，先生成评估数据集
python scripts/generate_retrieval_eval_dataset.py

# 4. 运行检索质量评估
python scripts/evaluate_retrieval.py

# 5. 运行全流程评估
python scripts/evaluate_rag_pipeline.py

# 6. 运行完整流程（含报告生成）
python scripts/run_full_evaluation.py
```

### 推荐工作流

1. **开发阶段**：使用 `evaluate_retrieval.py` 快速迭代检索配置
2. **集成测试**：使用 `evaluate_rag_pipeline.py` 验证全流程
3. **参数调优**：使用 `ablation_study.py` 寻找最优配置
4. **最终报告**：使用 `run_full_evaluation.py` 生成完整报告

### 环境变量参考

| 环境变量 | 适用脚本 | 默认值 | 说明 |
|----------|----------|--------|------|
| `RAG_CANDIDATE_K` | evaluate_retrieval.py | 100 | 候选集大小 |
| `RAG_DIVERSITY_ALPHA` | evaluate_retrieval.py | 0.3 | MMR 多样性参数 |
| `RAG_USE_STRUCTURED_TOKENS` | evaluate_retrieval.py | true | 是否使用结构化 tokens |
| `RAG_STAGE_DIVERSITY_BETA` | evaluate_retrieval.py | 0.0 | 分期多样性参数 |
| `EVAL_MAX_QUERIES` | evaluate_rag_pipeline.py | 25 | 限制评估查询数 |
| `FULL_MODE` | evaluate_rag_pipeline.py | false | 是否使用 Full 模式 |
| `ABLATION_MAX_QUERIES` | ablation_study.py | - | 限制消融研究查询数 |

---

## 相关文件

### 输入数据
- `data/retrieval_eval.jsonl`: 评估数据集（含标注的相关病例）

### 输出结果
- `outputs/evaluation_results.json`: 检索质量评估结果
- `outputs/rag_pipeline_evaluation.json`: 全流程评估结果
- `outputs/ablation_study/ablation_summary_v2.json`: 消融研究结果
- `outputs/evaluation_report_v2.md`: 完整评估报告

### 相关文档
- `docs/RAG_RETRIEVAL_EVALUATION_PLAN.md`: 评估计划文档
- `docs/RAG_TECHNICAL_INTERVIEW_GUIDE.md`: 技术面试指南

---

*最后更新: 2026-03-24*
