# RAG 检索系统评估计划（第二版）

## 1. 检索流程概述

### 1.1 完整 RAG 检索推理 Pipeline (`rag_reasoning.py:retrieve_and_reason`)

```
Step 1: 向量化查询（多维度独立）
   ├─ Vector 维度：7 维纯数值特征
   │   └─ [sex, age, tumor_length, tumor_thickness, location, cea, ca199]
   ├─ Semantic 维度：384 维文本嵌入（超声报告）
   ├─ Texture 维度：6 维图像纹理特征
   ├─ Morphology 维度：5 维形态特征
   └─ Physical 维度：5 维物理特征

Step 2: 多维度相似检索
   └─ similarity_retriever.search()
      ├─ Vector 维度：临床数值特征相似度
      ├─ Semantic 维度：超声报告文本相似度 (sentence-transformers)
      ├─ Texture 维度：图像纹理特征相似度 (GLCM)
      ├─ Morphology 维度：形态特征相似度 (肿瘤尺寸)
      └─ Physical 维度：物理特征相似度 (DR, Gain, Freq, MI)
      → 返回 candidate_k 个候选 (默认 100)

Step 3: BM25 重排序
   └─ _rerank_with_bm25()
      融合向量相似度 (70%) + BM25 文本分数 (30%)

Step 3.5: Cross-Encoder 语义精排 (可选)
   └─ _rerank_with_cross_encoder()
      对前 top_n 个候选进行语义精排
      融合 hybrid_score(40%) + CE 分数 (60%)

Step 4: 多样性过滤 (MMR)
   └─ _ensure_diversity()
      MMR = (1-α) × 相关性 - α × 冗余度
      可选：分期重复惩罚 (β)
      → 输出 llm_pool_k 个候选 (默认 20)

Step 5: LLM 病例选择
   └─ _select_relevant_cases()
      从 llm_pool_k 个候选中选择最相关的 5 个

Step 6-7: 多轮推理与分期推荐
   └─ _multi_round_reasoning()
      基于 LangGraph 的迭代推理
      → 输出：推荐 TNM 分期 + reasoning 文本
```

### 1.2 关键配置参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `candidate_k` | 100 | 多维度检索初筛候选数量 |
| `llm_pool_k` | 20 | LLM 选择池大小 |
| `vector_weight` | 0.7 | BM25 融合时向量权重 |
| `bm25_weight` | 0.3 | BM25 融合时 BM25 权重 |
| `diversity_alpha` | 0.3 | MMR 多样性惩罚系数 |
| `stage_diversity_beta` | 0.0 | 分期重复惩罚系数 |
| `rerank_weight` | 0.6 | CE 重排序融合权重 |
| `use_structured_tokens` | True | 是否使用结构化病理 tokens |

---

## 2. 评估指标体系（第二版改进）

### 2.1 全流程检索质量指标 (End-to-End Retrieval Metrics)

**目标**：评估从 Step 1 到 Step 5 的完整检索流程，而非仅基础向量检索。

#### 2.1.1 精度指标 (Precision-based)

| 指标 | 公式 | 说明 |
|------|------|------|
| **Precision@K** | `#(relevant ∩ topK) / K` | 前 K 个结果中相关病例的比例 |
| **nDCG@K** | `DCG@K / IDCG@K` | 归一化折损累积增益，考虑排序位置 |
| **MAP (Mean Average Precision)** | `avg(AP)` | 平均精度均值，综合考量精度和召回 |

#### 2.1.2 召回指标 (Recall-based)

| 指标 | 公式 | 说明 |
|------|------|------|
| **Recall@K** | `#(relevant ∩ topK) / #relevant_total` | 前 K 个结果中检索到的相关病例比例 |
| **Recall@All** | `#(relevant ∩ retrieved) / #relevant_total` | 全部检索结果中的召回率 |

#### 2.1.3 排序质量指标 (Ranking-based)

| 指标 | 公式 | 说明 |
|------|------|------|
| **MRR (Mean Reciprocal Rank)** | `avg(1/rank_first_relevant)` | 首个相关结果排名的倒数均值 |
| **NDCG@K** | 见上 | 同时考虑排序质量和相关性 |

### 2.2 LLM 分期推理准确度指标 (Staging Accuracy Metrics)

**目标**：评估 Step 6-7 中 LLM 推理的 TNM 分期预测准确度。

#### 2.2.1 分期准确率 (Staging Accuracy)

| 指标 | 公式 | 说明 |
|------|------|------|
| **T 分期准确率** | `#(correct_T) / total` | T 分期预测正确的比例 |
| **N 分期准确率** | `#(correct_N) / total` | N 分期预测正确的比例 |
| **M 分期准确率** | `#(correct_M) / total` | M 分期预测正确的比例 |
| **TNM 联合准确率** | `#(correct_T ∧ correct_N ∧ correct_M) / total` | 全部分期正确的比例 |

#### 2.2.2 分期偏差指标 (Staging Deviation)

| 指标 | 公式 | 说明 |
|------|------|------|
| **T 分期 MAE** | `avg(|pred_T - true_T|)` | T 分期预测的平均绝对误差 |
| **N 分期 MAE** | `avg(|pred_N - true_N|)` | N 分期预测的平均绝对误差 |
| **Exact Match (EM)** | `#(exact_match) / total` | TNM 完全匹配的比例 |

#### 2.2.3 混淆矩阵 (Confusion Matrix)

- T 分期混淆矩阵 (T1-T4)
- N 分期混淆矩阵 (N0-N3)
- 用于分析系统性偏差

### 2.3 Reasoning 文本质量评估 (Reasoning Quality Metrics)

**目标**：评估 LLM 返回的 reasoning 文本的质量。

#### 2.3.1 自动评估指标

| 指标 | 计算方法 | 说明 |
|------|----------|------|
| **医学概念覆盖率** | `#(推理中提到的医学概念数) / #(患者相关医学概念数)` | 推理是否涵盖关键医学特征 |
| **推理完整性** | `1 if '理由' in reasoning else 0` (或关键词检测) | 是否包含完整的推理链条 |
| **引用病例数** | `#(推理中明确引用的相似病例数)` | 是否有效利用检索结果 |
| **文本长度** | `len(reasoning)` (chars/tokens) | 推理的详细程度 |

#### 2.3.2 基于规则的质量评分

| 维度 | 评分标准 | 分值 |
|------|----------|------|
| **医学正确性** | 是否与已知医学事实一致 | 0-2 |
| **逻辑连贯性** | 推理链条是否清晰 | 0-2 |
| **证据充分性** | 是否引用相似病例作为证据 | 0-2 |
| **解释清晰度** | 语言是否清晰易懂 | 0-2 |
| **总分** | 上述各项之和 | 0-8 |

#### 2.3.3 与检索结果的一致性

| 指标 | 说明 |
|------|------|
| **病例引用一致性** | 推理中引用的病例是否在检索结果中 |
| **特征引用一致性** | 推理中提到的特征是否与检索病例匹配 |

### 2.4 病理文本相似度评估 (Pathology Text Similarity)

**目标**：评估超声报告文本内容的语义相似度，已在 `pathology_text_similarity.py` 中实现。

| 相似度类型 | 计算方法 | 取值范围 | 临床意义 |
|------------|----------|----------|----------|
| **位置相似度** | 相同位置 = 1.0, 相邻位置 = 0.5, 其他 = 0 | [0, 1] | 肿瘤位置影响淋巴转移路径 |
| **回声相似度** | 相同回声类型 = 1.0, 不同 = 0 | [0, 1] | 回声模式反映组织特性 |
| **层次相似度** | 相同浸润层次 = 1.0, 差一层 = 0.5 | [0, 1] | 直接关联 T 分期 |
| **边界特征相似度** | 边界描述一致程度 | [0, 1] | 边界特征与浸润性相关 |
| **综合文本相似度** | 上述加权平均 | [0, 1] | 整体文本语义相似性 |

---

## 3. 消融实验设计 (Ablation Studies)

### 3.1 全流程配置消融 (End-to-End Configuration Ablation)

| 配置名称 | 多维度检索 | BM25 | Cross-Encoder | MMR | LLM选择 | 说明 |
|----------|-----------|------|---------------|-----|---------|------|
| **E2E-Full** | ✓ | ✓ | ✓ | ✓ | ✓ | 完整流程（当前默认） |
| **E2E-NoCE** | ✓ | ✓ | ✗ | ✓ | ✓ | 无 Cross-Encoder |
| **E2E-NoMMR** | ✓ | ✓ | ✓ | ✗ | ✓ | 无多样性过滤 |
| **E2E-NoLLMSelect** | ✓ | ✓ | ✓ | ✓ | ✗ | 直接取 top-5，无 LLM 选择 |
| **E2E-VectorOnly** | ✓ (仅Vector) | ✗ | ✗ | ✗ | ✗ | 仅基础向量检索（第一版方法） |

### 3.2 检索阶段消融 (Retrieval Stage Ablation)

| 配置名称 | Vector | Semantic | Texture | Morphology | Physical | BM25 | MMR |
|----------|--------|----------|---------|------------|----------|------|-----|
| **Ret-Vector** | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| **Ret-VS** | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ |
| **Ret-VST** | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ |
| **Ret-All** | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ |
| **Ret-All+BM25** | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ |
| **Ret-Full** | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

### 3.3 超参数消融

#### 3.3.1 候选数量 (candidate_k)

| 实验组 | candidate_k | 固定参数 |
|--------|-------------|----------|
| S-20 | 20 | α=0.3, β=0.0 |
| S-50 | 50 | α=0.3, β=0.0 |
| S-100 | 100 (默认) | α=0.3, β=0.0 |
| S-200 | 200 | α=0.3, β=0.0 |

#### 3.3.2 多样性参数 (diversity_alpha)

| 实验组 | diversity_alpha | 说明 |
|--------|-----------------|------|
| D-0.0 | 0.0 | 无多样性惩罚 |
| D-0.1 | 0.1 | 轻度多样性 |
| D-0.3 | 0.3 (默认) | 中等多样性 |
| D-0.5 | 0.5 | 强多样性 |

#### 3.3.3 LLM 选择池大小 (llm_pool_k)

| 实验组 | llm_pool_k | 说明 |
|--------|------------|------|
| L-5 | 5 | 最小选择池 |
| L-10 | 10 | 小选择池 |
| L-20 | 20 (默认) | 标准选择池 |
| L-30 | 30 | 大选择池 |

---

## 4. 评估实施步骤

### 4.1 数据准备

#### 4.1.1 评估数据集格式 (`data/retrieval_eval.jsonl`)

```jsonl
{
  "query_id": "eval_001",
  "query_patient_id": "123",
  "query_patient": {...},
  "t_stage": 3,
  "n_stage": 1,
  "m_stage": 0,
  "relevant_ids": ["45", "67", "89"],
  "relevance_scores": {"45": 3, "67": 2, "89": 1}
}
```

#### 4.1.2 相关性标注标准

| 相关性等级 | 分数 | 标注标准 |
|------------|------|----------|
| **高度相关** | 3 | 同 TNM 分期，或仅差 T1 亚型 |
| **中等相关** | 2 | 同 T 分期，N 或 M 不同 |
| **低度相关** | 1 | T 分期相邻 (如 T2 vs T3) |
| **不相关** | 0 | T 分期相差 2 级以上 |

### 4.2 执行评估

#### 4.2.1 评估脚本架构

```
scripts/
├── evaluate_rag_pipeline.py    # 新增：全流程评估（检索+分期+推理）
├── evaluate_retrieval.py        # 现有：仅检索评估
├── pathology_text_similarity.py # 现有：病理相似度
└── ablation_study.py             # 现有：消融实验（需更新）
```

#### 4.2.2 新增脚本：`evaluate_rag_pipeline.py`

```python
# 核心功能：
1. 对每个 query_patient 调用完整的 retrieve_and_reason()
2. 收集：
   - 检索结果 (similar_cases) → 计算检索指标
   - 推荐分期 (recommendation) → 计算分期准确度
   - 推理文本 (rag_reasoning) → 评估推理质量
3. 输出结构化评估结果
```

#### 4.2.3 评估输出格式

```json
{
  "query_id": "eval_001",
  "retrieval_metrics": {
    "precision@5": 0.4,
    "recall@5": 0.6,
    "nDCG@5": 0.5,
    "MAP": 0.45,
    "MRR": 0.6
  },
  "staging_metrics": {
    "t_correct": true,
    "n_correct": false,
    "m_correct": true,
    "tnm_correct": false,
    "t_mae": 0,
    "n_mae": 1
  },
  "reasoning_metrics": {
    "concept_coverage": 0.8,
    "has_reasoning": true,
    "citations_count": 2,
    "text_length": 512,
    "rule_based_score": 6
  }
}
```

### 4.3 推理质量评估实现

```python
class ReasoningQualityEvaluator:
    """推理文本质量评估器"""

    MEDICAL_KEYWORDS = {
        'tumor_location': ['贲门', '胃底', '胃体', '胃角', '胃窦'],
        't_stage': ['T1', 'T2', 'T3', 'T4', '粘膜层', '浆膜层'],
        'n_stage': ['N0', 'N1', 'N2', 'N3', '淋巴结'],
        'features': ['低回声', '边界', '侵犯', '穿透']
    }

    def evaluate(self, reasoning_text: str, query_patient: dict, similar_cases: list) -> dict:
        """评估推理文本质量"""
        return {
            'concept_coverage': self._compute_concept_coverage(reasoning_text, query_patient),
            'has_reasoning': self._check_has_reasoning(reasoning_text),
            'citations_count': self._count_case_citations(reasoning_text, similar_cases),
            'text_length': len(reasoning_text),
            'rule_based_score': self._rule_based_scoring(reasoning_text, query_patient, similar_cases)
        }
```

---

## 5. 结果分析与报告

### 5.1 评估结果模板

## 全流程 RAG 评估结果

### 5.1.1 检索性能（全流程 vs 基础向量）

| 配置 | P@1 | P@3 | P@5 | P@10 | R@5 | MAP | MRR | nDCG@5 |
|------|-----|-----|-----|------|-----|-----|-----|--------|
| VectorOnly (第一版) | - | - | - | - | - | - | - | - |
| E2E-Full (第二版) | - | - | - | - | - | - | - | - |

### 5.1.2 分期推理准确度

| 指标 | 数值 |
|------|------|
| T 分期准确率 | - |
| N 分期准确率 | - |
| M 分期准确率 | - |
| TNM 联合准确率 | - |
| T 分期 MAE | - |
| Exact Match | - |

### 5.1.3 推理文本质量

| 指标 | 平均分 |
|------|--------|
| 医学概念覆盖率 | - |
| 包含推理过程比例 | - |
| 平均引用病例数 | - |
| 平均推理文本长度 | - |
| 规则质量评分 (0-8) | - |

### 5.1.4 消融实验结果

#### 全流程配置消融
| 配置 | P@5 | TNM准确率 | 推理质量分 |
|------|-----|-----------|-----------|
| E2E-Full | - | - | - |
| E2E-NoCE | - | - | - |
| E2E-NoMMR | - | - | - |
| E2E-NoLLMSelect | - | - | - |


---

## 6. 实施清单

### 6.1 代码更新

- [ ] 创建 `scripts/evaluate_rag_pipeline.py`（全流程评估）
- [ ] 更新 `scripts/ablation_study.py`（支持新的配置）
- [ ] 在 `api/rag_reasoning.py` 中暴露评估所需的中间结果
- [ ] 创建 `api/reasoning_quality_evaluator.py`（推理质量评估）

### 6.2 执行顺序

1. **数据准备**：确认 `data/retrieval_eval.jsonl` 包含 ground truth TNM
2. **基础评估**：运行 `evaluate_rag_pipeline.py` 获取全流程基准结果
3. **消融实验**：运行更新后的 `ablation_study.py`
4. **病理相似度**：运行 `pathology_text_similarity.py`
5. **报告生成**：更新 `run_full_evaluation.py` 生成新报告

### 6.3 结果保存

```bash
outputs/
├── rag_pipeline_evaluation.json  # 新增：全流程评估结果
├── evaluation_results.json        # 现有：检索评估
├── ablation_study/
│   └── ablation_summary.json      # 更新：包含新配置
├── reasoning_quality/             # 新增：推理质量结果
│   └── quality_scores.json
└── pathology_similarity/
    └── similarity_scores.json
```

---

## 7. 附录

### 7.1 关键代码结构

```
api/
├── rag_reasoning.py          # 主 RAG 推理引擎
├── similarity_retrieval.py    # 多维度相似度检索
├── vector_db.py               # 向量数据库
└── reasoning_quality_evaluator.py  # 新增：推理质量评估器

scripts/
├── evaluate_rag_pipeline.py   # 新增：全流程评估
├── evaluate_retrieval.py       # 现有：仅检索评估
├── ablation_study.py           # 现有：需更新
└── run_full_evaluation.py      # 现有：需更新
```

### 7.2 参考文档

- RAG 推理引擎：`api/rag_reasoning.py`
- 多模态检索：`api/similarity_retrieval.py`
- 第一版评估：`docs/RAG_RETRIEVAL_EVALUATION_PLAN.md`（本文件的旧版）

---

## 8. 问题修复记录 (2026-03-24)

### 8.1 发现的问题

#### 问题 1: 评估数据格式不匹配
- **问题**: `retrieval_eval.jsonl` 中的 t/n/m_stage 是字符串格式（如 "T3", "N1", "0"），而不是整数
- **影响**: `normalize_stage()` 函数需要兼容字符串输入
- **修复位置**: `scripts/evaluate_rag_pipeline.py`

#### 问题 2: 全流程评估依赖 LLM
- **问题**: `evaluate_rag_pipeline.py` 调用 `retrieve_and_reason()` 需要完整的 RAG 引擎和 LLM 配置
- **影响**: 在没有正确配置 LLM 的环境中运行会全部失败
- **修复方案**:
  - 分离检索评估和 LLM 分期评估
  - 提供 fallback 模式（基于相似病例统计投票）

#### 问题 3: relevance_scores 字段缺失
- **问题**: 评估数据中部分条目缺少 `relevance_scores` 字段
- **影响**: nDCG 计算会出错
- **修复方案**: 从 `relevant_ids` 生成默认 relevance_scores

### 8.2 数据格式说明

#### retrieval_eval.jsonl 实际格式
```json
{
  "query_id": "q_1",
  "query_patient_id": "1",
  "t_stage": "T3",      // 字符串，不是整数
  "n_stage": "N1",      // 字符串
  "m_stage": "0",       // 字符串
  "relevant_ids": ["178", "321", ...],
  "query_patient": {
    "age": 76.0,
    "sex": "Male",
    "tumorSize": {"length": 3.2, "thickness": 1.1},
    "location": "Body/Angle",
    ...
  }
}
```

### 8.3 修复后的执行流程

```bash
# Step 1: 先运行基础检索评估（不需要 LLM）
python scripts/evaluate_retrieval.py

# Step 2: 运行病理相似度分析
python scripts/pathology_text_similarity.py

# Step 3: 运行消融实验（不需要 LLM）
python scripts/ablation_study.py

# Step 4: 配置好 LLM 后，再运行全流程评估
# 需要设置: LLM_BASE_URL, LLM_MODEL_ID 等
python scripts/evaluate_rag_pipeline.py

# Step 5: 生成完整报告
python scripts/run_full_evaluation.py
```

### 8.4 关键代码修复点

**1. normalize_stage 函数更新**
```python
def normalize_stage(stage: Any, stage_type: str = 'T') -> int:
    """
    标准化分期为数值，兼容字符串输入

    Args:
        stage: 分期值 (可以是 "T3", 3, "N1", etc.)
        stage_type: 'T', 'N', 或 'M'
    """
    if stage is None:
        return -1
    s = str(stage).upper().strip()

    # 移除前缀 (T/N/M)
    if s.startswith(('T', 'N', 'M')):
        s = s[1:]

    # 处理特殊情况
    if s == '4A':
        return 4
    if s == '4B':
        return 5
    if s == '3A':
        return 3
    if s == '3B':
        return 4

    try:
        return int(float(s))
    except (ValueError, TypeError):
        return -1
```

**2. Fallback 分期预测（不需要 LLM）**
```python
def fallback_staging_prediction(similar_cases: List[dict]) -> dict:
    """
    基于相似病例统计的 fallback 分期预测（不需要 LLM）
    """
    from collections import Counter

    t_stages = [c.get('t_stage') for c in similar_cases if c.get('t_stage') is not None]
    n_stages = [c.get('n_stage') for c in similar_cases if c.get('n_stage') is not None]
    m_stages = [c.get('m_stage') for c in similar_cases if c.get('m_stage') is not None]

    return {
        'recommended_t_stage': Counter(t_stages).most_common(1)[0][0] if t_stages else 'T3',
        'recommended_n_stage': Counter(n_stages).most_common(1)[0][0] if n_stages else 'N0',
        'recommended_m_stage': Counter(m_stages).most_common(1)[0][0] if m_stages else 'M0',
        'confidence': 0.7,
        'reasoning': '基于相似病例统计投票（Fallback模式）'
    }
```

---

## 9. 附录：快速测试指南

### 9.1 最小化依赖测试

```bash
# 测试推理质量评估器（无需任何外部依赖）
python -c "
from api.reasoning_quality_evaluator import ReasoningQualityEvaluator
evaluator = ReasoningQualityEvaluator()
result = evaluator.evaluate_to_dict(
    'T2 期，肿瘤侵犯固有肌层。',
    {'age': 60},
    []
)
print('✓ ReasoningQualityEvaluator works:', result)
"

# 测试评估数据加载
python -c "
from scripts.evaluate_rag_pipeline import load_jsonl
from pathlib import Path
entries = load_jsonl(Path('data/retrieval_eval.jsonl'))
print(f'✓ Loaded {len(entries)} entries')
print(f'  t_stage type: {type(entries[0][\"t_stage\"])} = {entries[0][\"t_stage\"]}')
"
```

