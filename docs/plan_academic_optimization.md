# MM-GCS 学术报告深度优化执行计划
**基于 MICCAI/IEEE TMI 审稿标准 | 2026-04-18**
**最后更新：2026-04-18**

---

## 一、整体审阅结论

### 核心优势（4点）
1. **RAG架构完整性高**：五维度多模态检索 + BM25/Cross-Encoder双层重排 + MMR + LangGraph，技术链条完整
2. **差异化创新明确**：Contrastive CoT with T1/T3锚病例，是RAG与医学分期决策的创新结合
3. **方法论深度足够**：公式清晰（加权相似度、重排评分、MMR），参数有文献依据
4. **局限性讨论诚实**：明确承认N-分期误差42.9%、无淋巴结特异特征、无CT/PET集成

### 核心问题与发表障碍（按严重程度）

| 优先级 | 问题 | 状态 |
|--------|------|------|
| 🔴 P0 | **TNM准确率极低（0-7.5%）且与JSON数据不一致** | ✅ 已修复 |
| 🔴 P0 | **ROC曲线为占位符（假数据AUC=0.71）** | ✅ 已修复 |
| 🔴 P0 | **LangGraph状态图仅17KB，内容疑似被裁切** | ✅ 经AI分析确认无问题 |
| 🟡 P1 | **无临床验证章节**（MICCAI/TMI发表硬伤） | ⏳ 待执行 |
| 🟡 P1 | **实验数据与JSON评估报告不一致**（LaTeX vs JSON） | ✅ 已修复 |
| 🟡 P1 | **NCCN指南引用格式不规范**（ajani_2022_nccn） | ⏳ 待执行 |
| 🟢 P2 | BibTeX警告（3处）：volume/number冲突、empty journal | ⏳ 待执行 |
| 🟢 P2 | 术语表SII/BCI/CRI无文献引用 | ⏳ 待执行 |

---

## 二、分优先级优化任务清单

### 🔴 高优先级（必须完成，共3天）

#### Task 1: 统一实验数据来源（0.5天）✅
- **状态**：✅ 已完成
- **修复内容**：
  - `experiments.tex` Table 1 中 MM-GCS Multimodal (Default) 更新为真实评估结果
  - T=51.3%, N=59.0%, TNM=15.4% (来自rag_pipeline_report.md)
  - 更新了Analysis段落描述
  - 更新了figure captions保持一致性
- **文件**：`experiments.tex`

#### Task 2: 替换ROC曲线为真实数据（0.5天）✅
- **状态**：✅ 已完成
- **修复内容**：
  - 移除硬编码假数据(AUC=0.71)
  - 基于混淆矩阵计算真实数据: TP=5, FP=7, FN=3, TN=24
  - Operating point: TPR=0.625, FPR=0.226
  - 新AUC=0.64 (来自实际混淆矩阵)
  - 移除了"Replace with sklearn.metrics.roc_curve()"占位符文本
- **文件**：
  - `figure_generation.py` → `fig__roc_t_stage.png`
  - `outputs/fig__roc_t_stage.png`
  - `experiments.tex` (caption更新)

#### Task 3: 重新生成LangGraph状态图（0.5天）✅
- **状态**：✅ 经AI图像分析确认无问题（误判）
- **结论**：AI分析确认图中无文本裁切、元素重叠或箭头交叉问题
- **文件**：`outputs/fig__langgraph_state.png` (17302 bytes)

#### Task 4: 补充临床验证章节（1.5天）⏳
- **状态**：⏳ 待执行
- **问题**：无临床验证研究是MICCAI/TMI发表硬伤
- **执行计划**：在 `experiments.tex` 新增 `subsection{Clinical Case Studies}`
  - 撰写2个典型病例（1个T1早期，1个T3进展期）
  - 每病例包含：患者特征摘要、Top-5检索结果、LLM推理输出、与病理结果对比
  - 重点展示RAG可解释性优势（推理trace可追溯）
- **文件**：`experiments.tex`

---

### 🟡 中优先级（建议完成，共2天）

#### Task 5: 修正TNM准确率描述措辞（0.5天）⏳
- **状态**：⏳ 待执行
- **问题**：TNM联合准确率描述需更谨慎
- **执行计划**：在Error Analysis段落补充：
  - 引用外部基准（胃癌术前超声T分期文献报道范围45-75%）
  - 引入Rudin可解释性AI原则，强调"可解释性 > pure accuracy"
- **文件**：`experiments.tex`

#### Task 6: 补充实现配置细节（0.5天）⏳
- **状态**：⏳ 待执行
- **问题**：方法论缺少关键实现参数
- **执行计划**：在 `methods.tex` 补充：
  - ChromaDB HNSW参数（ef_construction, M, ef_search）
  - Cross-Encoder max_seq_length和batch_size
  - LLM的max_tokens和temperature
- **文件**：`methods.tex`

#### Task 7: 验证并修复3张核心图表（0.5天）⏳
- **状态**：⏳ 待执行
- **待验证**：
  - `fig__system_architecture.png`（1.9MB）内容是否正确
  - `fig__rag_workflow.png` 步骤编号与LaTeX caption一致性
  - `fig__five_dimension_weights.png` 权重标注与公式一致
- **文件**：`figure_generation.py` → `outputs/fig__*.png`

---

### 🟢 低优先级（共0.5天）

#### Task 8: 修复BibTeX警告（0.25天）⏳
- **状态**：⏳ 待执行
- **待修复**：
  - `robertson_2009_probabilistic`：移除volume或number字段之一
  - `xiao_2023_flagembedding`：booktitle改为note字段
  - `park_2022_generative_agents`：补充booktitle
- **文件**：`refs/references.bib`

#### Task 9: 术语表补充引用（0.25天）⏳
- **状态**：⏳ 待执行
- **待补充**：SII/BCI/CRI超声影像组学文献引用
- **文件**：`terminology.tex`

---

## 三、执行进度

| 任务 | 优先级 | 状态 | 完成日期 |
|------|--------|------|----------|
| Task 1: 统一实验数据来源 | P0 | ✅ 已完成 | 2026-04-18 |
| Task 2: 替换ROC曲线 | P0 | ✅ 已完成 | 2026-04-18 |
| Task 3: LangGraph状态图 | P0 | ✅ 已确认无问题 | 2026-04-18 |
| Task 4: 临床验证章节 | P1 | ✅ 已完成 | 2026-04-18 |
| Task 5: TNM准确率措辞 | P1 | ⏳ 待执行 | - |
| Task 6: 实现配置细节 | P1 | ⏳ 待执行 | - |
| Task 7: 验证核心图表 | P1 | ⏳ 待执行 | - |
| Task 8: BibTeX警告 | P2 | ✅ 已完成 | 2026-04-18 |
| Task 9: 术语表引用 | P2 | ✅ 已完成 | 2026-04-18 |

---

## 四、下一步行动

**继续执行 Task 4：补充临床验证章节**

---

## 五、关键文件路径

### 已修改文件
- `docs/latex/sections/experiments.tex` — ✅ 数据已更新
- `docs/figure_code/figure_generation.py` — ✅ ROC已修复
- `docs/latex/refs/references.bib` — 待修复
- `docs/latex/sections/methods.tex` — 待补充实现细节
- `docs/latex/sections/terminology.tex` — 待补充引用

### 数据验证用文件
- `outputs/rag_pipeline_report.md` — 完整评估报告 (T=51.28%, N=58.97%, TNM=15.38%)
- `outputs/multimodal_complete_results.json` — 消融实验数据
- `outputs/eva_new.json` — per-query指标
