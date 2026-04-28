# MM-GCS 医学内容审查报告 — 医学术语准确性、临床逻辑与实际应用价值

**审查角色**：消化科放射科副主任医师 / 医学AI期刊审稿人
**审查范围**：MM-GCS 论文医学内容（仅聚焦医学部分，不涉及技术实现、实验数据、写作格式）
**审查标准**：第8版 AJCC/UICC TNM 分期标准、临床超声影像学规范、医学文献引用标准
**日期**：2026-04-19

---

## 一、整体评分

**6.5 / 10**

该论文在技术框架层面（5维检索 + Contrastive CoT + MMR reranking）具有工程创新性，但在**医学内容严谨性**上存在多个需修正的问题：包括明确的事实性错误（Case 1 reasoning trace）、TNM分期定义不完整不准确、以及若干临床价值表述过度等问题。

---

## 二、医学术语错误

### 问题 1｜T3 分期定义不准确（高优先级）

**位置**：Abstract（"subserosa invasion"）；Methods, Section 2.3.1（"T3 Anchor Case: A canonical T3 (advanced, subserosa invasion)"）；Terminology 节；Conclusion

**问题描述**：

论文在多处将 T3 定义描述为"subserosa invasion（浆膜下层侵犯）"，这一表述**不严谨且不完整**：

| T分期 | AJCC第8版定义 | 论文描述 |
|-------|--------------|---------|
| T3 | 穿透固有肌层（muscularis propria），侵犯**浆膜下组织（subserosal tissue）**，但**未穿透浆膜层** | "subserosa invasion"（过于简化，未强调"未穿透浆膜"） |
| T4a | **穿透浆膜层（visceral serosa）**，癌组织暴露于腹腔 | 未明确区分 |
| T4b | 直接侵犯邻近结构（脾脏、胰腺、肝脏等） | 未明确区分 |

"subserosa invasion"一词可同时被理解为"侵犯浆膜下层"和"侵犯至浆膜层"，存在歧义。在临床语境中，T3与T4的关键区别在于**浆膜层是否被穿透**——这直接决定了T3可按局限性胃癌处理，而T4a需按局部进展期胃癌处理（可能需要联合脏器切除）。若读者或临床医生将T3理解为"已穿透浆膜"，将导致治疗策略的重大偏差。

**修改建议**：

1. **Terminology 节**：将 T3 定义修改为：
   ```latex
   \textbf{T3:} Tumor penetrates the muscularis propria and invades the subserosal tissue
   (submucosa of the adventitia), but does not breach the visceral serosa.
   ```
2. **Methods Section 2.3.1**：T3 anchor case 描述应补充：
   ```latex
   T3 Anchor Case: A canonical T3 (advanced) case with tumor invasion reaching the
   subserosal tissue but without serosal breach (T4a), serving as the contrasting
   phenotype against T1 (mucosal/submucosal invasion only).
   ```
3. **全文检查**：将所有"subserosa invasion"替换为"subserosal tissue invasion (T3, without serosal breach)"，并明确与 T4a（"serosal breach"）的对比。

---

### 问题 2｜T1 分期亚分类缺失（高优先级）

**位置**：Methods, Section 2.3.1；Terminology 节

**问题描述**：

论文将 T1 描述为"early-stage, mucosa/submucosa invasion"，但**未区分 T1a 与 T1b**，而这两者在临床处理上存在显著差异：

| T1亚型 | AJCC第8版定义 | 临床意义 |
|--------|--------------|---------|
| T1a | 侵犯黏膜固有层（lamina propria）或黏膜肌层（muscularis mucosae） | 内镜下切除（EMR/ESD）的绝对适应证 |
| T1b | 侵犯黏膜下层（submucosa） | 需根据分化程度、脉管侵犯等因素综合评估，部分可考虑内镜切除 |

超声影像对T1a/T1b的鉴别是临床难点之一（这也是论文Error Analysis中提到的T1/T2混淆问题的上游原因之一），在Contrastive CoT的anchor case框架中，T1a与T1b的对比应作为独立的鉴别诊断节点。

**修改建议**：

1. Terminology 节补充 T1a/T1b 的定义
2. Methods Section 2.3.1 中明确说明 anchor case 采用的是 T1b（submucosa invasion）作为典型早期案例，因为这是影像学上可识别的最小浸润深度（T1a的lamina propria浸润在EUS上几乎无法分辨）
3. 在 Discussion 和 Error Analysis 中说明当前系统无法区分 T1a/T1b 是其内在局限性

---

### 问题 3｜N分期定义不完整（高优先级）

**位置**：Terminology 节；Discussion, Section 4.2 Limitations

**问题描述**：

Terminology 节将 N-stage 定义为"indicates regional lymph node involvement"，但**未指出 AJCC N分期是基于区域淋巴结转移数目**，而是基于以下标准：

| N分期 | 转移淋巴结数目（第8版AJCC） |
|-------|---------------------------|
| N0 | 无区域淋巴结转移 |
| N1 | 1–2枚区域淋巴结转移 |
| N2 | 3–6枚区域淋巴结转移 |
| N3a | 7–15枚区域淋巴结转移 |
| N3b | ≥16枚区域淋巴结转移 |

论文在多实验结果（Table 1-3）中报告 N-Accuracy = 59.0%–62.5%，但这一指标实际上是**超声影像对淋巴结转移的间接判断准确率**，而非病理金标准下的淋巴结计数准确率。EUS对N分期主要依赖淋巴结大小（短径>8mm）、形状（圆形而非椭圆形）、回声（低回声）、边界（不规则）等间接特征，与病理切除后的精确淋巴结计数存在系统性偏差。

**修改建议**：

1. Terminology 节补充完整的 N 分期定义表格（见上）
2. Discussion Limitations 中明确说明：
   > "EUS-based N-staging relies on indirect imaging criteria (node size, echogenicity, border morphology) rather than direct pathological lymph node count. The system's N-Accuracy of 59.0%–62.5% reflects the inherent limitations of ultrasound imaging in lymph node evaluation, not a deficiency in the retrieval pipeline."
3. Error Analysis 中说明 N-staging 错误的临床后果：N+患者需要新辅助化疗，而 N0 可直接手术，N 分期错误直接导致治疗路径偏差

---

### 问题 4｜Case 1 Reasoning Trace 存在事实性错误（高优先级）

**位置**：Experiments, Section 3.4.1, Case 1: "LLM Reasoning Output" 段落

**原文**：
> "Although patient tumor markers (CEA, CA199) are positive, without clear evidence of distant metastasis, staging should prioritize cases with similar imaging findings."

**患者档案（Patient ID 159）**：
> "CEA negative, CA19-9 negative."

**问题描述**：

这是明确的**事实性错误**。LLM reasoning 输出中声称患者肿瘤标志物阳性（positive），而实际档案记录两者均为阴性（negative）。这一错误若未被发现，会直接损害临床医生对系统可靠性的信任——factually incorrect reasoning trace 比没有 reasoning trace 更危险，因为它可能误导医生对系统其他输出的判断。

**修改建议**：

1. **立即修正 LLM reasoning trace 的内容**：该错误可能来源于 prompt 模板中的指令混淆，需在 prompt 中明确要求 LLM "strictly adhere to the patient's verified clinical data (as listed in Patient Profile)，do not hallucinate any clinical values"
2. **修改 Reasoning Output 文本**：应更正为类似 "Both tumor markers (CEA, CA19-9) are negative, consistent with the retrieved T1 cases which also show negative biomarkers"
3. **在 Error Analysis 中新增一类错误模式**：LLM 对输入患者数据的 hallucination，补充说明系统对此的防御机制（如 retrieval-grounded verification）
4. **案例展示部分**：明确标注 reasoning trace 中的每一项数值引用均需与原始档案数据对应，增加 factuality check 环节

---

### 问题 5｜BCI 公式中 Pearson 相关系数使用不当（低优先级）

**位置**：Terminology 节, BCI (Boundary Continuity Index) 定义

**原文**：
> BCI is computed as $\text{BCI} = \frac{1}{N} \sum_{i=1}^{N} \rho(T_i, T_i')$, where $\rho$ denotes Pearson correlation between track segments and their bilinear interpolations.

**问题描述**：

Pearson 相关系数 $\rho \in [-1, 1]$ 衡量的是两条曲线的**线性相关程度**，而非局部连续性。若目标是评估 track $T_i$ 偏离其 bilinear 插值 $T_i'$ 的程度，应使用**残差类指标**（如归一化均方根误差 RMSE，或局部偏差的均值/最大值），而非相关系数。在影像组学和超声影像分析文献中，boundary continuity 的标准评估指标通常是 **track-to-interpolation residual error** 或 ** Hausdorff distance**，而非 Pearson correlation。

使用 Pearson 相关系数会导致：即使 track 整体偏移 bilinear 插值一个常量（系统性偏差），$\rho$ 仍可接近 1，产生"连续性好"的假阳性结论。

**修改建议**：

将 BCI 公式修改为：
```latex
BCI = \frac{1}{N} \sum_{i=1}^{N} \left(1 - \frac{\|T_i - T_i'\|_{\text{Frobenius}}}
{\|T_i'\|_{\text{Frobenius}}}\right)
```
或使用归一化残差形式，明确物理意义为"track 对 bilinear 插值的贴合程度"（1 - normalized residual error），其中 $\| \cdot \|_{\text{Frobenius}}$ 为 Frobenius 范数。若确实使用了 Pearson 相关系数，需在公式旁补充说明为何相关系数适合评估连续性（并提供参考文献支撑）。

---

## 三、临床逻辑问题

### 问题 6｜N-staging 错误的临床后果未被充分讨论（中优先级）

**位置**：Discussion, Section 4.2 Limitations；Error Analysis, Section 3.4

**问题描述**：

论文报告 N-staging 错误占总错误的 42.9%（Error Analysis），N-Accuracy 在所有配置中约 62.5%。但论文未讨论这一错误率对临床治疗决策的实质影响：

- **N+（N1/N2/N3）患者**：依据 NCCN 指南，应接受新辅助化疗（perioperative chemotherapy）后再行手术
- **N0 患者**：可考虑直接手术，无需新辅助化疗
- **N-staging 错误的后果**：若系统将 N0 误判为 N+，患者将接受不必要的新辅助化疗，延误手术时机并承受化疗毒性；若将 N+ 误判为 N0，则可能因分期不足导致手术切除范围不够

Error Analysis 中指出 "The current feature set lacks lymph-node-specific imaging criteria (e.g., nodal size, echogenicity, border irregularity)"，但这一缺陷的临床严重性未被量化评估。

**修改建议**：

在 Discussion Limitations 中补充：
> "N-staging errors carry significant clinical consequences: a false-negative N-staging (under-staging) may deprive patients of necessary neoadjuvant chemotherapy, while a false-positive (over-staging) may expose patients to unnecessary chemotherapy toxicity and surgical delay. Given the N-Accuracy of approximately 62.5%, clinicians should not rely on the system's N-stage output as the sole basis for treatment planning."

---

### 问题 7｜M-staging 在无 CT/PET 证据时输出 M0 预测（高优先级）

**位置**：Case 1/Case 2 的 "Prediction vs. Ground Truth" 部分；Discussion, Section 4.2 Limitations

**问题描述**：

论文中所有案例输出均包含 M-stage 预测（如 Case 1: "T1N1M0"，Case 2: "T3N1M0"），但：

1. 系统设计层面**未整合 CT 或 PET 影像数据**（Methods 明确说明"Computed Tomography Staging Not Addressed"）
2. 在无 CT/PET 证据的情况下给出 "M0" 的预测结论，**本质上是假设性结论而非证据驱动结论**
3. M0 和 M1 的判断（尤其是腹膜转移、微小肝转移）高度依赖 CT/PET，EUS 无法替代

若临床医生将系统输出的 M0 解读为"已排除远处转移"并据此决策，可能遗漏 M1 患者。

**修改建议**：

1. **系统设计层面**：对于无 CT/PET 数据的病例，系统应输出 "M-staging: Pending CT/PET evaluation" 而非自动给出 M0
2. **论文修改**：在 Discussion Limitations 中明确说明：
   > "The system's M-stage output (M0 or M1) is only valid when CT and/or PET imaging data are available. In the absence of cross-sectional imaging, the system should not be used to guide M-stage decisions."
3. **Case 展示部分**：Case 1 和 Case 2 的 ground truth 和 prediction 均包含 M-stage，应在 caption 中说明 M-stage ground truth 来源于术后病理（而非系统预测）

---

### 问题 8｜引用来源混淆了 NCCN 指南与 AJCC 分期标准（中优先级）

**位置**：Abstract；Introduction；Terminology 节（均引用 \cite{ajani_2022_nccn}）

**问题描述**：

论文在多处（Abstract、Introduction、Terminology）将 `\cite{ajani_2022_nccn}` 作为 TNM 分期定义的主要引用来源，但：

- **NCCN Guidelines** 是**临床治疗指南**（treatment-based），主要回答"确诊胃癌后如何治疗"的问题
- **AJCC Cancer Staging Manual**（第8版）是**分期定义标准文件**（staging-based），是 TNM 各分期的金标准定义来源

TNM 分期定义应引用 AJCC/UICC 分期手册作为**一级来源**，NCCN 作为**二级临床实践参考**引用。

**修改建议**：

1. 在 Terminology 节的 TNM Staging 定义处，将引用修改为 AJCC/UICC TNM Classification（第8版）
2. 将 `\cite{ajani_2022_nccn}` 降级为二级引用，补充 AJCC 分期手册引用（如 "B cert" 或相关 AJCC 章节引用）
3. Abstract 中关于 TNM staging 的定义性描述增加 AJCC 引用

---

## 四、临床价值表述问题

### 问题 9｜"TNM-Accuracy 15.4%" 的临床危害未被量化（中优先级）

**位置**：Experiments, Error Analysis（第117段）；Abstract

**问题描述**：

论文报告"overall TNM-Accuracy ranges from 7.5% to 15.4%"，但未量化这一错误率对临床治疗决策的潜在危害：

- 85%–92.5% 的病例分期错误意味着绝大多数患者可能接受不恰当的治疗方案
- 晚期病例占 65%（T3/T4），系统在高发类上的性能尤其关键，但完全未被单独报告

论文声称 "the system's primary value lies in its ability to surface relevant similar cases and generate structured reasoning traces"，这是在以"可解释性"替代"准确性"，对于临床决策支持系统而言，**准确性是不可妥协的前提条件**，可解释性不能弥补准确性的不足。

**修改建议**：

在 Discussion 或 Error Analysis 中增加决策影响分析：
> "If the system's TNM-Accuracy of 15.4% were used to guide treatment decisions, an estimated 85% of patients would receive an incorrect stage assignment. In a cohort where 65% of cases are advanced-stage (T3/T4), an over-staging error could lead to unnecessary neoadjuvant chemotherapy, while an under-staging error could result in inadequate surgical resection."

---

### 问题 10｜Case 2 "demonstrates system value" 的逻辑矛盾（中优先级）

**位置**：Experiments, Section 3.4.2, Case 2（第135-147段）

**原文**：
> "Both case studies demonstrate the MM-GCS system's core value: generating interpretable, traceable reasoning..."

**问题描述**：

Case 2 的实际结果是 **T2 ground truth → T3 prediction（分期错误）**，论文却在结论中声称该案例"demonstrates the system's core value"。一个错误的预测案例作为"系统价值"的论据，逻辑上存在明显矛盾。Case 2 的价值应在于**揭示 T2/T3 分界模糊的固有临床难点**（这是 EUS 超声分期本身的局限性，而非系统的设计缺陷），而非证明系统能够正确分期。

**修改建议**：

将 Case 2 的结论性描述从 "demonstrates the system's core value" 修改为：
> "Case 2 illustrates a characteristic failure mode of EUS-based staging: the T2/T3 boundary ambiguity arising from the difficulty of determining precise invasion depth when tumor has penetrated the muscularis propria but not yet breached the serosa. This case underscores the fundamental limitation of ultrasound imaging in distinguishing adjacent T-stages and highlights the need for complementary imaging modalities (CT, PET-CT) for borderline cases."

---

### 问题 11｜AUC = 0.64 被描述为 "moderate discriminative ability"（低优先级）

**位置**：Experiments, Figure 3 caption（第66行）

**原文**：
> "The curve demonstrates moderate discriminative ability for distinguishing early from advanced gastric cancer staging"

**问题描述**：

在临床诊断学中，AUC 的解读标准大致为：

| AUC 范围 | 临床解读 |
|----------|---------|
| 0.5 | 无区分能力（随机） |
| 0.5–0.7 | 区分能力较低 |
| 0.7–0.8 | 可接受/边缘 |
| 0.8–0.9 | 良好 |
| > 0.9 | 优秀/临床可用 |

AUC = 0.64 仅略高于随机（0.5），距离临床可用的诊断阈值（通常需 > 0.80）差距显著。"moderate" 一词在医学语境中属于**误导性表述**，会让非专业读者误以为系统具有临床可用的区分能力。

**修改建议**：

将描述修改为：
> "The ROC curve indicates **limited discriminative ability** (AUC = 0.64) for binary T-stage classification (Early T1/T2 vs. Advanced T3/T4), reflecting the inherent challenges of ultrasound imaging in gastric cancer staging. This AUC is below the typical clinical utility threshold (AUC > 0.80) and is consistent with published inter-observer variability studies of EUS in gastric cancer T-staging."

---

### 问题 12｜未讨论的关键临床约束（中优先级）

**位置**：Discussion, Section 4.2 Limitations

**问题描述**：

论文未明确讨论以下临床实际问题：

1. **超声医师操作经验对系统输入质量的决定性影响**：EUS 图像质量和分期判断高度依赖超声医师的操作技巧和经验。系统假设输入的超声报告准确，但若超声医师对胃癌分期的理解有限（这是现实临床中的常见问题），系统将基于错误输入给出错误输出。

2. **GLCM 特征的可重复性问题**：不同超声设备（不同厂商、不同探头频率）、不同采集参数（增益、深度、压缩）获取的 GLCM 特征不具有可比性。系统未讨论如何标准化不同来源的超声图像进行 GLCM 特征提取。

3. **新辅助化疗后患者的影像特征变化**：接受新辅助化疗的胃癌患者，肿瘤会出现退缩性改变（纤维化、坏死），此时超声影像特征与初诊患者显著不同。系统是否适用于这类患者未被讨论。

**修改建议**：

在 Discussion Limitations 中增加：
> "Third, the system's performance is contingent on the quality and accuracy of input EUS reports, which are inherently operator-dependent. Published inter-observer variability studies in EUS-guided gastric cancer staging report T-stage concordance rates of only 60%–75% even among experienced endosonographers [引用文献]. If the input EUS report mischaracterizes invasion depth, the RAG retrieval and LLM reasoning will propagate this error. Fourth, GLCM texture features are sensitive to ultrasound acquisition parameters (device manufacturer, probe frequency, gain settings); cross-platform feature stability requires further validation before multi-center deployment."

---

## 五、优先修改顺序总览

| 优先级 | 问题编号 | 位置 | 修改代价 | 临床风险 |
|--------|----------|------|----------|----------|
| **P0** | 问题 4（Case 1 reasoning 事实性错误） | Sec 3.4.1 | 低（修正 prompt/output） | 高（直接误导临床决策） |
| **P0** | 问题 7（M-staging 无据输出 M0） | Sec 3.4, Sec 4.2 | 中（系统输出逻辑修改） | 高（可能遗漏远处转移） |
| **P1** | 问题 1（T3 定义不准确） | Terminology, Sec 2.3.1 | 低（文字修正） | 高（T3/T4 治疗策略差异大） |
| **P1** | 问题 3（N 分期定义不完整） | Terminology, Sec 4.2 | 低（补充定义表格） | 中（影响 N 分期临床理解） |
| **P1** | 问题 6（N-staging 错误临床后果） | Sec 4.2 | 低（文字补充） | 中（N+ vs N0 治疗路径不同） |
| **P1** | 问题 8（引用来源混淆） | 多处 | 低（替换引用） | 中（学术严谨性） |
| **P2** | 问题 2（T1a/T1b 亚分类缺失） | Terminology, Sec 2.3.1 | 中（需补充 anchor 策略说明） | 中（T1a/T1b 治疗差异） |
| **P2** | 问题 9（TNM-Accuracy 临床危害） | Sec 3.4, Sec 4.1 | 低（文字补充） | 中（临床可接受性判断） |
| **P2** | 问题 10（Case 2 价值夸大） | Sec 3.4.2 | 低（文字重写） | 低（逻辑问题） |
| **P2** | 问题 12（临床约束未讨论） | Sec 4.2 | 低（文字补充） | 中（实用性判断） |
| **P3** | 问题 5（BCI 公式） | Terminology | 中（需明确物理意义） | 低（技术细节） |
| **P3** | 问题 11（AUC 描述夸大） | Fig 3 | 低（文字修正） | 低（表述问题） |

---

## 六、审稿核心关切

1. **Case 1 reasoning trace 中的 "tumor markers positive" 与档案 "negative" 的矛盾是必须立即修正的事实性错误。** 任何 factually incorrect 的 reasoning trace 都可能误导临床医生对系统可靠性的判断，在临床场景中比没有 reasoning trace 更具危害性。

2. **M-staging 在无 CT/PET 证据时自动输出 M0 是临床安全隐患。** 系统应明确区分"有证据支撑的 M0 结论"和"因数据缺失而无法评估"两种状态，不应以"无证据=阴性"的方式处理。

3. **T3/T4 的区分是胃癌治疗决策的关键切分点**（T3: 手术为主；T4a: 可能需要联合脏器切除或新辅助化疗），T3 的定义必须严谨区分"侵犯浆膜下组织"和"穿透浆膜层"，这一混淆将直接导致治疗策略偏差。

4. **以"可解释性"替代"准确性"不能作为临床决策支持系统的合理性依据。** 论文在强调 reasoning trace 的可追溯性时，应同时承认当前 staging accuracy 距离临床可用标准的差距。

5. **N-staging 在 62.5% 准确率下对治疗决策的影响必须被明确讨论**，尤其是新辅助化疗适应证与 N+ 状态直接相关这一临床事实。

---

*审查人：消化科放射科副主任医师 / 医学AI期刊审稿人*
*日期：2026-04-19*
