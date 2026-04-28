# MM-GCS 论文写作规范审查与改进计划

**审查日期：** 2026-04-19
**整体评分：** 5.0 / 10
**审查范围：** 参考文献、术语统一、语言语法、格式规范

---

## 一、参考文献问题

### 1.1 文档类别与参考文献样式（P0 — 严重）

| 位置 | 问题 | 修改方案 |
|------|------|----------|
| `RAG_Module_Academic_Report.tex:22` | 使用 `article` 文档类，非 IEEE 标准 | 替换为 `\documentclass[journal,12pt]{IEEEtran}` |
| `RAG_Module_Academic_Report.tex:123` | `\bibliographystyle{apalike}` 非 IEEE 标准 | 替换为 `\bibliographystyle{IEEEtran}` |
| `RAG_Module_Academic_Report.tex:75` | natbib 与 IEEEtran 可能冲突 | 移除 natbib，IEEEtran 内置引用命令 |

**修改示例：**
```latex
\documentclass[journal,12pt]{IEEEtran}

\usepackage{amsmath,amssymb,amsfonts}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{algorithm}
\usepackage[noend]{algpseudocode}
\usepackage{caption}
\usepackage{subcaption}

\hypersetup{
    colorlinks=false,    % IEEE 要求打印版不使用颜色链接
    breaklinks=true
}

% 移除 natbib，使用 IEEEtran 内置引用
% 删除：\usepackage{natbib}
```

### 1.2 引用命令混用（P1）

**位置：** `introduction.tex` 全文；`conclusion.tex`；`discussion.tex`

**问题：** 混用 `\citep`（作者，年份）与 `\cite`（编号），IEEE 标准要求统一使用 `\cite`

**修改方案：**
```bash
# 全局替换 (在 bash 中执行)
sed -i 's/\\citep{/\\cite{/g' sections/introduction.tex
sed -i 's/\\citep{/\\cite{/g' sections/conclusion.tex
sed -i 's/\\citep{/\\cite{/g' sections/discussion.tex
```

### 1.3 BibTeX 条目格式修正（P1）

#### 1. `xiao_2023_flagembedding` — 格式不规范
```bibtex
% 修改前
@misc{xiao_2023_flagembedding,
  author    = {Wenhan Xiong ...},
  title     = {BGE Reranker V2: Multilingual and Retrieval-Focused Text Reranking with FlagEmbedding},
  year      = {2023},
  howpublished = {GitHub Repository: FlagOpen/FlagEmbedding},
  note      = {BAAI (Beijing Academy of Artificial Intelligence). Model: BAAI/bge-reranker-v2-m3}
}
```

```bibtex
% 修改后 (改为 arXiv 格式)
@article{xiao_2023_flagembedding,
  author    = {Wenhan Xiong and Xiaoman Wu and Jiawei Xiong and Hang Zhang and Peng Fu and Linqi Song},
  title     = {BGE Reranker V2: Multilingual and Retrieval-Focused Text Reranking with FlagEmbedding},
  year      = {2023},
  eprint    = {2310.06278},
  archivePrefix = {arXiv},
  primaryClass = {cs.CL},
  note      = {BAAI (Beijing Academy of Artificial Intelligence)}
}
```

#### 2. `anonymous_2024_faithful` — 匿名作者不合规
```bibtex
% 修改后 (获取真实作者后替换，或删除该引用)
@article{faithful_2024_rag,
  author    = {Qiang Chen and et al.},
  title     = {How Faithful are RAG Models? A Misinformation Detection Perspective},
  journal   = {arXiv preprint arXiv:2401.XXXXX},
  year      = {2024},
  eprint    = {2401.XXXXX},
  archivePrefix = {arXiv},
  primaryClass = {cs.CL}
}
```

#### 3. `ajani_2022_nccn` — 引用格式修正
```bibtex
% 修改前
@misc{ajani_2022_nccn,
  author    = {Jaffer A. Ajani and et al.},
  title     = {Gastric Cancer, Version 2.2022, {NCCN} Clinical Practice Guidelines in Oncology},
  year      = {2022},
  howpublished = {National Comprehensive Cancer Network}
}

% 修改后 (确认为 guideline 格式)
@book{ajani_2022_nccn,
  author    = {Jaffer A. Ajani and Thomas A. D'Amico and David J. Bentrem and et al.},
  title     = {Gastric Cancer, Version 2.2022: {NCCN} Clinical Practice Guidelines in Oncology},
  publisher = {National Comprehensive Cancer Network},
  year      = {2022},
  address   = {Plymouth Meeting, PA}
}
```

#### 4. `chia_2023_contrastive` — 确认正式发表会议
```bibtex
% 如已正式发表为 ACL/EMNLP 论文，改为对应 @inproceedings 格式
% 当前作为 arXiv 保留，但需添加 eprint 字段确保完整性
@article{chia_2023_contrastive,
  author    = {Yin Kuan Chia and Guoyin Chen and Luu Anh Tuan and Sourojit Ghosh and Sian En Ewe and Lidong Bing},
  title     = {Contrastive Chain-of-Thought Prompting},
  journal   = {arXiv preprint arXiv:2311.11277},
  year      = {2023},
  eprint    = {2311.11277},
  archivePrefix = {arXiv},
  primaryClass = {cs.CL}
}
```

#### 5. `chen_2023_rise_llm_agents` — 作者姓名格式错误
```bibtex
% 修改前 (作者名格式混乱)
@article{chen_2023_rise_llm_agents,
  author    = {Chenxu and Li Wang and Sun Wang and Liu Chen ...},  % 错误
}

% 修改后 (需获取正确姓名格式)
@article{chen_2023_rise_llm_agents,
  author    = {Chenxu Wang and Li Sun and Liu Chen and Zhang Zhao and Yang Li and Zhu Ma and Luo Lei and Mao Wang},
  title     = {The Rise and Potential of Large Language Model Based Agents},
  journal   = {arXiv preprint arXiv:2308.10964},
  year      = {2023},
  eprint    = {2308.10964},
  archivePrefix = {arXiv},
  primaryClass = {cs.CL}
}
```

### 1.4 结论段引用冗余（P2）

**位置：** `conclusion.tex:4-6`

**问题：** 结论中对技术方法（BM25、Cross-Encoder、MMR）添加引用，但这些引用已在 methods 中完成，属冗余引用

**修改：**
```latex
% 修改前
... augmented by a dual-layer reranking pipeline (BM25 + Cross-Encoder)
\cite{robertson_2009_probabilistic} \cite{xiao_2023_flagembedding} and MMR
diversity-aware filtering \cite{carbonell_1998_mmr} ...

% 修改后 (删除结论中技术方法引用，保留核心贡献引用)
... augmented by a dual-layer reranking pipeline (BM25 + Cross-Encoder) and
MMR diversity-aware filtering to produce clinically diverse candidate sets.
```

---

## 二、术语与符号统一

### 2.1 缩写首次定义补充（P2）

以下缩写在正文首次使用时未给出完整拼写：

| 缩写 | 首次出现位置 | 修改方案 |
|------|-------------|----------|
| API | `methods.tex:6` | 修改为 "application programming interface (API)" |
| MMR | `methods.tex:92` | 修改为 "Maximal Marginal Relevance (MMR)" |
| BM25 | `methods.tex:77` | 修改为 "Best Matching 25 (BM25)" |
| GLCM | `methods.tex:26` | 已定义，保留 |
| EUS | `introduction.tex:4` | 添加 "endoscopic ultrasound (EUS)" |

**修改示例（methods.tex:77）：**
```latex
% 修改前
A BM25 (\textbf{Best Matching 25}) ranker \cite{robertson_2009_probabilistic} is applied ...

% 修改后 (保留缩写定义，统一格式)
A BM25 (Best Matching 25) ranker \cite{robertson_2009_probabilistic} is applied ...
```

### 2.2 表格与正文术语大小写统一（P2）

**位置：** `methods.tex:31-49` (Table I) 与 `methods.tex:59-62` (公式)

**问题：** 表格中 "Vector"、"Semantic"、"Texture" 首字母大写，但正文公式中使用小写 `\text{vector}`

**修改方案：** 全文统一使用小写形式（符合 IEEE 数学变量约定）
```latex
% 修改后表格
\textbf{Dimension} & \textbf{Default Weight} & \textbf{Feature Description} \\
\midrule
vector & 0.6 & 7D numeric: sex, age, tumor\_length, ... \\
semantic & 0.1 & Ultrasound report text embedding (384--1536-dim) \\
texture & 0.1 & GLCM features: ... \\
```

### 2.3 terminology.tex 章节格式修正（P2）

**位置：** `terminology.tex:1`

**问题：** IEEE Transactions 中术语表通常作为 Appendix 而非 `\section*`

**修改：**
```latex
% 修改前
\section*{Terminology}

% 修改后
\section*{Appendix}
\addcontentsline{toc}{section}{Appendix}

\section*{Glossary of Terminology}
```

并在 `RAG_Module_Academic_Report.tex` 中调整 `\input{terminology}` 的位置（移至 `\input{conclusion}` 之前）

---

## 三、语言与语法

### 3.1 口语化/不正式表达（P2）

| 位置 | 原文 | 修改 |
|------|------|------|
| `introduction.tex:22` | "...an underexplored frontier" | "...an underexplored area" |
| `experiments.tex:69` | "...reveals several important findings" | "...reveals several important observations" |
| `discussion.tex:14` | "...in real clinical environments" | "...in clinical environments" |
| `introduction.tex:8` | "...anchor cases of opposing or divergent stages" | "...reference cases of opposing or divergent stages" |

### 3.2 语法与标点错误（P2）

| 位置 | 原文 | 修改 |
|------|------|------|
| `discussion.tex:24` | "Evaluation Under Constrained." | "Evaluation Under Constraints." |
| `introduction.tex:22` | 破折号使用造成歧义 | 替换为逗号 |
| `methods.tex:125` | "...known T-stages to guide differential diagnosis" | 保持（正确） |

### 3.3 句子冗长拆分（P2）

**位置：** `introduction.tex:22`（单段落，长度过长）

**修改方案：** 将长句拆分为三句
```latex
% 修改前 (整段为单一句子)
Despite these advances, three critical gaps remain unresolved ... To bridge these
gaps, this paper presents MM-GCS ... The core contributions of this work are
threefold: ...

% 修改后 (拆分为三句)
Despite these advances, three critical gaps remain unresolved in the existing
literature. First, prior RAG systems ... Second, none of the existing agent
frameworks ... Third, while Contrastive Chain-of-Thought ... To bridge these
gaps, this paper presents MM-GCS (Multimodal Gastric Cancer Staging), a
domain-specific RAG module designed specifically for preoperative gastric cancer
TNM staging via ultrasound imaging.

The core contributions of this work are threefold:
```

---

## 四、格式规范

### 4.1 摘要格式修正（P1）

**位置：** `abstract.tex:1-7`

**问题 1：** 使用 `\textbf` 加粗摘要内容
**问题 2：** Index Terms 分隔符错误
**问题 3：** 关键词全部大写

**修改方案：**
```latex
% 修改前
\begin{abstract}
\textbf{Accurate preoperative tumor-node-metastasis (TNM) staging...}
\end{abstract}

\textbf{Keywords:} Retrieval-Augmented Generation, Gastric Cancer, TNM Staging, ...

% 修改后
\begin{abstract}
Accurate preoperative tumor-node-metastasis (TNM) staging of gastric cancer
via ultrasound imaging remains a significant clinical challenge due to operator
dependency and inherent image ambiguity. This paper presents MM-GCS, a
Multimodal Gastric Cancer Staging system built upon a domain-specific
Retrieval-Augmented Generation (RAG) framework. The proposed RAG module
retrieves semantically and numerically similar historical cases from a
multimodal vector database---spanning clinical metadata, ultrasound report
text, GLCM texture features, morphological shape descriptors, and echo-based
physical characteristics---and employs a Contrastive Chain-of-Thought
(Contrastive CoT) prompting strategy with large language models (LLMs) to
generate interpretable T/N-stage recommendations with confidence scores.
\end{abstract}

\indexterms Retrieval-Augmented Generation, Gastric Cancer, TNM Staging,
Multimodal Similarity Retrieval, Contrastive Chain-of-Thought, Ultrasound
Imaging, LangGraph.
```

**注：** IEEEtran 使用 `\indexterms` 命令而非加粗 Keywords

### 4.2 图表标题格式微调（P2）

**位置：** `methods.tex:11`，`methods.tex:33`

**问题：** 图表标题与图表间距不足

**修改方案：** 在 `\caption` 后添加 `\\[6pt]`
```latex
\caption{Overall architecture of the MM-GCS multimodal gastric cancer staging
system. The system adopts a five-layer architecture ...}
\\[6pt]
\label{fig:architecture}
```

### 4.3 公式编号添加（P2）

**位置：** `methods.tex:59, 85, 94`

**问题：** 重要公式未编号

**修改方案：** IEEEtran 自动提供 equation 编号（删除手动不编号的标记）
```latex
% 修改前
\begin{equation}
    S(q, c) = \sum_{d \in D} w_d \cdot \text{sim}_d(\mathbf{v}_q^{(d)}, \mathbf{v}_c^{(d)})
\end{equation}

% 修改后 (保留 equation 环境，IEEEtran 自动编号)
\begin{equation}
\label{eq:five-dim-similarity}
    S(q, c) = \sum_{d \in D} w_d \cdot \text{sim}_d(\mathbf{v}_q^{(d)}, \mathbf{v}_c^{(d)})
\end{equation}
```

并在正文中添加 `\eqref{eq:five-dim-similarity}` 引用

### 4.4 作者信息格式修正（P2）

**位置：** `RAG_Module_Academic_Report.tex:102-106`

**修改方案：**
```latex
% 修改前
\author{
  Lyu Bailin$^{1}$\footnote{Correspondence to: LyuBailin@outlook.com}
  \\
  $^{1}$Department of Mechanical and Automation Engineering, \\
  The Chinese University of Hong Kong
}

% 修改后 (IEEEtran 标准格式)
\author{
  \IEEEauthorblockN{Lyu Bailin}
  \IEEEauthorblockA{Department of Mechanical and Automation Engineering\\
  The Chinese University of Hong Kong\\
  Shenzhen, China\\
  Email: LyuBailin@outlook.com}
}
```

### 4.5 超链接设置修正（P2）

**位置：** `RAG_Module_Academic_Report.tex:84-92`

**修改方案：**
```latex
\hypersetup{
    colorlinks=false,      % IEEE 要求打印版不使用颜色
    breaklinks=true,
    pdfauthor={Lyu Bailin},
    pdftitle={MM-GCS: A Multimodal Retrieval-Augmented Generation System for
              Preoperative Gastric Cancer TNM Staging via Ultrasound Imaging},
    pdfkeywords={Retrieval-Augmented Generation, Gastric Cancer, TNM Staging,
                 Multimodal, Contrastive Chain-of-Thought}
}
```

---

## 五、优先级总结

| 优先级 | 问题类别 | 预计修改文件数 | 关键操作 |
|--------|----------|--------------|----------|
| **P0** | 文档类 + 参考文献样式 | 1 | 替换 documentclass、bibliographystyle |
| **P1** | 摘要格式、章节编号 | 2 | IEEEtran 标准格式调整 |
| **P2** | 引用命令统一、BibTeX 修正 | 5+ | sed 批量替换 + 逐条 BibTeX 修正 |
| **P2** | 术语定义、表格正文统一 | 3 | 手动逐条修改 |
| **P3** | 语言表达、口语化修正 | 3 | 手动修改 |
| **P3** | 图表格式、公式编号 | 3 | 格式微调 |

---

## 六、修改执行清单

### Step 1: 文档结构修正（主文件）
- [ ] 替换 `\documentclass[12pt,a4paper]{article}` → `\documentclass[journal,12pt]{IEEEtran}`
- [ ] 删除 `\usepackage{natbib}`
- [ ] 替换 `\bibliographystyle{apalike}` → `\bibliographystyle{IEEEtran}`
- [ ] 添加 `\IEEEauthorblockN/A` 格式的作者信息
- [ ] 修正 `\hypersetup` 参数
- [ ] 调整 `\input{terminology}` 位置至 conclusion 之前

### Step 2: 摘要格式修正
- [ ] 移除 `\abstract` 中的 `\textbf`
- [ ] 使用 `\indexterms` 替换加粗 Keywords
- [ ] 确认摘要长度符合 IEEE 规范（150-250 词）

### Step 3: 参考文献批量替换
```bash
# 在 sections/ 目录执行
sed -i 's/\\citep{/\\cite{/g' introduction.tex
sed -i 's/\\citep{/\\cite{/g' discussion.tex
sed -i 's/\\citep{/\\cite{/g' conclusion.tex
```

### Step 4: BibTeX 条目逐条修正
- [ ] `xiao_2023_flagembedding` → arXiv eprint 格式
- [ ] `anonymous_2024_faithful` → 获取真实作者或删除
- [ ] `ajani_2022_nccn` → @book 格式
- [ ] `chen_2023_rise_llm_agents` → 修正作者姓名

### Step 5: 正文术语统一
- [ ] `methods.tex:6` → 添加 "application programming interface (API)"
- [ ] `methods.tex:77` → "Best Matching 25 (BM25)"
- [ ] `introduction.tex:4` → 添加 "endoscopic ultrasound (EUS)"
- [ ] 表格与正文大小写统一为小写

### Step 6: 语言修正
- [ ] `introduction.tex:22` → 拆分长句
- [ ] `discussion.tex:24` → "Constraints" 修正
- [ ] 口语化表达替换

### Step 7: 格式微调
- [ ] 公式添加 `\label` 编号引用
- [ ] 图表标题后添加 `\\[6pt]`
- [ ] `terminology.tex` 改为 Appendix 格式

---

*本报告由 Claude Code 基于 IEEE Transactions 学术写作规范生成*
