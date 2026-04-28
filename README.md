# MM-GCS: Multimodal Gastric Cancer Staging System
## 多模态胃癌分期系统

## 1. 项目概述

### 项目定位
MM-GCS 是一个基于检索增强生成（RAG）技术的**胃癌术前超声诊断辅助系统**，采用多模态融合与概念瓶颈模型（CBM）实现 T 分期（肿瘤浸润深度）与 N 分期（淋巴结转移）的精准预测。

### 核心目标
- 通过 RAG 机制结合历史相似病例与 LLM 推理，生成可解释的胃癌分期诊断建议
- 提供多维度相似性检索（数值特征、语义、纹理、形态学、物理特征）
- 实现可解释性分析（SII/BCI/CRI 指标）与交互式概念推理

### 适用场景
- 胃癌术前分期评估的科研辅助
- 超声影像分析与临床决策支持
- 医学影像分析与深度学习研究

### 整体价值
- **可解释性**: 多维度可解释特征与 RAG 推理过程可视化
- **准确性**: 多模态检索 + LLM 推理融合，提升分期预测可靠性
- **可追溯性**: 相似病例检索提供临床参考依据

---

## 2. 系统架构

### 整体架构

```
┌──────────────────────────────────────────────────────────────────────┐
│                         前端 (Next.js 16)                            │
│  gastric-scan-next: 患者列表 | 超声查看器 | 诊断面板 | 概念推理       │
└─────────────────────────────┬────────────────────────────────────────┘
                              │ HTTP API
         ┌────────────────────┼────────────────────┐
         ▼                    ▼                    ▼
┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐
│ Explainable API │  │   RAG API       │  │   Agent API     │
│   (port 8001)   │  │   (port 8002)   │  │   (port 8003)   │
│                 │  │                 │  │                 │
│ V4边界分析算法   │  │ RAG检索推理引擎  │  │ 报告生成服务     │
│ SII/BCI/CRI指标  │  │ LangGraph多轮推理 │  │ NCCN指南搜索    │
└─────────────────┘  └────────┬────────┘  └─────────────────┘
                             │
    ┌────────────────────────┼────────────────────────┐
    ▼                        ▼                        ▼
┌─────────────┐  ┌─────────────────┐  ┌──────────────────┐
│ Patient     │  │ Semantic/       │  │ Texture/Morph/   │
│ VectorDB    │  │ Texture/Morph/   │  │ Physical         │
│ (ChromaDB)  │  │ Physical DBs    │  │ Feature DBs      │
│ 7D数值特征   │  │                 │  │                  │
└─────────────┘  └─────────────────┘  └──────────────────┘
                             │
                    ┌────────┴────────┐
                    ▼                 ▼
            ┌─────────────┐   ┌──────────────────┐
            │ BM25 Rerank │   │ Cross-Encoder    │
            │             │   │ Reranker         │
            └─────────────┘   └──────────────────┘
                             │
                    ┌────────┴────────┐
                    ▼                 ▼
            ┌─────────────┐   ┌──────────────────┐
            │ LLM Provider │   │ Tavily Web Search│
            │ (OpenAI/     │   │ (NCCN Guidelines) │
            │ Anthropic/  │   │                  │
            │ Ollama)     │   └──────────────────┘
            └─────────────┘
```

### 模块划分

| 模块 | 职责 | 技术实现 |
|------|------|----------|
| **RAG Reasoning Engine** | 多轮检索推理与 TNM 分期 | `rag_reasoning.py` (LangGraph) |
| **Multi-Modal Retrieval** | 5维度相似性计算 | `similarity_retrieval.py` |
| **Vector Database** | ChromaDB 向量存储 | `vector_db.py` |
| **LLM Integration** | OpenAI/Anthropic/Ollama 统一接口 | `llm_integration.py` |
| **Explainable Analysis** | V4 边界分析算法 | `explainable_api.py` |
| **Report Generation** | 诊断报告生成 | `report.py` |
| **Rule-Based Filtering** | 病理文本 TNM 规则过滤 | `rule_based_filtering.py` |
| **Medical Terminology** | 医学术语验证与标准化 | `medical_terminology_validator.py` |

### 技术栈

**后端**: Python 3.10+, FastAPI, LangGraph, ChromaDB, LangChain, OpenCV  
**前端**: Next.js 16, React 19, TypeScript, Tailwind CSS v4, Recharts  
**向量检索**: ChromaDB, sentence-transformers, rank-BM25  
**LLM**: OpenAI (gemini-3.1-flash-lite), Anthropic (claude-3-opus), Ollama (deepseek-r1:8b)  
**图像处理**: OpenCV, Pillow, matplotlib  

---

## 3. 目录结构说明

```
gastricTstaging/
├── api/                          # Python FastAPI 后端
│   ├── rag.py                    # RAG API 路由 (port 8002)
│   ├── rag_reasoning.py          # 核心 RAG 推理引擎 (LangGraph)
│   ├── explainable_api.py        # 可解释性分析 API (port 8001)
│   ├── report.py                 # 报告生成 Agent API (port 8003)
│   ├── embeddings.py             # 文本嵌入接口 (local/OpenAI/hashing)
│   ├── vector_db.py              # ChromaDB 患者向量数据库
│   ├── similarity_retrieval.py   # 多模态相似性检索器 (5维度)
│   ├── secondary_retrieval.py    # 多样性感知二次检索 (MMR)
│   ├── llm_integration.py         # LLM 统一接口 (OpenAI/Anthropic/Ollama)
│   ├── reasoning_quality_evaluator.py  # LLM 推理质量评估
│   ├── rule_based_filtering.py   # 病理文本 TNM 规则过滤
│   ├── medical_terminology_validator.py  # 医学术语验证
│   ├── pathology_features.py    # 病理结构化信号提取
│   ├── tavily_service.py         # Tavily web搜索 (NCCN指南)
│   ├── patient_id.py             # 患者ID提取工具
│   ├── utils.py                  # 工具函数 (余弦距离等)
│   ├── prompts/                  # 医学 LLM prompt 模板
│   │   ├── medical_prompts.py
│   │   └── medical_prompts_fixed.py
│   ├── rerankers/                # 重排序模块
│   │   └── cross_encoder.py     # Cross-Encoder 重排器
│   └── requirements.txt           # Python 依赖
│
├── gastric-scan-next/            # Next.js 16 前端应用
│   ├── app/                      # Next.js App Router
│   ├── components/               # React 组件
│   ├── lib/                      # 工具库
│   ├── contexts/                 # React Context
│   ├── data/                     # 静态临床数据
│   ├── public/                   # 静态资源
│   └── package.json
│
├── scripts/                      # 数据处理与评估脚本
│   ├── explainable_features_v*.py  # 可解释特征提取 (V1-V4)
│   ├── process_*.py              # 数据处理管道
│   ├── evaluate_*.py             # 评估脚本
│   └── tnm_*.py                  # TNM 分析脚本
│
└── docs/                         # 文档与研究笔记
```

---

## 4. 核心功能

### 4.1 RAG 检索推理 (`rag_reasoning.py`)

**功能点**:
- 基于 LangGraph 的多轮推理流程
- 5维度多模态相似性检索
- 对比思维链（Contrastive CoT）prompt 策略
- TNM 分期推荐输出

**实现逻辑**:
1. 查询向量化 → ChromaDB 相似患者检索
2. BM25/Cross-Encoder 重排序
3. MMR 多样性过滤 → Top-5 候选病例
4. LLM 对比推理 → T/N/M 分期 + 置信度

**入口**: `POST /rag/retrieve-similar-cases`

### 4.2 多模态相似性检索 (`similarity_retrieval.py`)

**功能点**:
- 5维度加权相似性计算
- 动态权重调整（数据缺失时）
- ChromaDB 多集合并行查询

**5维度权重**:

| 维度 | 默认权重 | 特征 |
|------|----------|------|
| vector | 0.6 | 7D数值 (性别/年龄/肿瘤大小/位置/CEA/CA19-9) |
| semantic | 0.1 | 超声报告文本嵌入 |
| texture | 0.1 | GLCM特征 (对比度/相关性/能量等) |
| morphology | 0.1 | 形状特征 (长宽比/圆度/不规则度) |
| physical | 0.1 | 回声特征 (回声类别/差异/均值) |

### 4.3 可解释性分析 (`explainable_api.py`)

**功能点**:
- V4 边界分析算法
- SII (浆膜完整性指数)、BCI (边界连续性指数)、CRI (曲率风险指数) 计算
- 傅里叶特征提取
- 多尺度梯度分析

**入口**: `POST /analyze`

### 4.4 报告生成 (`report.py`)

**功能点**:
- RAG 结果整合
- NCCN 指南检索 (Tavily)
- LLM 治疗建议生成

**入口**: `POST /agent/generate-report`

### 4.5 规则过滤 (`rule_based_filtering.py`)

**功能点**:
- 病理文本 TNM 分期规则匹配
- T0-T4 浸润深度识别
- N0-N3 淋巴结转移识别

---

## 5. 核心设计原则

### 编码规范
- **类型安全**: Pydantic 模型验证 API 请求/响应
- **错误处理**: LLM 调用指数退避重试机制
- **配置分离**: 环境变量管理 API keys 和模型参数

### 架构思想
- **模块化**: 各功能模块独立，可单独替换
- **RAG 架构**: 检索 + 推理分离，便于评估优化
- **多模态融合**: 5维度特征加权组合

### 扩展性设计
- **LLM Provider 抽象**: 支持 OpenAI/Anthropic/Ollama 快速切换
- **Embedding 接口**: local/OpenAI/hashing 三种模式
- **Vector DB 抽象**: ChromaDB 支持多集合管理

### 健壮性考虑
- **离线降级**: embedding 可切换为 hash 向量
- **Cross-Encoder 降级**: 不可用时优雅回退
- **空结果处理**: BM25 fallback 策略

---

## 6. 执行流程

### 启动流程

```bash
# Python 后端
$ python api/explainable_api.py    # port 8001
$ python api/rag.py               # port 8002
$ python api/report.py            # port 8003

# 前端
$ cd gastric-scan-next && npm install && npm run dev
# 访问 http://localhost:3000
```

### 诊断推理流程

```
1. 用户选择患者 → 前端请求 RAG API
2. rag_reasoning.py:
   a. vectorize_query() → 查询向量
   b. MultiModalSimilarityRetriever.search() → 候选病例
   c. _rerank_with_bm25() / _rerank_with_cross_encoder() → 重排
   d. _ensure_diversity() (MMR) → Top-5
   e. _multi_round_reasoning() → LLM 推理
3. 返回 RAGReport (分期+置信度+推理过程)
```

---

## 7. 关键技术点与亮点

1. **多模态 RAG 检索**: 5维度相似性融合检索
2. **Contrastive CoT**: T1/T3 锚病例对比推理策略
3. **V4 边界分析算法**: SII/BCI/CRI 多尺度特征
4. **多样性感知检索**: MMR 防止 echo chamber
5. **规则 + LLM 混合**: 规则过滤 + 语义推理结合
6. **多 Provider 支持**: OpenAI/Anthropic/Ollama 统一抽象

---

## 8. 适用人群与使用方式

### 适用人群
- 胃癌影像学研究人员
- 深度学习/医学影像算法工程师
- 临床医生（科研辅助）

### 使用方式

```bash
# 1. 安装依赖
pip install -r api/requirements.txt
cd gastric-scan-next && npm install

# 2. 启动后端
python api/rag.py  # port 8002

# 3. 启动前端
cd gastric-scan-next && npm run dev

# 4. 访问 http://localhost:3000 进行交互
```

---

**注意**: 本系统为科研用途，不应用于临床诊断决策。所有诊断结果仅供参考，最终诊断需由专业医生确认。
