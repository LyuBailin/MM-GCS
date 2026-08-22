# MM-GCS · Multimodal Gastric Cancer Staging System

> 多模态胃癌术前超声分期 RAG 辅助决策系统（项目已结束，不再迭代）。

一个面向**胃癌术前分期**的检索增强生成（RAG）原型系统，
把多模态相似病例检索与 LLM 推理结合，输出**可解释**的 T/N 分期建议。

---

## 作者说明

这是我主导的设计与实现工作，已结束，留作个人项目展示。

- 设计了 **5 维度多模态相似性检索**：数值（7D）/ 语义 / 纹理 / 形态 / 物理，权重动态适配缺失特征
- 用 **LangGraph** 编排多轮检索推理，引入 **Contrastive CoT** 锚定 T1/T3 期病例做对比推理
- 设计 **4 套 FastAPI 子服务**：检索、可解释性、报告生成、Agent——异步协作、三级重排（BM25 / Cross-Encoder / MMR）
- 用 **Next.js 16 + Tailwind v4** 实现面向临床研究场景的诊断面板

---

## 系统架构

    ┌───────────────────────────────────────────────────────────────┐
    │                    前端 (Next.js 16)                            │
    │  患者列表 · 超声查看器 · 诊断面板 · 概念推理                    │
    └───────────────────────────┬───────────────────────────────────┘
                                │ HTTP API
           ┌────────────────────┼────────────────────┐
           ▼                    ▼                    ▼
    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
    │ Explainable  │    │   RAG API    │    │  Agent API   │
    │  API :8001   │    │   :8002      │    │   :8003      │
    │ V4 边界分析  │    │ LangGraph    │    │ 报告生成 +   │
    │ SII/BCI/CRI  │    │ 多轮推理     │    │ NCCN 检索    │
    └──────────────┘    └──────┬───────┘    └──────────────┘
                              │
            ┌─────────────────┼─────────────────┐
            ▼                 ▼                 ▼
    ┌──────────────┐  ┌──────────────┐  ┌──────────────┐
    │ Patient VDB  │  │ Semantic /   │  │ Texture /    │
    │ (ChromaDB)   │  │ Morph / Phys │  │ GLCM DBs     │
    │ 7D 数值      │  │ DBs          │  │              │
    └──────────────┘  └──────────────┘  └──────────────┘
                              │
                      ┌───────┴────────┐
                      ▼                ▼
               ┌─────────────┐  ┌──────────────────┐
               │ BM25 /      │  │ LLM: OpenAI /    │
               │ Cross-Enc.  │  │ Anthropic /      │
               │ Reranker    │  │ Ollama           │
               └─────────────┘  └──────────────────┘

---

## 5 维度多模态相似性

| 维度 | 默认权重 | 表达 |
|------|---------|------|
| vector（数值）| 0.6 | 性别 / 年龄 / 肿瘤大小 / 位置 / CEA / CA19-9 |
| semantic | 0.1 | 超声报告文本嵌入 |
| texture | 0.1 | GLCM 特征（对比度 / 相关性 / 能量） |
| morphology | 0.1 | 长宽比 / 圆度 / 不规则度 |
| physical | 0.1 | 回声类别 / 回声差异 / 均值 |

权重在某个维度数据缺失时会按比例动态上调。

---

## 推理流水线

1. **查询向量化** → ChromaDB 拉候选
2. **BM25 / Cross-Encoder 二级重排**
3. **MMR 多样性过滤** → Top-5 候选病例
4. **Contrastive CoT LLM 推理** → T/N 分期 + 置信度 + 推理证据
5. **可解释性附加**：V4 边界分析（SII / BCI / CRI）+ 报告 + NCCN 指南检索

---

## 技术栈

**后端**: Python 3.10+ · FastAPI · LangGraph · LangChain · ChromaDB
**前端**: Next.js 16 · React 19 · TypeScript · Tailwind CSS v4
**检索**: sentence-transformers · rank-bm25 · cross-encoder
**LLM**: OpenAI · Anthropic · Ollama（统一抽象，三家可热切换）
**图像**: OpenCV · Pillow

---

## 仓库结构

> 仓库以 `gastric-scan-next/` 作为应用入口。

    gastric-scan-next/    Next.js 16 前端（诊断面板）
    scripts/              数据处理与可解释特征提取
    docs/                 研究笔记与设计文档
    process_project.py    项目初始化流水线
    api/                  旧版 FastAPI 子服务（原仓库阶段产物）

> 旧的 `api/` 目录保留作为历史快照；推荐阅读顺序：README → docs/ → 前端 / 后端入口。

---

## 启动（已不再维护，仅供回看）

    # 后端（任选其一或全部）
    python api/rag.py             # port 8002
    python api/explainable_api.py # port 8001
    python api/report.py          # port 8003

    # 前端
    cd gastric-scan-next
    npm install
    npm run dev
    # 打开 http://localhost:3000

依赖：`api/requirements.txt`、`gastric-scan-next/package.json`。

---

## ⚠️ 声明

本项目为**科研用原型**，不应用于临床诊断决策。
所有数据为脱敏后的回顾性病例，最终诊断须由专业医生确认。

