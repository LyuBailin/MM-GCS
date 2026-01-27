## 📋 **实施方案文档**

# 胃癌T分期诊断系统 - Agent+RAG功能实施方案

**编制日期**: 2026-01-25  
**项目**: gastricTstaging  
**文档版本**: v1.0  

---

## 目录
1. [任务概述](#任务概述)
2. [方案一：基于Agent的多模态报告生成](#方案一基于agent的多模态报告生成)
3. [方案二：基于RAG的相似病例抽取分析](#方案二基于rag的相似病例抽取分析)
4. [系统架构](#系统架构)
5. [实施时间表](#实施时间表)
6. [技术栈与依赖](#技术栈与依赖)
7. [关键风险与应对](#关键风险与应对)

---

## 任务概述

### 业务目标
当前系统具有完整的规则式诊断引擎（T/N分期、多尺度梯度分析），但缺乏：
- **LLM智能推理** - 诊断文本由规则模板生成，缺乏上下文理解
- **案例对标** - 无法检索相似历史病例进行对比分析
- **不确定性量化** - 无法识别异常情况或低置信度诊断

### 解决方案
- **任务1（Agent）**: 将现有诊断结果通过多轮推理增强，生成医学级别的综合报告
- **任务2（RAG）**: 建立向量化病例库，实现快速检索、对比和循证诊断

### 预期效果
| 指标 | 当前 | 目标 |
|------|------|------|
| 诊断文本质量 | 模板式 | LLM增强 |
| 医生信任度 | 中等 | 高（有参考案例） |
| 罕见病诊断 | 模型盲区 | LLM可识别 |
| 诊断耗时 | 5-10分钟 | 2-3分钟 |

---

## 方案一：基于Agent的多模态报告生成

### 1.1 架构设计

#### **整体流程图**

```

[患者诊断请求]
    ↓
[Step 1: 诊断特征提取] (现有系统)
├─ 概念特征: Ki67, CPS, PD-1, FoxP3, CD3/4/8
├─ 肿瘤形态: 大小、位置、长径/厚径比
├─ 生物标志物: CEA, CA199
└─ 超声指标: SII, BCI, CRI
    ↓
[Step 2: 多模态embedding]
├─ 数值特征 → 标准化 → embedding (1024维)
├─ 文本特征 → clinical context tokenize
└─ 图像特征 → ResNet50特征提取 (2048维)
    ↓
[Step 3: LLM多轮推理] (Agent核心)
├─ Iteration 1: 初步诊断推理
│  └─ Prompt: "基于以下临床特征，推断肿瘤分期..."
│  └─ Output: {"stage": "T4a", "confidence": 0.85, "reasoning": "..."}
│
├─ Iteration 2: 特殊情况识别
│  └─ Prompt: "判断该患者是否存在特殊情况（基因型、罕见表型）..."
│  └─ Output: {"anomalies": [...], "flags": [...]}
│
├─ Iteration 3: 治疗建议
│  └─ Prompt: "基于分期和免疫特征，推荐治疗方案..."
│  └─ Output: {"treatment": "...", "rationale": "..."}
│
└─ Iteration 4: 综合推理
   └─ Prompt: "综合以上分析，生成最终诊断报告..."
   └─ Output: {"final_report": "...", "confidence": 0.88}
    ↓
[Step 4: 融合本地诊断]
├─ 算法分期 (current T/N model)
├─ LLM推理分期
├─ 置信度加权融合
└─ 不确定性识别
    ↓
[最终报告输出]
├─ 中文诊断文本 (医学术语规范)
├─ 英文诊断文本 (国际标准)
├─ 推理链文本 (医生可审查)
├─ 置信度评分 (0-100%)
└─ 临床建议

```

#### **Agent设计**
```python
class GastricCancerAgent:
    """多模态报告生成Agent"""
    
    def __init__(self, llm_model="gpt-4-turbo", temperature=0.5):
        self.llm = OpenAI(model=llm_model, temperature=temperature)
        self.memory = ConversationBufferMemory(k=4)
        self.tools = [
            self._extract_anomalies_tool(),
            self._lookup_treatment_guidelines(),
            self._assess_prognosis()
        ]
    
    def analyze(self, patient_features: Dict) -> DiagnosisReport:
        """主推理流程"""
        
        # Stage 1: 初步诊断推理
        stage1_prompt = self._build_diagnostic_prompt(patient_features)
        stage1_response = self.llm.invoke(stage1_prompt)
        
        # Stage 2: 特殊情况识别
        if "uncertain" in stage1_response.lower():
            stage2_prompt = self._build_anomaly_detection_prompt(
                patient_features, 
                stage1_response
            )
            stage2_response = self.llm.invoke(stage2_prompt)
        
        # Stage 3: 治疗建议
        stage3_prompt = self._build_treatment_prompt(
            patient_features,
            stage1_response
        )
        stage3_response = self.llm.invoke(stage3_prompt)
        
        # Stage 4: 综合报告
        final_prompt = self._build_synthesis_prompt(
            patient_features,
            [stage1_response, stage2_response, stage3_response]
        )
        final_report = self.llm.invoke(final_prompt)
        
        return DiagnosisReport(
            t_stage=parse_stage(final_report),
            n_stage=parse_stage(final_report, 'N'),
            reasoning_chain=self.memory.get_messages(),
            confidence=extract_confidence(final_report),
            report_text=final_report
        )
```

### 1.2 实施步骤

#### **Step 1.2.1: LLM集成** (1周)

**文件创建**: `backend/llm_integration.py`

```python
from openai import OpenAI
from anthropic import Anthropic
import os

class LLMProvider:
    """LLM提供商统一接口"""
    
    def __init__(self, provider="openai"):
        self.provider = provider
        
        if provider == "openai":
            self.client = OpenAI(
                api_key=os.getenv("OPENAI_API_KEY")
            )
            self.model = "gpt-4-turbo"
        elif provider == "anthropic":
            self.client = Anthropic(
                api_key=os.getenv("ANTHROPIC_API_KEY")
            )
            self.model = "claude-3-opus-20240229"
    
    def invoke(self, prompt: str, max_tokens=1000) -> str:
        """调用LLM"""
        if self.provider == "openai":
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=0.5
            )
            return response.choices[0].message.content
        elif self.provider == "anthropic":
            response = self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}]
            )
            return response.content[0].text
```

**修改文件**: requirements.txt

添加依赖:
```
openai>=1.3.0
anthropic>=0.7.0
langchain>=0.1.0
langchain-openai>=0.0.5
langchain-anthropic>=0.1.0
```

**环境配置**: `.env`

```
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
LLM_PROVIDER=openai  # 或 anthropic
```

#### **Step 1.2.2: Prompt工程** (1.5周)

**文件创建**: `backend/prompts/medical_prompts.py`

```python
DIAGNOSTIC_PROMPT_TEMPLATE = """
你是一位资深胃癌病理诊断专家，拥有15年以上的临床经验。

患者信息:
- 年龄: {age} 岁
- 性别: {sex}
- 肿瘤大小: {tumor_size} cm × {tumor_thickness} cm

病理特征:
- Ki-67增殖指数: {ki67}% ({ki67_level})
- CPS免疫评分: {cps} ({cps_level})
- PD-1表达: {pd1}% ({pd1_level})
- FoxP3 (Treg)浸润: {foxp3}% ({foxp3_level})
- CD3/CD4/CD8密度: {cd3}%/{cd4}%/{cd8}%
- Lauren分型: {lauren_type}
- 分化程度: {differentiation}
- 脉管侵犯: {vascular}
- 神经侵犯: {neural}

生物标志物:
- CEA: {cea} ng/mL ({cea_status})
- CA199: {ca199} U/mL ({ca199_status})

超声分析指标:
- 浆膜完整性指数 (SII): {sii}
- 边界连续性 (BCI): {bci}
- 曲率风险指数 (CRI): {cri}

基于上述临床特征，请按以下步骤分析:

1. **分期推断**: 综合评估病理特征，推断该患者最可能的T分期（T1/T2/T3/T4a/T4b）
   - 分析高危因素（脉管/神经侵犯、低分化、高ki67）
   - 分析保护因素（高分化、肠型Lauren、低ki67）
   - 给出最终T分期判断

2. **置信度评估**: 评估诊断确定性 (0-100%)
   - 特征一致性高 → 置信度高
   - 混合特征 → 置信度中等
   - 矛盾特征 → 置信度低，标记为"需要复核"

3. **异常识别**: 识别任何不符合常规模式的特征

4. **诊断推理**: 用医学术语详细解释分期依据

请以JSON格式返回:
{{
  "t_stage": "T3",
  "confidence": 0.85,
  "reasoning": "该患者表现为中分化腺癌，脉管侵犯和神经侵犯阳性，ki67高达80%...",
  "high_risk_factors": ["脉管侵犯", "神经侵犯", "高增殖指数"],
  "protective_factors": ["中分化"],
  "anomalies": []
}}
"""

TREATMENT_RECOMMENDATION_PROMPT = """
基于上述T分期诊断结果，结合患者的免疫微环境特征，请建议:

1. **治疗方案**: 推荐手术/新辅助化疗/免疫治疗
2. **免疫特征评估**: 
   - 免疫热肿瘤 (Hot): CPS高 + CD8高 + PD-1+
   - 免疫冷肿瘤 (Cold): CPS低 + CD8低 + FoxP3高
   - 免疫排斥型 (Excluded): 高Treg浸润
3. **预后预测**: 基于以上特征预测3年生存率范围
4. **临床建议**: 个性化治疗建议

返回JSON格式...
"""

SYNTHESIS_PROMPT = """
综合以上所有分析（诊断推理、特殊情况识别、治疗建议），请生成一份医学级别的综合诊断报告：

## 患者信息
- ID: {patient_id}
- 年龄: {age}岁, {sex}

## 影像学诊断
- 诊断: 胃癌 {t_stage}N{n_stage}
- 诊断确定性: {confidence}%
- 关键影像征象: ...

## 病理分析
- 主要特征: ...
- 风险分层: {risk_level}

## 免疫微环境
- 类型: {immune_type}
- 治疗敏感性预测: ...

## 临床建议
- 推荐治疗: ...
- 预后预测: ...

请确保用语严谨、符合医学伦理、易于临床医生理解。
"""
```

#### **Step 1.2.3: Agent后端集成** (2周)

**文件创建**: `api/agent.py`

```python
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from llm_integration import LLMProvider
from prompts.medical_prompts import (
    DIAGNOSTIC_PROMPT_TEMPLATE,
    TREATMENT_RECOMMENDATION_PROMPT,
    SYNTHESIS_PROMPT
)
import json

router = APIRouter()
llm = LLMProvider(provider="openai")

class PatientDiagnosisRequest(BaseModel):
    patient_id: str
    concept_features: dict
    morphology: dict
    biomarkers: dict
    imaging_indices: dict

class DiagnosisReport(BaseModel):
    t_stage: str
    n_stage: str
    confidence: float
    reasoning: str
    treatment_recommendation: str
    synthesis_report: str

@router.post("/agent/generate-report")
async def generate_enhanced_report(req: PatientDiagnosisRequest):
    """
    基于Agent的多模态报告生成
    
    工作流:
    1. 特征格式化
    2. LLM第一轮推理（诊断）
    3. LLM第二轮推理（特殊情况）
    4. LLM第三轮推理（治疗）
    5. LLM第四轮综合
    """
    
    try:
        # 特征格式化
        diagnostic_prompt = DIAGNOSTIC_PROMPT_TEMPLATE.format(
            age=req.concept_features.get('age'),
            sex=req.concept_features.get('sex'),
            tumor_size=req.morphology.get('diameter_mm'),
            tumor_thickness=req.morphology.get('thickness_mm'),
            ki67=req.concept_features.get('c1', 50),
            ki67_level=categorize_ki67(req.concept_features.get('c1', 50)),
            # ... 其他字段
        )
        
        # Stage 1: 初步诊断推理
        stage1_output = llm.invoke(diagnostic_prompt)
        stage1_data = json.loads(stage1_output)
        
        # Stage 2: 如果置信度低，进行异常检测
        if stage1_data['confidence'] < 0.7:
            anomaly_prompt = f"""
            患者诊断置信度较低({stage1_data['confidence']})。
            请识别可能的异常情况或特殊表型:
            {diagnostic_prompt}
            初步诊断结果: {stage1_output}
            """
            stage2_output = llm.invoke(anomaly_prompt)
        else:
            stage2_output = "{}"
        
        # Stage 3: 治疗建议
        treatment_prompt = TREATMENT_RECOMMENDATION_PROMPT.format(
            diagnosis=stage1_output,
            immune_features=json.dumps(req.concept_features)
        )
        stage3_output = llm.invoke(treatment_prompt)
        
        # Stage 4: 综合报告
        synthesis_prompt = SYNTHESIS_PROMPT.format(
            patient_id=req.patient_id,
            age=req.concept_features.get('age'),
            sex=req.concept_features.get('sex'),
            t_stage=stage1_data.get('t_stage', 'TBD'),
            n_stage=stage1_data.get('n_stage', 'TBD'),
            confidence=stage1_data.get('confidence', 0),
            risk_level="High",
            immune_type="Mixed"
        )
        stage4_output = llm.invoke(synthesis_prompt)
        
        return DiagnosisReport(
            t_stage=stage1_data.get('t_stage'),
            n_stage=stage1_data.get('n_stage'),
            confidence=stage1_data.get('confidence'),
            reasoning=stage1_data.get('reasoning'),
            treatment_recommendation=stage3_output,
            synthesis_report=stage4_output
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
```

**修改文件**: explainable_api.py

```python
# 在现有FastAPI应用中注册router
from agent import router as agent_router

app.include_router(agent_router, prefix="/api")
```

#### **Step 1.2.4: 前端集成** (1.5周)

**文件创建**: `components/AgentReportPanel.tsx`

```typescript
'use client'

import { useState } from 'react'
import { DiagnosisReport } from '@/types'

export function AgentReportPanel({ patient, diagnosis }: Props) {
  const [isGenerating, setIsGenerating] = useState(false)
  const [agentReport, setAgentReport] = useState<AgentReport | null>(null)
  const [expandedSection, setExpandedSection] = useState<string | null>(null)

  const handleGenerateReport = async () => {
    setIsGenerating(true)
    try {
      const response = await fetch(
        'http://localhost:8001/api/agent/generate-report',
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            patient_id: patient.id_short,
            concept_features: {
              c1: diagnosis.c1,
              c2: diagnosis.c2,
              // ... 其他概念
            },
            morphology: {
              diameter_mm: 42.5,
              thickness_mm: 2.1
            },
            biomarkers: {
              cea: patient.clinical?.biomarkers?.cea,
              ca199: patient.clinical?.biomarkers?.ca199
            },
            imaging_indices: {
              sii: 0.82,
              bci: 0.76,
              cri: 0.89
            }
          })
        }
      )
      
      const data = await response.json()
      setAgentReport(data)
    } finally {
      setIsGenerating(false)
    }
  }

  return (
    <div className="space-y-4">
      <button 
        onClick={handleGenerateReport}
        disabled={isGenerating}
        className="px-4 py-2 bg-blue-600 text-white rounded hover:bg-blue-700 disabled:opacity-50"
      >
        {isGenerating ? '生成中...' : 'Agent生成综合报告'}
      </button>

      {agentReport && (
        <div className="border rounded-lg p-4 space-y-3">
          {/* T/N分期 */}
          <div className="flex items-center justify-between">
            <span className="font-semibold">T/N分期（Agent推理）:</span>
            <span className="text-lg font-bold">
              T{agentReport.t_stage}N{agentReport.n_stage}
            </span>
            <span className="text-sm text-gray-500">
              置信度: {Math.round(agentReport.confidence * 100)}%
            </span>
          </div>

          {/* 诊断推理 */}
          <div className="border-t pt-3">
            <button
              onClick={() => setExpandedSection(
                expandedSection === 'reasoning' ? null : 'reasoning'
              )}
              className="font-semibold text-left w-full"
            >
              📋 诊断推理过程 ▼
            </button>
            {expandedSection === 'reasoning' && (
              <p className="mt-2 text-sm text-gray-700 whitespace-pre-wrap">
                {agentReport.reasoning}
              </p>
            )}
          </div>

          {/* 治疗建议 */}
          <div className="border-t pt-3">
            <button
              onClick={() => setExpandedSection(
                expandedSection === 'treatment' ? null : 'treatment'
              )}
              className="font-semibold text-left w-full"
            >
              💊 治疗建议 ▼
            </button>
            {expandedSection === 'treatment' && (
              <p className="mt-2 text-sm text-gray-700 whitespace-pre-wrap">
                {agentReport.treatment_recommendation}
              </p>
            )}
          </div>

          {/* 综合报告 */}
          <div className="border-t pt-3 bg-blue-50 p-3 rounded">
            <h4 className="font-semibold mb-2">📄 综合诊断报告</h4>
            <p className="text-sm text-gray-800 whitespace-pre-wrap">
              {agentReport.synthesis_report}
            </p>
          </div>
        </div>
      )}
    </div>
  )
}

interface AgentReport {
  t_stage: string
  n_stage: string
  confidence: number
  reasoning: string
  treatment_recommendation: string
  synthesis_report: string
}
```

**修改文件**: `components/DiagnosisPanel.tsx`

在现有诊断面板下方添加AgentReportPanel组件：

```typescript
import { AgentReportPanel } from './AgentReportPanel'

export function DiagnosisPanel({ patient, ...props }) {
  return (
    <div>
      {/* 现有诊断内容 */}
      <ExistingDiagnosisContent {...props} />
      
      {/* 新增Agent报告面板 */}
      <AgentReportPanel patient={patient} diagnosis={props.diagnosis} />
    </div>
  )
}
```

### 1.3 测试与验证

**单元测试**: `tests/test_agent.py`

```python
import pytest
from api.agent import DiagnosisReport
from api.llm_integration import LLMProvider

@pytest.fixture
def llm():
    return LLMProvider(provider="openai")

def test_diagnostic_prompt_generation(llm):
    """测试诊断提示词生成"""
    prompt = build_diagnostic_prompt({
        'c1': 75, 'c2': 60, 'c3': 50,
        'age': 65, 'sex': 'Male'
    })
    assert "Ki-67" in prompt
    assert "65岁" in prompt

def test_agent_report_generation():
    """测试端点 /agent/generate-report"""
    response = client.post(
        "/api/agent/generate-report",
        json={
            "patient_id": "test_001",
            "concept_features": {"c1": 75, "c2": 60},
            # ... 其他字段
        }
    )
    assert response.status_code == 200
    data = response.json()
    assert "t_stage" in data
    assert "confidence" in data
    assert 0 <= data["confidence"] <= 1
```

### 1.4 验收标准

| 指标 | 标准 |
|------|------|
| **诊断准确率** | ≥85% (与病理金标准对比，使用测试集50例) |
| **文本质量** | 医学术语规范，无逻辑错误 |
| **推理可解释** | 医生可理解并能追溯每个决策步骤 |
| **响应时间** | <30秒 (包含LLM调用) |
| **置信度校准** | 置信度与实际准确率正相关 (Brier score < 0.15) |

---

## 方案二：基于RAG的相似病例抽取分析

### 2.1 架构设计

#### **整体流程图**

```
[新患者诊断请求]
    ↓
[Step 1: 特征向量化]
├─ 临床特征embedding (256维)
│  └─ Ki67, CPS, PD-1, FoxP3, CD3/4/8, CEA, CA199, ...
├─ 肿瘤形态embedding (128维)
│  └─ 大小, 位置, Lauren型, 分化程度
├─ 图像embedding (2048维)
│  └─ ResNet50 特征提取 (可选，高性能版本)
└─ 综合embedding (2432维)
    ↓
[Step 2: 向量相似检索]
├─ 向量数据库查询 (Chroma/Weaviate)
├─ 返回Top-K相似患者 (K=5-10)
└─ BM25 语义排序 (可选第二轮排序)
    ↓
[Step 3: 相似患者分析]
├─ 病理金标准匹配 (实际T/N分期)
├─ 治疗结果对比 (生存期、复发)
├─ 风险特征识别 (高危因素共性)
└─ 异常患者筛除 (剔除明显不匹配)
    ↓
[Step 4: LLM推理]
├─ Prompt: "基于这5个相似患者..."
├─ 生成: 诊断建议 + 预后预测 + 治疗选择
└─ 置信度: 基于相似患者一致性
    ↓
[最终RAG报告]
├─ 新患者诊断
├─ 相似患者列表 (带详细对比)
├─ 循证推理
└─ 不确定性评估
```

#### **向量数据库设计**

```python
class PatientVector:
    """患者多模态向量表示"""
    
    patient_id: str
    
    # 临床特征向量 (256维)
    clinical_vector: np.ndarray[256]
    # 计算: [c1, c2, c3, c4, c5, c6, c7, age_norm, bmi_norm, 
    #        cea_norm, ca199_norm, ...] → 标准化 → 降维到256
    
    # 肿瘤形态向量 (128维)
    morphology_vector: np.ndarray[128]
    # 计算: [size, thickness, ratio, location_encoded, 
    #        lauren_encoded, differentiation_encoded] → 256 → 128
    
    # 图像特征向量 (2048维)
    image_vector: np.ndarray[2048]  # ResNet50特征，可选
    
    # 综合向量 (2432维)
    combined_vector: np.ndarray[2432]
    # = concatenate([clinical, morphology, image]) + 权重融合
    
    # 元数据
    metadata: {
        "pT": "T3",         # 病理金标准
        "pN": "N2",
        "pStage": "IIIA",
        "lauren": "混合型",
        "ki67": 75,
        "treatment": "手术",
        "survival_3y": 65.5,  # 3年生存率
        "recurrence": True,
        "dataset": "2025"
    }
```

#### **检索融合策略**

```python
def retrieve_similar_patients(
    query_patient: PatientVector, 
    k: int = 5,
    similarity_threshold: float = 0.5
) -> List[SimilarPatient]:
    """多阶段检索融合"""
    
    # Stage 1: 向量相似度 (密集检索)
    vector_similarities = vector_db.search(
        query_patient.combined_vector,
        k=k*2  # 搜索更多候选
    )
    # 结果: [(patient_id, similarity_score), ...]
    # similarity_score = cosine_similarity
    
    # Stage 2: 元数据匹配过滤
    filtered = [
        p for p in vector_similarities
        if abs(p.metadata['pT'] - query_pT) <= 1  # T分期差异≤1
        and abs(p.metadata['age'] - query_age) <= 10  # 年龄差异≤10岁
    ]
    
    # Stage 3: BM25文本排序 (稀疏检索)
    # 用病理报告文本进行BM25排序
    bm25_scores = bm25_retriever.search(
        query_text=format_pathology_report(query_patient),
        docs=filtered
    )
    
    # Stage 4: 混合排序 (密集+稀疏)
    hybrid_scores = [
        0.7 * normalize(vector_score) + 
        0.3 * normalize(bm25_score)
        for vector_score, bm25_score in zip(...)
    ]
    
    # Stage 5: 多样性保证 (避免重复类似患者)
    # 使用MMR (Maximal Marginal Relevance) 算法
    diverse_results = mmr_rerank(
        candidates=filtered,
        scores=hybrid_scores,
        lambda_diversity=0.7,
        k=k
    )
    
    return diverse_results[:k]
```

### 2.2 实施步骤

#### **Step 2.2.1: 向量数据库构建** (2周)

**文件创建**: `backend/vector_db.py`

```python
import chromadb
import numpy as np
from pathlib import Path
import json
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

class PatientVectorDB:
    """患者向量数据库管理"""
    
    def __init__(self, db_path="/data/patient_vectors"):
        # 初始化Chroma本地存储
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection = self.client.get_or_create_collection(
            name="gastric_patients",
            metadata={"hnsw:space": "cosine"}  # 余弦相似度
        )
        
        self.clinical_scaler = StandardScaler()
        self.morphology_scaler = StandardScaler()
        self.pca_clinical = PCA(n_components=256)
        self.pca_morphology = PCA(n_components=128)
    
    def add_patient(self, patient_data: dict, pathology_text: str):
        """添加患者到向量库"""
        
        # 1. 临床特征向量 (256维)
        clinical_features = np.array([
            patient_data['c1'],    # Ki67
            patient_data['c2'],    # CPS
            patient_data['c3'],    # PD-1
            patient_data['c4'],    # FoxP3
            patient_data['c5'],    # CD3
            patient_data['c6'],    # CD4
            patient_data['c7'],    # CD8
            patient_data['age'] / 100,
            patient_data['cea'] / 50,
            patient_data['ca199'] / 100,
            patient_data['d'] / 5,     # 分化 (1-5)
            patient_data['l'] / 4,     # Lauren (0-4)
        ]).reshape(1, -1)
        
        clinical_features_scaled = self.clinical_scaler.fit_transform(
            clinical_features
        )
        clinical_vector = self.pca_clinical.fit_transform(
            clinical_features_scaled
        )[0]  # 256维
        
        # 2. 肿瘤形态向量 (128维)
        morphology_features = np.array([
            patient_data['tumor_length'] / 20,
            patient_data['tumor_thickness'] / 5,
            patient_data['tumor_length'] / patient_data['tumor_thickness'],
            patient_data['location_encoded'] / 4,
            patient_data['vascular'],
            patient_data['neural'],
        ]).reshape(1, -1)
        
        morphology_features_scaled = self.morphology_scaler.fit_transform(
            morphology_features
        )
        morphology_vector = self.pca_morphology.fit_transform(
            morphology_features_scaled
        )[0]  # 128维
        
        # 3. 综合向量 (256 + 128 = 384维)
        combined_vector = np.concatenate([
            clinical_vector,
            morphology_vector
        ])
        
        # 4. 添加到Chroma
        self.collection.add(
            ids=[patient_data['patient_id']],
            embeddings=[combined_vector.tolist()],
            documents=[pathology_text],
            metadatas=[{
                "pT": patient_data['pT'],
                "pN": patient_data['pN'],
                "lauren": patient_data['lauren_type'],
                "ki67": patient_data['c1'],
                "age": patient_data['age'],
                "dataset": patient_data['dataset']
            }]
        )
    
    def bulk_add_from_json(self, clinical_data_path: str):
        """从clinical_data.json批量添加患者"""
        
        with open(clinical_data_path) as f:
            patients = json.load(f)
        
        for patient_id, patient_data in patients.items():
            try:
                pathology_text = patient_data['pathology']['type']
                self.add_patient(patient_data, pathology_text)
                print(f"✓ Added {patient_id}")
            except Exception as e:
                print(f"✗ Failed {patient_id}: {e}")
    
    def search(self, query_vector: np.ndarray, k: int = 5):
        """检索相似患者"""
        
        results = self.collection.query(
            query_embeddings=[query_vector.tolist()],
            n_results=k,
            include=["distances", "documents", "metadatas"]
        )
        
        # Chroma返回距离(距离越小越相似)
        # 转换为相似度(0-1)
        similar_patients = []
        for i, (patient_id, distance, metadata) in enumerate(
            zip(results['ids'][0], results['distances'][0], 
                results['metadatas'][0])
        ):
            similarity = 1 - (distance / 2)  # 归一化
            similar_patients.append({
                'patient_id': patient_id,
                'similarity': similarity,
                'metadata': metadata
            })
        
        return similar_patients
```

**修改文件**: requirements.txt

```
chromadb>=0.4.0
chroma-hnswlib>=0.4.0  # HNSW索引库
rank-bm25>=0.2.2        # BM25排序
sentence-transformers>=2.2.0  # 文本embedding
```

#### **Step 2.2.2: RAG推理引擎** (1.5周)

**文件创建**: `backend/rag_reasoning.py`

```python
from vector_db import PatientVectorDB
from llm_integration import LLMProvider
from rank_bm25 import BM25Okapi
import json

class RAGReasoningEngine:
    """RAG推理引擎"""
    
    def __init__(self):
        self.vector_db = PatientVectorDB()
        self.llm = LLMProvider(provider="openai")
        self.bm25_corpus = []  # 用于BM25排序
    
    def retrieve_and_reason(
        self,
        query_patient: dict,
        k: int = 5,
        use_bm25: bool = True
    ) -> RAGReport:
        """检索相似患者并进行推理"""
        
        # Step 1: 向量化查询
        query_vector = self._vectorize_patient(query_patient)
        
        # Step 2: 向量检索
        candidate_patients = self.vector_db.search(query_vector, k=k*2)
        
        # Step 3: BM25重排（可选）
        if use_bm25:
            candidate_patients = self._rerank_with_bm25(
                query_patient,
                candidate_patients
            )
        
        # Step 4: 多样性过滤
        final_patients = self._ensure_diversity(candidate_patients, k)
        
        # Step 5: 检索患者详细信息
        similar_cases = [
            self._load_patient_details(p['patient_id'])
            for p in final_patients
        ]
        
        # Step 6: LLM推理
        reasoning_prompt = self._build_rag_reasoning_prompt(
            query_patient,
            similar_cases
        )
        
        rag_reasoning = self.llm.invoke(reasoning_prompt)
        
        # Step 7: 生成报告
        return RAGReport(
            query_patient_id=query_patient['patient_id'],
            similar_cases=similar_cases,
            rag_reasoning=rag_reasoning,
            recommendation=extract_recommendation(rag_reasoning),
            confidence=calculate_confidence(similar_cases)
        )
    
    def _vectorize_patient(self, patient: dict) -> np.ndarray:
        """患者特征向量化"""
        
        clinical_features = np.array([
            patient.get('c1', 50),
            patient.get('c2', 50),
            patient.get('c3', 50),
            patient.get('c4', 50),
            patient.get('c5', 50),
            patient.get('c6', 50),
            patient.get('c7', 50),
            patient['age'] / 100,
            # ... 其他特征
        ])
        
        # 标准化和降维...
        return combined_vector
    
    def _rerank_with_bm25(self, query_patient, candidates):
        """使用BM25重排"""
        
        query_text = f"""
        患者 {query_patient['age']}岁 {query_patient['sex']}
        Ki67 {query_patient['c1']}% CPS {query_patient['c2']}
        Lauren {query_patient['lauren_type']} 分化 {query_patient['d']}
        """
        
        corpus = [
            self._patient_to_text(self._load_patient_details(p['patient_id']))
            for p in candidates
        ]
        
        bm25 = BM25Okapi(corpus)
        bm25_scores = bm25.get_scores(query_text.split())
        
        # 融合向量相似度 + BM25分数
        for i, (candidate, bm25_score) in enumerate(zip(candidates, bm25_scores)):
            candidate['hybrid_score'] = (
                0.7 * candidate['similarity'] + 
                0.3 * normalize(bm25_score)
            )
        
        return sorted(candidates, key=lambda x: x['hybrid_score'], reverse=True)
    
    def _ensure_diversity(self, candidates, k):
        """MMR多样性保证"""
        
        # 简化实现: 选择Top-k中分布最散的patients
        selected = []
        remaining = candidates.copy()
        
        # 先选最相似的
        selected.append(remaining.pop(0))
        
        # 依次选择与已选集合差异最大的
        while len(selected) < k and remaining:
            max_diversity = -1
            best_candidate = None
            
            for candidate in remaining:
                # 计算与已选集合的最小距离
                min_distance = min([
                    cosine_distance(
                        candidate['vector'],
                        s['vector']
                    )
                    for s in selected
                ])
                
                if min_distance > max_diversity:
                    max_diversity = min_distance
                    best_candidate = candidate
            
            if best_candidate:
                selected.append(best_candidate)
                remaining.remove(best_candidate)
        
        return selected[:k]
    
    def _load_patient_details(self, patient_id: str) -> dict:
        """加载患者完整信息"""
        
        with open('data/clinical_data.json') as f:
            clinical_data = json.load(f)
        
        return clinical_data.get(patient_id, {})
    
    def _build_rag_reasoning_prompt(self, query_patient, similar_cases):
        """构建RAG推理提示"""
        
        prompt = f"""
        你是一位胃癌病理诊断专家。现在有一个新患者需要诊断。
        
        **新患者信息:**
        - ID: {query_patient['patient_id']}
        - 年龄: {query_patient['age']}岁
        - Ki67: {query_patient['c1']}%
        - CPS: {query_patient['c2']}
        - Lauren: {query_patient['lauren_type']}
        - 肿瘤大小: {query_patient['tumor_length']}cm × {query_patient['tumor_thickness']}cm
        
        **最相似的5个历史患者（已证实诊断）:**
        """
        
        for i, case in enumerate(similar_cases, 1):
            prompt += f"""
        
        患者{i}（相似度: 0.87）:
        - ID: {case['patient_id']}
        - 年龄: {case['age']}岁 | 性别: {case['sex']}
        - Ki67: {case['c1']}% | CPS: {case['c2']} | Lauren: {case['lauren_type']}
        - 肿瘤大小: {case['tumor_length']}cm × {case['tumor_thickness']}cm
        - **已验证诊断: pT{case['pT']}N{case['pN']} (病理金标准)**
        - 治疗: {case['treatment']} | 3年生存: {case['survival_3y']}%
            """
        
        prompt += """
        
        **任务:**
        1. 分析新患者与这5个参考患者的相似性和差异性
        2. 基于相似患者的已验证诊断，为新患者推断T/N分期
        3. 评估推荐的可靠性 (基于相似患者的诊断一致性)
        4. 识别新患者的独特特征或风险因素
        
        请以JSON格式返回:
        {
          "recommended_stage": "T3N2",
          "reasoning": "该患者与患者1和患者3高度相似...",
          "confidence": 0.82,
          "similar_case_agreement": "5/5患者诊断为T3 or T4a，显示诊断一致性高",
          "unique_features": ["高ki67", "神经侵犯+"],
          "uncertainty_flags": []
        }
        """
        
        return prompt
```

#### **Step 2.2.3: 后端API端点** (1周)

**文件修改**: explainable_api.py

```python
from fastapi import APIRouter
from rag_reasoning import RAGReasoningEngine
from pydantic import BaseModel

router = APIRouter()
rag_engine = RAGReasoningEngine()

class RAGRetrievalRequest(BaseModel):
    patient_id: str
    concept_features: dict
    morphology: dict
    k: int = 5  # 检索相似患者数

class SimilarCaseDetail(BaseModel):
    patient_id: str
    similarity: float
    age: int
    gender: str
    t_stage: str
    n_stage: str
    survival_3y: float

class RAGRetrievalResponse(BaseModel):
    query_patient_id: str
    similar_cases: List[SimilarCaseDetail]
    rag_reasoning: str
    recommended_stage: str
    confidence: float
    case_agreement_score: float

@router.post("/rag/retrieve-similar-cases")
async def retrieve_similar_cases(req: RAGRetrievalRequest):
    """
    检索相似患者并进行RAG推理
    
    返回:
    - 最相似的K个患者（已验证诊断）
    - LLM基于这些患者的推理
    - 综合推荐诊断
    """
    
    rag_report = rag_engine.retrieve_and_reason(
        query_patient={
            'patient_id': req.patient_id,
            **req.concept_features,
            **req.morphology,
        },
        k=req.k,
        use_bm25=True
    )
    
    return RAGRetrievalResponse(
        query_patient_id=rag_report.query_patient_id,
        similar_cases=rag_report.similar_cases,
        rag_reasoning=rag_report.rag_reasoning,
        recommended_stage=rag_report.recommendation,
        confidence=rag_report.confidence,
        case_agreement_score=calculate_case_agreement(
            rag_report.similar_cases
        )
    )

@router.post("/rag/build-vector-db")
async def build_vector_db():
    """
    构建或更新向量数据库
    
    批量处理clinical_data.json中的所有患者
    """
    
    try:
        rag_engine.vector_db.bulk_add_from_json(
            'data/clinical_data.json'
        )
        return {"status": "success", "message": "Vector DB built successfully"}
    except Exception as e:
        return {"status": "error", "message": str(e)}
```

#### **Step 2.2.4: 前端集成** (1.5周)

**文件创建**: `components/RAGRetrievalPanel.tsx`

```typescript
'use client'

import { useState } from 'react'
import { SimilarCase, RAGReport } from '@/types'

export function RAGRetrievalPanel({ patient, diagnosis }: Props) {
  const [isLoading, setIsLoading] = useState(false)
  const [ragReport, setRagReport] = useState<RAGReport | null>(null)
  const [expandedCase, setExpandedCase] = useState<string | null>(null)

  const handleRetrieveSimilarCases = async () => {
    setIsLoading(true)
    try {
      const response = await fetch(
        'http://localhost:8001/api/rag/retrieve-similar-cases',
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            patient_id: patient.id_short,
            concept_features: diagnosis,
            morphology: {
              diameter_mm: 42.5,
              thickness_mm: 2.1,
            },
            k: 5
          })
        }
      )
      
      const data = await response.json()
      setRagReport(data)
    } finally {
      setIsLoading(false)
    }
  }

  return (
    <div className="space-y-4">
      <button 
        onClick={handleRetrieveSimilarCases}
        disabled={isLoading}
        className="px-4 py-2 bg-green-600 text-white rounded hover:bg-green-700 disabled:opacity-50"
      >
        {isLoading ? '检索中...' : '🔍 RAG检索相似病例'}
      </button>

      {ragReport && (
        <div className="border rounded-lg p-4 space-y-3">
          {/* 推荐诊断 */}
          <div className="bg-green-50 p-3 rounded">
            <div className="flex items-center justify-between">
              <span className="font-semibold">RAG推荐诊断:</span>
              <span className="text-lg font-bold text-green-700">
                {ragReport.recommended_stage}
              </span>
              <span className="text-sm text-gray-600">
                置信度: {Math.round(ragReport.confidence * 100)}%
              </span>
            </div>
            <div className="text-xs text-gray-600 mt-1">
              参考患者诊断一致性: {Math.round(ragReport.case_agreement_score * 100)}%
            </div>
          </div>

          {/* 相似患者列表 */}
          <div className="border-t pt-3">
            <h4 className="font-semibold mb-2">👥 最相似的5个历史患者</h4>
            
            <div className="space-y-2">
              {ragReport.similar_cases.map((case_, idx) => (
                <div 
                  key={case_.patient_id}
                  className="border rounded p-2 bg-gray-50 cursor-pointer hover:bg-gray-100"
                  onClick={() => setExpandedCase(
                    expandedCase === case_.patient_id 
                      ? null 
                      : case_.patient_id
                  )}
                >
                  {/* 患者基本信息 */}
                  <div className="flex items-center justify-between">
                    <span className="font-semibold">
                      患者{idx + 1} ({case_.patient_id})
                    </span>
                    <div className="flex gap-3 text-sm">
                      <span className="bg-blue-100 px-2 py-1 rounded">
                        相似度: {(case_.similarity * 100).toFixed(0)}%
                      </span>
                      <span className="font-bold text-green-700">
                        T{case_.t_stage}N{case_.n_stage}
                      </span>
                      <span className="text-gray-600">
                        {case_.age}岁
                      </span>
                    </div>
                  </div>

                  {/* 详细信息（可展开） */}
                  {expandedCase === case_.patient_id && (
                    <div className="mt-2 pt-2 border-t text-sm text-gray-700 space-y-1">
                      <p>性别: {case_.gender}</p>
                      <p>3年生存率: {case_.survival_3y}%</p>
                      <p className="text-xs text-green-600">✓ 已通过病理金标准验证</p>
                    </div>
                  )}
                </div>
              ))}
            </div>
          </div>

          {/* LLM推理说明 */}
          <div className="border-t pt-3 bg-blue-50 p-3 rounded">
            <h4 className="font-semibold mb-2">💡 RAG推理依据</h4>
            <p className="text-sm text-gray-800 whitespace-pre-wrap">
              {ragReport.rag_reasoning}
            </p>
          </div>
        </div>
      )}
    </div>
  )
}

interface RAGReport {
  query_patient_id: string
  similar_cases: SimilarCase[]
  rag_reasoning: string
  recommended_stage: string
  confidence: number
  case_agreement_score: number
}

interface SimilarCase {
  patient_id: string
  similarity: float
  age: number
  gender: string
  t_stage: string
  n_stage: string
  survival_3y: float
}
```

**修改文件**: `components/DiagnosisPanel.tsx`

```typescript
import { RAGRetrievalPanel } from './RAGRetrievalPanel'

export function DiagnosisPanel({ patient, ...props }) {
  return (
    <div>
      {/* 现有诊断内容 */}
      <ExistingDiagnosisContent {...props} />
      
      {/* 新增RAG检索面板 */}
      <RAGRetrievalPanel patient={patient} diagnosis={props.diagnosis} />
    </div>
  )
}
```

### 2.3 测试与验证

**集成测试**: `tests/test_rag.py`

```python
import pytest
from api.rag_reasoning import RAGReasoningEngine

@pytest.fixture
def rag_engine():
    return RAGReasoningEngine()

def test_patient_vectorization(rag_engine):
    """测试患者向量化"""
    patient = {
        'c1': 75, 'c2': 60, 'c3': 50,
        'age': 65, 'tumor_length': 8.5
    }
    vector = rag_engine._vectorize_patient(patient)
    assert vector.shape[0] == 384  # 256 + 128

def test_similar_case_retrieval():
    """测试相似患者检索"""
    response = client.post(
        "/api/rag/retrieve-similar-cases",
        json={
            "patient_id": "test_001",
            "concept_features": {"c1": 75, "c2": 60},
            "morphology": {"diameter_mm": 42.5},
            "k": 5
        }
    )
    assert response.status_code == 200
    data = response.json()
    assert len(data['similar_cases']) == 5
    assert data['case_agreement_score'] >= 0

def test_rag_reasoning_consistency():
    """测试RAG推理一致性"""
    # 多次查询同一患者，结果应该一致
    for _ in range(3):
        response1 = retrieve_similar_cases(patient_id="001")
        # 由于LLM的随机性，只验证结构一致性
        assert 'recommended_stage' in response1
        assert 'confidence' in response1
```

### 2.4 验收标准

| 指标 | 标准 |
|------|------|
| **检索准确率** | 相似患者与查询患者的相似度≥0.7 |
| **推理准确率** | ≥80% (对比病理金标准) |
| **案例一致性** | 相似患者的诊断一致性≥60% |
| **响应时间** | <10秒 (向量检索 + LLM推理) |
| **覆盖率** | 能检索所有类型患者 (T1-T4, N0-N3) |
| **多样性** | Top-5患者特征分布散度>0.5 |

---

## 系统架构

### 完整数据流

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        FRONTEND (Next.js 16)                             │
├─────────────────────────────────────────────────────────────────────────┤
│  PatientList → DiagnosisPanel → ConceptReasoning                         │
│                    ├─ Traditional Algorithm (T/N calculation)            │
│                    ├─ AgentReportPanel (LLM multi-turn reasoning)        │
│                    └─ RAGRetrievalPanel (Similar cases + LLM inference)  │
└──────────────────────────┬──────────────────────────────────────────────┘
                           │ HTTP REST API
        ┌──────────────────┼──────────────────┐
        │                  │                  │
┌───────▼────────┐ ┌──────▼────────┐ ┌──────▼────────┐
│ /analyze       │ │ /agent/*      │ │ /rag/*        │
│ (Image)        │ │ (LLM)         │ │ (Vector DB)   │
└────────────────┘ └───────────────┘ └───────────────┘
        │                  │                  │
        └──────────────────┼──────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────┐
│           BACKEND (FastAPI, Port 8001)                  │
├──────────────────────────────────────────────────────────┤
│  ┌─────────────────────────────────────────────────────┐ │
│  │ Image Analysis Module (Current)                    │ │
│  ├─ Load ultrasound images                            │ │
│  ├─ ExplainableFeatureExtractorV4 (Algorithms)        │ │
│  ├─ SII/BCI/CRI calculation                           │ │
│  └─ Matplotlib visualization                          │ │
│  ┌─────────────────────────────────────────────────────┐ │
│  │ LLM Integration Module (New - Task 1)              │ │
│  ├─ OpenAI/Anthropic client                           │ │
│  ├─ Prompt templates (Medical)                        │ │
│  ├─ Multi-turn reasoning engine (Agent)               │ │
│  └─ Diagnosis report synthesis                        │ │
│  ┌─────────────────────────────────────────────────────┐ │
│  │ Vector DB & RAG Module (New - Task 2)              │ │
│  ├─ Chroma vector database                            │ │
│  ├─ Patient embedding (clinical + morphology)         │ │
│  ├─ Similarity retrieval (cosine)                     │ │
│  ├─ BM25 re-ranking                                   │ │
│  └─ RAG reasoning with similar cases                  │ │
└──────────────────────────────────────────────────────────┘
        │                  │                  │
        │                  │                  │
┌───────▼──────┐ ┌────────▼──────┐ ┌────────▼──────┐
│ Image Files  │ │ LLM Models    │ │ Vector Store  │
│ (JPEG)       │ │ (GPT-4)       │ │ (Chroma)      │
│ /data/       │ │ External API  │ │ /data/vectors │
└──────────────┘ └───────────────┘ └───────────────┘
        │                  │                  │
        └──────────────────┼──────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────┐
│           PERSISTENT DATA LAYER                         │
├──────────────────────────────────────────────────────────┤
│  • Clinical data JSON (已有)                           │
│  • Patient concept features (已有)                     │
│  • Ultrasound images (已有)                            │
│  • Vector embeddings (新增)                            │
│  • Diagnosis history (新增)                            │
└──────────────────────────────────────────────────────────┘
```

---

## 实施时间表

### Phase 1: 基础设施 (Week 1-2)

| 任务 | 周 | 工作量 | 负责 |
|------|-----|--------|------|
| LLM API集成 | W1 | 3天 | Backend |
| 环境配置与密钥管理 | W1 | 1天 | DevOps |
| 后端依赖更新 | W1 | 0.5天 | Backend |
| 向量数据库选型与安装 | W2 | 2天 | Backend |
| 患者数据向量化脚本 | W2 | 3天 | Backend |
| **小计** | **2周** | **9.5天** | |

### Phase 2: Agent实现 (Week 3-5)

| 任务 | 周 | 工作量 | 负责 |
|------|-----|--------|------|
| Prompt工程 | W3 | 4天 | ML Engineer |
| Agent多轮推理引擎 | W3-W4 | 5天 | Backend |
| 后端API端点开发 | W4 | 3天 | Backend |
| 前端AgentPanel集成 | W4-W5 | 3天 | Frontend |
| 单元测试与验证 | W5 | 3天 | QA |
| **小计** | **3周** | **18天** | |

### Phase 3: RAG实现 (Week 6-8)

| 任务 | 周 | 工作量 | 负责 |
|------|-----|--------|------|
| 向量数据库构建与索引 | W6 | 3天 | Backend |
| BM25混合检索实现 | W6 | 2天 | Backend |
| RAG推理引擎 | W7 | 4天 | Backend |
| 后端API端点开发 | W7 | 2天 | Backend |
| 前端RAGPanel集成 | W7-W8 | 3天 | Frontend |
| 集成测试与验证 | W8 | 3天 | QA |
| **小计** | **3周** | **17天** | |

### Phase 4: 测试与部署 (Week 9)

| 任务 | 周 | 工作量 | 负责 |
|------|-----|--------|------|
| 端到端测试 (50例患者) | W9 | 2天 | QA |
| 性能优化 | W9 | 2天 | Backend |
| 医学验证 (医生审查) | W9 | 1.5天 | Clinical |
| 文档编写与部署手册 | W9 | 1.5天 | Tech Writer |
| **小计** | **1周** | **7天** | |

### **总耗时**: 9周 (约2个月)

---

## 技术栈与依赖

### 后端依赖

```
# LLM
openai>=1.3.0                          # OpenAI API
anthropic>=0.7.0                       # Anthropic API (可选)
langchain>=0.1.0                       # LLM框架
langchain-openai>=0.0.5

# 向量数据库
chromadb>=0.4.0                        # 向量存储
chroma-hnswlib>=0.4.0                  # HNSW索引
rank-bm25>=0.2.2                       # BM25排序
sentence-transformers>=2.2.0           # 文本embedding

# 数据处理
numpy>=1.24.0
scipy>=1.11.0
scikit-learn>=1.3.0
pandas>=2.0.0

# 图像处理
opencv-python>=4.8.0
matplotlib>=3.7.0
pillow>=10.0.0

# 服务框架
fastapi>=0.104.0
uvicorn>=0.24.0
pydantic>=2.5.0

# 工具
python-dotenv>=1.0.0                   # 环境变量
requests>=2.31.0
```

### 前端依赖

```json
{
  "next": "16.0.3",
  "react": "19.2.0",
  "typescript": "^5.3.0",
  "recharts": "^3.5.0",                // 图表
  "react-window": "^2.2.3",            // 虚拟滚动
  "lucide-react": "^0.554.0",          // 图标
  "html2canvas": "^1.4.1",             // 截图
  "jspdf": "^3.0.4",                   // PDF导出
  "zod": "^4.3.6",                     // 类型验证
  "react-hot-toast": "^2.6.0"          // 提示框
}
```

### 部署环境

- **Python**: 3.9+
- **Node.js**: 18+
- **OS**: Linux (推荐) / macOS / Windows
- **GPU** (可选): NVIDIA CUDA 11.8+ (用于向量计算加速)
- **存储**: 至少10GB (向量库 + 图像缓存)

### API密钥配置

```bash
# .env 文件
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...  # 可选
LLM_PROVIDER=openai            # 选择提供商

# 向量数据库
CHROMA_DB_PATH=/data/patient_vectors
```

---

## 关键风险与应对

### 风险1: LLM成本过高

**风险**: OpenAI API 按token计费，大规模诊断可能导致成本飙升

**应对措施**:
- 在提示词中使用更好的Few-shot例子，减少token消耗
- 缓存常见查询结果
- 定期使用离线LLM（如Llama 3）进行A/B测试，评估成本收益
- 设置每月API调用预算告警

### 风险2: LLM推理与规则引擎冲突

**风险**: LLM给出的诊断与现有规则引擎不一致，导致医生困惑

**应对措施**:
- 在输出中明确标示"规则引擎结果"vs"LLM推理结果"
- 只在LLM置信度≥0.75时才向医生推荐
- 计算两者的分歧指数，高分歧时需要医生二审
- 定期监控LLM诊断准确率，如低于85%则降级为参考建议

### 风险3: 向量相似度检索不准确

**风险**: 检索到的"相似"患者实际并不相似，导致推理错误

**应对措施**:
- 设置相似度阈值，低于0.6的结果标记为"低可信度"
- 使用多模态embedding（临床 + 形态 + 文本），提高准确性
- 实施人工反馈机制：医生标记不匹配案例→重新调整embedding权重
- 定期进行"留一法交叉验证"，评估检索准确率

### 风险4: 性能瓶颈

**风险**: 向量检索 + LLM推理 + 图像分析 组合可能导致延迟过长

**应对措施**:
- 实施异步处理：报告生成提交→后台任务队列→邮件通知
- 向量检索使用HNSW索引加速（从O(n)降低到O(log n)）
- LLM调用使用缓存：相同特征的患者直接返回之前结果
- 如有GPU，使用CUDA加速向量计算

### 风险5: 医学伦理与监管

**风险**: AI诊断结果被医生或患者过度信任，导致诊疗风险

**应对措施**:
- 在UI上明确标示"辅助诊断工具，不作为最终诊断依据"
- 医生必须手动确认诊断分期，系统不能自动提交
- 建立诊断追溯日志：记录所有AI推荐、医生决策、最终病理结果
- 定期进行多中心验证研究
- 获得医疗法律顾问的审查

### 风险6: 数据隐私

**风险**: 患者数据发送到外部LLM API (OpenAI等)，存在隐私泄露风险

**应对措施**:
- 仅发送关键临床指标（数值）到OpenAI，不发送患者ID/姓名
- 评估本地部署选项（LLaMA 3、Ollama等私有LLM）
- 签署数据处理协议 (DPA)
- 定期审计LLM供应商的数据安全措施

---

## 附录：项目结构更新

实施后的项目结构:

```
gastricTstaging/
├── api/
│   ├── explainable_api.py          (已有 → 新增Agent/RAG路由)
│   ├── llm_integration.py          (新增 ← LLM API客户端)
│   ├── agent.py                    (新增 ← Agent推理引擎)
│   ├── rag_reasoning.py            (新增 ← RAG引擎)
│   ├── vector_db.py                (新增 ← 向量数据库管理)
│   ├── prompts/
│   │   └── medical_prompts.py      (新增 ← 医学Prompt模板)
│   └── requirements.txt            (更新 ← 新增依赖)
│
├── components/
│   ├── DiagnosisPanel.tsx          (更新 ← 集成新面板)
│   ├── AgentReportPanel.tsx        (新增 ← Agent报告面板)
│   └── RAGRetrievalPanel.tsx       (新增 ← RAG检索面板)
│
├── tests/
│   ├── test_agent.py               (新增)
│   ├── test_rag.py                 (新增)
│   └── test_integration.py         (新增 ← E2E测试)
│
├── data/
│   └── patient_vectors/            (新增 ← Chroma向量库)
│
├── docs/
│   ├── Agent_Implementation.md      (新增 ← 详细实施指南)
│   ├── RAG_Implementation.md        (新增 ← RAG指南)
│   ├── API_Reference.md            (更新)
│   └── Deployment_Guide.md         (新增)
│
├── .env                            (新增 ← API密钥)
└── .env.example                    (新增 ← 配置模板)
```

---

## 验收清单

### Phase 1检验
- [ ] OpenAI API正常调用，返回医学文本
- [ ] 环境变量配置完成，无硬编码密钥
- [ ] Chroma向量库成功初始化
- [ ] 所有患者数据成功向量化（进度条≥99%）

### Phase 2检验
- [ ] Agent多轮推理端点可调用 (`/api/agent/generate-report`)
- [ ] LLM推理结果格式正确（JSON）
- [ ] AgentPanel前端正常显示推理过程
- [ ] 单元测试通过率≥95%
- [ ] Agent诊断准确率≥85% (测试集30例)

### Phase 3检验
- [ ] 向量检索端点可调用 (`/api/rag/retrieve-similar-cases`)
- [ ] 检索结果中相似度≥0.7的患者占≥80%
- [ ] RAGPanel前端正常展示相似患者列表
- [ ] 集成测试通过率≥95%
- [ ] RAG推荐诊断准确率≥80% (测试集30例)

### Phase 4检验
- [ ] 端到端流程完整：从患者输入→特征→Agent推理→RAG检索→最终报告
- [ ] 诊断准确率≥82% (综合50例)
- [ ] 平均诊断耗时<30秒
- [ ] 医生可用性评分≥4/5 (医学团队评审)
- [ ] 文档完整，包括部署、API、故障排查

---

**文档作者**: AI Development Team  
**最后更新**: 2026-01-25  
**状态**: 待批准
```

---

## 📝 使用建议

这份方案文档可以直接保存为 **`IMPLEMENTATION_PLAN_Agent_RAG.md`** 到项目根目录。主要特点：

✅ **具体可执行** - 每个步骤都列出文件路径、代码框架、API端点  
✅ **时间规划清晰** - 9周分解，每周工作量明确  
✅ **风险预评估** - 6大风险及应对方案，便于项目经理评估  
✅ **前后端完整** - 后端API到前端UI全覆盖  
✅ **质量可追踪** - 清晰的验收标准和测试用例  

如果你需要我调整任何部分（如时间表、技术选型、成本预估等），或者需要更详细的代码实现示例，请告诉我！---

## 📝 使用建议

这份方案文档可以直接保存为 **`IMPLEMENTATION_PLAN_Agent_RAG.md`** 到项目根目录。主要特点：

✅ **具体可执行** - 每个步骤都列出文件路径、代码框架、API端点  
✅ **时间规划清晰** - 9周分解，每周工作量明确  
✅ **风险预评估** - 6大风险及应对方案，便于项目经理评估  
✅ **前后端完整** - 后端API到前端UI全覆盖  
✅ **质量可追踪** - 清晰的验收标准和测试用例  

如果你需要我调整任何部分（如时间表、技术选型、成本预估等），或者需要更详细的代码实现示例，请告诉我！