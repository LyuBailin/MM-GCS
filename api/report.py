from fastapi import APIRouter, HTTPException, FastAPI
from pydantic import BaseModel
from .llm_integration import LLMProvider
from .tavily_service import TavilyService
from .prompts.medical_prompts import (
    DIAGNOSTIC_PROMPT_TEMPLATE,
    TREATMENT_RECOMMENDATION_PROMPT,
    SYNTHESIS_PROMPT
)
from typing import Any, Dict, List, Optional
import json

# 配置日志
import logging
from logging.handlers import RotatingFileHandler
handler = RotatingFileHandler('app.log', maxBytes=10*1024*1024, backupCount=5)
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logger.addHandler(handler)

from fastapi.middleware.cors import CORSMiddleware

router = APIRouter()

# 初始化服务
tavily_service = TavilyService()
llm_treatment = LLMProvider(provider="ollama", model_id='deepseek-r1:8b')

def extract_json_from_treatment(output: str) -> Dict[str, Any]:
    """
    从 LLM 输出中提取 JSON 内容
    
    Args:
        output: LLM 输出的文本，可能包含 Markdown 代码块标记
    
    Returns:
        解析后的 JSON 字典
    """
    # 移除 Markdown 代码块标记
    output = output.strip()
    
    # 处理 ```json 代码块
    if output.startswith('```json'):
        output = output[7:].strip()
        if output.endswith('```'):
            output = output[:-3].strip()
    # 处理 ``` 代码块
    elif output.startswith('```'):
        output = output[3:].strip()
        if output.endswith('```'):
            output = output[:-3].strip()
    
    # 查找第一个 { 和最后一个 } 来提取 JSON
    start_idx = output.find('{')
    end_idx = output.rfind('}')
    if start_idx != -1 and end_idx != -1:
        json_str = output[start_idx:end_idx+1]
        return json.loads(json_str)
    # 如果找不到，尝试直接解析整个输出
    return json.loads(output)
    
class RAGReport(BaseModel):
    """RAG推理报告"""
    query_patient_id: str
    rag_reasoning: str
    recommendation: Dict
    confidence: float

class PatientDiagnosisRequest(BaseModel):
    patient_id: str
    rag_report: RAGReport  # 新增：RAG推理报告
    clinical_data: Optional[Dict[str, Any]] = None

class DiagnosisReport(BaseModel):
    summary: str
    treatment_recommendation: str
    prognosis: str
    follow_up: str
    notes: str


@router.post("/generate-report")
async def generate_enhanced_report(req: PatientDiagnosisRequest):
    """
    基于Agent的多模态报告生成
    
    工作流:
    1. 接收RAG推理报告
    2. 搜索 NCCN 指南
    3. LLM推理（治疗建议，使用 deepseek-r1:8b）
    4. LLM综合报告
    """
    
    try:
        # Stage 1: 接收RAG推理报告
        rag_report = req.rag_report
        recommendation = rag_report.recommendation
        
        # 提取诊断结果
        t_stage = recommendation.get('recommended_t_stage', 'TBD')
        n_stage = recommendation.get('recommended_n_stage', 'N0')
        confidence = rag_report.confidence
        reasoning = rag_report.rag_reasoning
        
        # Stage 2: 搜索 NCCN 指南
        search_query = f"stage {t_stage}{n_stage} gastric cancer treatment"
        nccn_results = tavily_service.search_nccn_guidelines(search_query)
        
        # 格式化搜索结果
        nccn_context = "\n".join([
            f"- {result['title']}: {result['content']}..." 
            for result in nccn_results.get('results', [])
        ])

        logger.info(f"NCCN 指南搜索结果: {nccn_context}...")

        # Stage 3: 治疗建议（使用 deepseek-r1:8b）
        clinical_data = req.clinical_data or {}
        treatment_prompt = f"""
                            你是一位资深胃癌治疗专家，根据 NCCN 指南和患者情况，提供个性化治疗建议与诊断报告。
                            **基本信息**：
                            - 性别: {clinical_data.get('sex', '未知')} | 年龄: {clinical_data.get('age', '未知')}岁
                            - 肿瘤大小: 长径{clinical_data.get('tumorSize', {}).get('length', '?')}cm × 厚径{clinical_data.get('tumorSize', {}).get('thickness', '?')}cm
                            - 超声位置: {clinical_data.get('location', '未知')}
                            - CEA: {'阳性' if clinical_data.get('biomarkers', {}).get('cea') == 1 else '阴性'}
                            - CA199: {'阳性' if clinical_data.get('biomarkers', {}).get('ca199') == 1 else '阴性'}
                            - 分化程度: {clinical_data.get('pathology', {}).get('differentiation', '未知')}
                            - Lauren分型: {clinical_data.get('pathology', {}).get('lauren', '未知')}
                            - 病理: {clinical_data.get('pathology', {}).get('type', '未知')}

                            患者诊断结果:
                            {{"t_stage": "{t_stage}", "n_stage": "{n_stage}", "confidence": {confidence}}}
                            诊断推理依据:
                            {reasoning}
                            
                            NCCN 指南相关信息:
                            {nccn_context}
                            
                            请提供:
                            1. 患者病情概述
                            2. 个性化治疗建议（考虑患者年龄、性别、分期等因素）
                            3. 治疗依据（引用 NCCN 指南的相关内容）
                            4. 预后评估
                            5. 注意事项
                            """
        treatment_prompt += """
                            **重要：请直接以纯JSON格式返回结果，不要包含任何其他文本、注释或markdown代码块标记。**
                            **JSON 必须包含以下所有字段：**
                            {
                            "summary": "患者基本情况、病情概述、诊断分析...",
                            "recommendation": "考虑患者年龄.. 性别... 分期 ... ，基于NCCN指南的标准治疗方案 （如手术、化疗、免疫治疗等）...",
                            "prognosis": "预后评估...",
                            "follow_up": "随访建议...",
                            "notes": "注意事项..."
                            }
                            """
        stage3_output = llm_treatment.invoke(treatment_prompt, max_tokens=2048)

        logger.info(f"LLM 治疗建议输出: {stage3_output}...")
        
        # 尝试解析JSON，如果失败则使用默认值
        try:
            stage3_data = extract_json_from_treatment(stage3_output)
        except json.JSONDecodeError:
            # 如果JSON解析失败，使用默认值
            stage3_data = {
                "summary": "患者基本情况、病情概述、诊断分析...",
                "recommendation": "基于NCCN指南的标准治疗方案",
                "prognosis": "预后评估...",
                "follow_up": "随访建议...",
                "notes": "注意事项..."
            }
        
        
        return DiagnosisReport(
            summary=stage3_data.get('summary'),
            treatment_recommendation=stage3_data.get('recommendation'),
            prognosis=stage3_data.get('prognosis'),
            follow_up=stage3_data.get('follow_up'),
            notes=stage3_data.get('notes')
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Create a new FastAPI instance for agent-related endpoints
report = FastAPI(
    title="Agent API",
    description="Agent-related endpoints for generating reports and handling patient data",
    version="1.0.0"
)

# 配置 CORS
report.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # 前端应用的地址
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include the agent router
report.include_router(router, prefix="/agent")

@report.get("/")
async def root():
    return {"message": "Agent API is running"}

@report.get("/health")
async def health_check():
    return {"status": "healthy"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(report, host="0.0.0.0", port=8003)