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
llm = LLMProvider('gemma3:12b')
# llm = LLMProvider('openai')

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
