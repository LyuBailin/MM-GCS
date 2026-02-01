"""
可解释性分析 API 服务 V2
Explainable Analysis API Service V2

基于 V4 版本的边界分析算法，提供更专业的可视化

启动方式:
    uvicorn explainable_api:app --reload --port 8001

或者:
    python explainable_api.py
"""

import base64
import glob
import json
import os
import sys
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# 添加父目录到路径，以便导入 scripts 模块
sys.path.insert(0, str(Path(__file__).parent.parent))
import matplotlib

from scripts.explainable_features_v4 import ExplainableFeatureExtractorV4

matplotlib.use('Agg')
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import re

def extract_longest_id(s: str) -> str:
    """提取字符串中最长的连续数字作为ID"""
    # 提取所有连续数字串
    all_digits = re.findall(r"\d+", s)
    if all_digits:
        # 返回最长的那个数字串（即目标ID）
        return max(all_digits, key=len)
    return None

# ============================================================
# 日志配置
# ============================================================
import logging
from logging.handlers import RotatingFileHandler

# 配置日志
handler = RotatingFileHandler('app.log', maxBytes=10*1024*1024, backupCount=5)
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logger.addHandler(handler)

# ============================================================
# RAG (Retrieval-Augmented Generation) 集成模块
# ============================================================
import logging
from fastapi import APIRouter, HTTPException, status

try:
    from api.rag_reasoning import RAGReasoningEngine
except ImportError:
    try:
        from rag_reasoning import RAGReasoningEngine
    except ImportError:
        RAGReasoningEngine = None
        logging.warning("RAGReasoningEngine not available. RAG endpoints will be disabled.")

try:
    from api.agent import router as agent_router
except ImportError:
    try:
        from agent import router as agent_router
    except ImportError:
        agent_router = None
        logging.warning("Agent router not available. Agent endpoints will be disabled.")

# 配置日志
logger = logging.getLogger(__name__)

# RAG 配置常量
DEFAULT_K_SIMILAR_CASES = 5
# 使用绝对路径（相对于此脚本的父目录）
_API_DIR = Path(__file__).parent
_PROJECT_ROOT = _API_DIR.parent
CLINICAL_DATA_PATH = str(_PROJECT_ROOT / "gastric-scan-next" / "data" / "clinical_data.json")

# 创建 RAG 路由器
router = APIRouter(prefix="/rag", tags=["RAG"])

# 初始化 RAG 引擎（如果可用）
rag_engine = RAGReasoningEngine() if RAGReasoningEngine else None


# ============ Pydantic 模型定义 ============
class RAGRetrievalRequest(BaseModel):
    """RAG 检索请求模型"""
    patient_id: str
    concept_features: Dict[str, Any]
    morphology: Dict[str, Any]
    clinical_data: Optional[Dict[str, Any]] = None  # 原始临床数据（前端 patient.clinical）
    k: int = DEFAULT_K_SIMILAR_CASES  # 检索相似患者数


class SimilarCaseDetail(BaseModel):
    """相似病例详情模型"""
    patient_id: str
    similarity: float
    age: int = 0
    gender: str = "未知"
    t_stage: str = "未知"
    n_stage: str = "未知"


class RAGRetrievalResponse(BaseModel):
    """RAG 检索响应模型"""
    query_patient_id: str
    similar_cases: List[SimilarCaseDetail]
    rag_reasoning: str
    recommended_stage: str
    confidence: float
    case_agreement_score: float


class UnifiedSimilarCase(BaseModel):
    """统一检索 - 相似病例（含完整元数据）"""
    patient_id: str
    similarity: float
    metadata: Dict[str, Any] = {}


class UnifiedRetrievalResponse(BaseModel):
    """统一检索响应模型 - 返回完整元数据供前端多模态融合"""
    query_patient_id: str
    similar_cases: List[UnifiedSimilarCase]
    rag_reasoning: str
    recommended_stage: str
    confidence: float
    case_agreement_score: float


# ============ 辅助函数 ============
def calculate_case_agreement(similar_cases: list) -> float:
    """
    计算相似病例之间的一致性得分

    Args:
        similar_cases: 相似病例列表（dict 或 SimilarCaseDetail）

    Returns:
        一致性得分 (0-1)，1表示完全一致
    """
    if not similar_cases or len(similar_cases) < 2:
        return 1.0

    # 统计 T 分期的分布（兼容 dict 和 Pydantic model）
    stages = [
        case.get('t_stage') if isinstance(case, dict) else case.t_stage
        for case in similar_cases
    ]
    stages = [s for s in stages if s is not None]
    if not stages:
        return 1.0
    most_common_stage = max(set(stages), key=stages.count)
    agreement_count = stages.count(most_common_stage)

    return agreement_count / len(stages)


# ============ RAG API 端点 ============
@router.post("/retrieve-similar-cases", response_model=RAGRetrievalResponse)
async def retrieve_similar_cases(req: RAGRetrievalRequest):
    """
    检索相似患者并进行 RAG 推理

    **功能说明：**
    - 基于患者特征检索最相似的 K 个已验证患者
    - 使用 LLM 基于相似患者进行推理
    - 返回综合诊断推荐和置信度

    **参数：**
    - patient_id: 待查询患者 ID
    - clinical_data: 原始临床数据（与 clinical_data.json 同结构，优先使用）
    - concept_features: 备用特征（向后兼容）
    - morphology: 形态学特征（可选）
    - k: 检索的相似患者数量（默认 5）

    **返回：**
    - 最相似的 K 个患者详情
    - LLM 推理结果
    - 推荐诊断和置信度
    - 病例一致性评分
    """
    if rag_engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG service is not available. Please check RAGReasoningEngine initialization."
        )

    try:
        # 构建查询患者特征
        if req.clinical_data:
            # 优先使用原始临床数据，通过 _convert_json_patient 统一编码
            query_patient = rag_engine.vector_db._convert_json_patient(req.clinical_data)
            query_patient['patient_id'] = extract_longest_id(req.patient_id)
        else:
            # 向后兼容：使用 concept_features 中的已编码特征
            query_patient = {
                'patient_id': extract_longest_id(req.patient_id),
            }
            if req.concept_features:
                numeric_features = ['sex', 'age', 'tumor_length', 'tumor_thickness',
                                    'location', 'cea', 'ca199', 'differentiation', 'lauren']
                for feat in numeric_features:
                    if feat in req.concept_features:
                        query_patient[feat] = req.concept_features[feat]
            if req.morphology:
                query_patient.update(req.morphology)

        logger.info(f"Query patient features: {query_patient}")
        logger.info(f"Retrieving similar cases for patient: {query_patient['patient_id']}, k={req.k}")

        # 执行 RAG 检索和推理
        rag_report = rag_engine.retrieve_and_reason(
            query_patient=query_patient,
            k=req.k,
            use_bm25=True,
        )

        # 计算病例一致性
        case_agreement = calculate_case_agreement(rag_report.similar_cases)

        logger.info(f"Retrieved {len(rag_report.similar_cases)} similar cases, agreement: {case_agreement:.2f}")

        # 将原始 dict 转换为 SimilarCaseDetail
        sex_map = {0: "F", 1: "M"}  # Female, Male
        t_map = {0: "T0", 1: "T1", 2: "T2", 3: "T3", 4: "T4a", 5: "T4b"}
        n_map = {0: "N0", 1: "N1", 2: "N2", 3: "N3", 4: "N(数个)"}

        similar_details = []
        for c in rag_report.similar_cases:
            similar_details.append(SimilarCaseDetail(
                patient_id=str(c.get("patient_id", "unknown")),
                similarity=float(c.get("similarity", 0)),
                age=int(c.get("age", 0)),
                gender=sex_map.get(c.get("sex", 0), "Unknown"),
                t_stage=t_map.get(c.get("t_stage"), str(c.get("t_stage", "未知"))),
                n_stage=n_map.get(c.get("n_stage"), str(c.get("n_stage", "未知"))),
            ))

        # 提取推荐分期字符串
        rec = rag_report.recommendation
        if isinstance(rec, dict):
            recommended_stage = rec.get("recommended_t_stage", "")
            # 如果推荐为空或仍然是 "未知"，尝试从 raw_reasoning 再解析
            if not recommended_stage or recommended_stage == "未知":
                # 使用兜底结果中的推荐（如果有）
                if rec.get("extraction_failed"):
                    recommended_stage = rec.get("recommended_t_stage", "未知")
                else:
                    recommended_stage = "未知"
            if not recommended_stage:
                recommended_stage = "未知"
        else:
            recommended_stage = str(rec)

        return RAGRetrievalResponse(
            query_patient_id=rag_report.query_patient_id,
            similar_cases=similar_details,
            rag_reasoning=rag_report.rag_reasoning,
            recommended_stage=recommended_stage,
            confidence=rag_report.confidence,
            case_agreement_score=case_agreement
        )

    except AttributeError as e:
        logger.error(f"RAG report attribute error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Invalid RAG report structure: {str(e)}"
        )
    except Exception as e:
        logger.error(f"Error in RAG retrieval: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"RAG retrieval failed: {str(e)}"
        )


@router.post("/unified-retrieve", response_model=UnifiedRetrievalResponse)
async def unified_retrieve(req: RAGRetrievalRequest):
    """
    统一多模态检索端点

    与 /retrieve-similar-cases 共享相同的后端 RAG 流水线，
    但返回每个相似病例的完整临床元数据（而非仅 ID + 相似度），
    以便前端可进行图像纹理、物理参数等多维度融合排序。

    **返回**:
    - similar_cases: 每个病例包含完整 metadata dict
    - rag_reasoning: LLM 推理文本
    - recommended_stage, confidence, case_agreement_score
    """
    if rag_engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG service is not available."
        )

    try:
        # 构建查询患者特征（复用已有逻辑）
        if req.clinical_data:
            query_patient = rag_engine.vector_db._convert_json_patient(req.clinical_data)
            query_patient['patient_id'] = extract_longest_id(req.patient_id)
        else:
            query_patient = {
                'patient_id': extract_longest_id(req.patient_id),
            }
            if req.concept_features:
                numeric_features = ['sex', 'age', 'tumor_length', 'tumor_thickness',
                                    'location', 'cea', 'ca199', 'differentiation', 'lauren']
                for feat in numeric_features:
                    if feat in req.concept_features:
                        query_patient[feat] = req.concept_features[feat]
            if req.morphology:
                query_patient.update(req.morphology)

        logger.info(f"[unified-retrieve] Query patient: {query_patient.get('patient_id')}, k={req.k}")

        rag_report = rag_engine.retrieve_and_reason(
            query_patient=query_patient,
            k=req.k,
            use_bm25=True,
        )

        case_agreement = calculate_case_agreement(rag_report.similar_cases)

        sex_map = {0: "F", 1: "M"}
        t_map = {0: "T0", 1: "T1", 2: "T2", 3: "T3", 4: "T4a", 5: "T4b"}
        n_map = {0: "N0", 1: "N1", 2: "N2", 3: "N3", 4: "N(数个)"}
        diff_map = {1: "高分化", 2: "中分化", 3: "中-低分化", 4: "低分化", 5: "不确定"}
        lauren_map = {1: "肠型", 2: "弥漫型", 3: "混合型", 4: "不确定"}

        unified_cases = []
        for c in rag_report.similar_cases:
            pid = str(c.get("patient_id", "unknown"))
            sim = float(c.get("similarity", 0))
            metadata = {
                "age": c.get("age"),
                "sex": c.get("sex"),
                "gender": sex_map.get(c.get("sex", -1), "Unknown"),
                "t_stage": t_map.get(c.get("t_stage"), str(c.get("t_stage", ""))),
                "n_stage": n_map.get(c.get("n_stage"), str(c.get("n_stage", ""))),
                "tumor_length": c.get("tumor_length"),
                "tumor_thickness": c.get("tumor_thickness"),
                "location": c.get("location"),
                "cea": c.get("cea"),
                "ca199": c.get("ca199"),
                "differentiation": diff_map.get(c.get("differentiation"), str(c.get("differentiation", ""))),
                "lauren": lauren_map.get(c.get("lauren"), str(c.get("lauren", ""))),
                "pathology_text": c.get("pathology_text", ""),
            }
            # Remove None values to keep response clean
            metadata = {k: v for k, v in metadata.items() if v is not None}
            unified_cases.append(UnifiedSimilarCase(
                patient_id=pid,
                similarity=sim,
                metadata=metadata,
            ))

        # 提取推荐分期
        rec = rag_report.recommendation
        if isinstance(rec, dict):
            recommended_stage = rec.get("recommended_t_stage", "未知") or "未知"
        else:
            recommended_stage = str(rec)

        return UnifiedRetrievalResponse(
            query_patient_id=rag_report.query_patient_id,
            similar_cases=unified_cases,
            rag_reasoning=rag_report.rag_reasoning,
            recommended_stage=recommended_stage,
            confidence=rag_report.confidence,
            case_agreement_score=case_agreement,
        )

    except Exception as e:
        logger.error(f"[unified-retrieve] Error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Unified retrieval failed: {str(e)}"
        )


@router.post("/build-vector-db")
async def build_vector_db():
    """
    构建或更新向量数据库

    **功能说明：**
    - 批量处理 clinical_data.json 中的所有患者数据
    - 生成向量嵌入并存储到向量数据库
    - 用于后续的相似度检索

    **注意：**
    - 此操作可能需要较长时间
    - 建议在后台任务或离线执行
    """
    if rag_engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG service is not available."
        )

    try:
        logger.info(f"Building vector database from {CLINICAL_DATA_PATH}")

        rag_engine.vector_db.bulk_add_from_json(CLINICAL_DATA_PATH)

        logger.info("Vector database built successfully")
        return {
            "status": "success",
            "message": "Vector database built successfully",
            "data_source": CLINICAL_DATA_PATH
        }

    except FileNotFoundError:
        logger.error(f"Clinical data file not found: {CLINICAL_DATA_PATH}")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Clinical data file not found: {CLINICAL_DATA_PATH}"
        )
    except Exception as e:
        logger.error(f"Error building vector database: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to build vector database: {str(e)}"
        )

# ============ RAG 向量数据库状态查询 ============
@router.get("/vector-db-status")
async def vector_db_status():
    """
    查询向量数据库的当前状态

    **返回：**
    - patient_count: 已索引的患者数量
    - is_ready: 数据库是否已填充数据
    """
    if rag_engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG service is not available."
        )
    try:
        count = rag_engine.vector_db.get_patient_count()
        return {
            "status": "ok",
            "patient_count": count,
            "is_ready": count > 0,
        }
    except Exception as e:
        logger.error(f"Error checking vector DB status: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


# ============================================================

app = FastAPI(
    title="Gastric Cancer Explainable AI API V2",
    description="可解释性 AI 分析接口 - 基于多尺度法向梯度的边界验证算法 V4",
    version="2.0.0"
)


# CORS 配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境应该限制
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 挂载 RAG 路由器
if rag_engine is not None:
    app.include_router(router)
    logger.info("RAG endpoints enabled at /rag/*")
else:
    logger.warning("RAG endpoints disabled - RAGReasoningEngine not available")

# 挂载 Agent 路由器
if agent_router is not None:
    app.include_router(agent_router, prefix="/api")
    logger.info("Agent endpoints enabled at /api/agent/*")
else:
    logger.warning("Agent endpoints disabled - agent module not available")


# ============ 启动时自动填充向量数据库 ============
@app.on_event("startup")
async def _auto_populate_vector_db():
    """
    服务启动时检测向量数据库是否为空，若为空则自动从
    clinical_data.json 中批量导入，确保 RAG 检索可用。
    """
    if rag_engine is None:
        return
    try:
        count = rag_engine.vector_db.get_patient_count()
        if count > 0:
            logger.info(f"Vector DB already populated with {count} patients, skipping auto-build.")
            return

        # 尝试多种可能的路径
        candidate_paths = [
            Path(__file__).parent / "data" / "clinical_data.json",           # api/data/
            Path(__file__).parent.parent / "gastric-scan-next" / "data" / "clinical_data.json",
            Path(CLINICAL_DATA_PATH),
        ]
        data_path = None
        for p in candidate_paths:
            if p.exists():
                data_path = str(p)
                break

        if data_path is None:
            logger.warning(
                "Auto-populate skipped: clinical_data.json not found in any candidate path. "
                "Call POST /rag/build-vector-db manually after placing the file."
            )
            return

        logger.info(f"Vector DB is empty. Auto-populating from {data_path} ...")
        added, failed = rag_engine.vector_db.bulk_add_from_json(data_path)
        logger.info(f"Auto-populate complete: {added} patients added, {failed} failed.")
    except Exception as e:
        logger.error(f"Auto-populate vector DB failed: {e}", exc_info=True)


# 初始化特征提取器 V4
extractor = ExplainableFeatureExtractorV4(
    tolerance_pixels=8,
    track_offset=5,
    window_size=11,
    pixel_spacing=0.1,
    multi_scale=True,
    scales=[3, 5, 7]
)

# 数据目录配置
PROJECT_ROOT = Path(__file__).parent.parent
DATASET_DIRS = [
    PROJECT_ROOT / "Gastric_Cancer_Dataset_Cropped",          # 2025 (Default)
    PROJECT_ROOT / "Gastric_Cancer_Dataset_2024_Cropped",     # 2024 Surgery
    PROJECT_ROOT / "Gastric_Cancer_Dataset_2024_nac",         # 2024 NAC
    PROJECT_ROOT / "Gastric_Cancer_Dataset_2019_nac",         # 2019 NAC
    PROJECT_ROOT / "2019年直接手术/Cropped",                  # 2019 Surgery (if exists)
]

def find_image_path(image_name: str) -> Optional[Path]:
    """在所有数据集中查找图片"""
    for dataset_dir in DATASET_DIRS:
        if not dataset_dir.exists():
            continue
        
        # 尝试直接查找
        img_path = dataset_dir / "images" / image_name
        if img_path.exists():
            return img_path
            
    return None

def find_patient_images(patient_id: str) -> List[Path]:
    """查找病人的所有图片"""
    found_images = []
    seen_names = set()
    
    pattern = f"*{patient_id}*.jpg"
    
    for dataset_dir in DATASET_DIRS:
        if not dataset_dir.exists():
            continue
            
        images_dir = dataset_dir / "images"
        if not images_dir.exists():
            continue
            
        for img_path in images_dir.glob(pattern):
            if img_path.name not in seen_names:
                found_images.append(img_path)
                seen_names.add(img_path.name)
                
    return sorted(found_images)

def find_annotation_path(image_path: Path) -> Optional[Path]:
    """查找对应的标注文件"""
    # 假设标注文件在同级目录下的 ../annotations/ 中
    # 或者 image_path 是 .../images/xxx.jpg -> .../annotations/xxx.json
    
    # 方式1: 相对路径查找
    try:
        dataset_root = image_path.parent.parent
        json_name = image_path.stem + ".json"
        json_path = dataset_root / "annotations" / json_name
        if json_path.exists():
            return json_path
    except:
        pass
        
    return None


class AnalysisRequest(BaseModel):
    """分析请求"""
    patient_id: str
    image_name: Optional[str] = None
    analyze_all: bool = False  # 是否分析该病人所有图片


class ComprehensiveReportRequest(BaseModel):
    """综合报告请求"""
    patient_id: str


class MorphologyData(BaseModel):
    """形态学数据"""
    diameter_mm: Optional[float] = None
    area_mm2: Optional[float] = None
    circularity: Optional[float] = None
    irregularity: Optional[float] = None
    aspect_ratio: Optional[float] = None


class AlgorithmDetails(BaseModel):
    """算法详细结果"""
    num_weak_regions: int = 0
    num_breach_regions: int = 0
    num_high_risk_regions: int = 0
    continuity: float = 0.0
    mean_correlation: float = 0.0


class FourierData(BaseModel):
    """傅立叶边界描述子数据"""
    low_freq_energy: float = 0.0      # 低频能量占比（形状）
    mid_freq_energy: float = 0.0      # 中频能量占比（细节）
    high_freq_energy: float = 0.0     # 高频能量占比（不规则性）
    shape_complexity: float = 0.0     # 形状复杂度
    boundary_roughness: float = 0.0   # 边界粗糙度
    spectral_entropy: float = 0.0     # 频谱熵
    irregularity_index: float = 0.0   # 不规则性指数
    smoothness_index: float = 0.0     # 平滑度指数


class SingleImageResult(BaseModel):
    """单张图片分析结果"""
    image_name: str
    predicted_stage: Optional[str] = None
    confidence: Optional[str] = None
    sii: Optional[float] = None
    bci: Optional[float] = None
    cri: Optional[float] = None
    total_danger_regions: Optional[int] = None
    morphology: Optional[MorphologyData] = None
    explanation: Optional[str] = None
    visualization_base64: Optional[str] = None


class ComprehensiveSummary(BaseModel):
    """综合分析摘要"""
    final_stage: str
    final_confidence: str
    consensus_level: str  # High/Medium/Low - 各图片结果一致性
    avg_sii: float
    avg_bci: float
    avg_cri: float
    total_images: int
    stage_distribution: dict  # 各分期的图片数量
    key_findings: list  # 关键发现
    clinical_suggestion: str  # 临床建议


class AnalysisResponse(BaseModel):
    """分析响应"""
    success: bool
    patient_id: str
    predicted_stage: Optional[str] = None
    confidence: Optional[str] = None
    sii: Optional[float] = None
    bci: Optional[float] = None
    cri: Optional[float] = None
    composite_score: Optional[float] = None
    invasion_score: Optional[float] = None
    morphology: Optional[MorphologyData] = None
    fourier: Optional[FourierData] = None  # 傅立叶分析结果
    algorithm_details: Optional[AlgorithmDetails] = None
    explanation: Optional[str] = None
    total_danger_regions: Optional[int] = None
    # 多图分析结果
    all_images_results: Optional[list] = None
    comprehensive_summary: Optional[ComprehensiveSummary] = None
    visualization_base64: Optional[str] = None
    fourier_visualization_base64: Optional[str] = None  # 傅立叶可视化
    error: Optional[str] = None


def generate_visualization_base64(
    image: np.ndarray,
    gray: np.ndarray,
    contour: np.ndarray,
    result1: dict,
    result2: dict,
    result3: dict,
    results: dict
) -> str:
    """生成专业的可视化图像并返回 base64 编码"""
    
    # 设置专业配色
    plt.style.use('dark_background')
    
    # 自定义颜色映射
    risk_colors = ['#00C853', '#FFEB3B', '#FF9800', '#F44336']  # 绿-黄-橙-红
    risk_cmap = LinearSegmentedColormap.from_list('risk', risk_colors, N=256)
    
    fig = plt.figure(figsize=(16, 10), facecolor='#0a0a0a')
    
    # 主标题颜色
    stage = results['predicted_t_stage']
    stage_color = '#F44336' if 'T4' in stage else '#FF9800' if 'T3' in stage else '#4CAF50'
    
    fig.suptitle(
        f"Boundary Integrity Analysis: {stage} ({results['confidence']})",
        fontsize=14, fontweight='bold', color=stage_color, y=0.98
    )
    
    # ============ 第一行：三个主要可视化 ============
    
    strengths = result1['boundary_strengths']
    diffs = result2['diff_values']
    risks = result3['constrained_risk']
    diff_max = np.percentile(diffs, 95) if len(diffs) > 0 else 1
    
    # 1. 综合风险热图
    ax1 = fig.add_subplot(2, 3, 1)
    ax1.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    
    combined_risk = (1 - strengths) * 0.6 + risks * 0.4
    
    for i in range(len(contour) - 1):
        risk = combined_risk[i]
        color = risk_cmap(risk)
        ax1.plot([contour[i, 0], contour[i+1, 0]], 
                [contour[i, 1], contour[i+1, 1]], 
                color=color, linewidth=3, solid_capstyle='round')
    
    # 标注危险区域
    for region in result1['weak_regions']:
        mid = (region['start'] + region['end']) // 2
        if mid < len(contour):
            ax1.scatter(contour[mid, 0], contour[mid, 1], 
                       c='red', s=80, marker='x', linewidths=2, zorder=10)
    
    ax1.set_title(f'Risk Map - {stage}', fontsize=11, color='white', pad=10)
    ax1.axis('off')
    
    # 图例
    legend_elements = [
        mpatches.Patch(facecolor='#00C853', label='Low Risk'),
        mpatches.Patch(facecolor='#FFEB3B', label='Medium'),
        mpatches.Patch(facecolor='#F44336', label='High Risk'),
    ]
    ax1.legend(handles=legend_elements, loc='upper right', fontsize=8, 
              facecolor='#1a1a1a', edgecolor='#333')
    
    # 2. 梯度强度图
    ax2 = fig.add_subplot(2, 3, 2)
    ax2.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    
    for i in range(len(contour) - 1):
        strength = strengths[i]
        color = risk_cmap(1 - strength)
        ax2.plot([contour[i, 0], contour[i+1, 0]], 
                [contour[i, 1], contour[i+1, 1]], 
                color=color, linewidth=2.5)
    
    ax2.set_title(f'Gradient (SII: {results["sii"]:.2f})', fontsize=11, color='white', pad=10)
    ax2.axis('off')
    
    # 3. 曲率风险图
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    
    for i in range(len(contour) - 1):
        risk = risks[i]
        color = risk_cmap(np.clip(risk * 2, 0, 1))
        ax3.plot([contour[i, 0], contour[i+1, 0]], 
                [contour[i, 1], contour[i+1, 1]], 
                color=color, linewidth=2.5)
    
    ax3.set_title(f'Curvature Risk (CRI: {results["cri"]:.2f})', fontsize=11, color='white', pad=10)
    ax3.axis('off')
    
    # ============ 第二行：曲线图和报告 ============
    
    angles = np.linspace(0, 360, len(strengths), endpoint=False)
    
    # 4. 边界强度曲线
    ax4 = fig.add_subplot(2, 3, 4)
    ax4.fill_between(angles, strengths, alpha=0.3, color='#2196F3')
    ax4.plot(angles, strengths, color='#2196F3', linewidth=1.5, label='Boundary Strength')
    ax4.axhline(y=result1['adaptive_threshold'], color='#F44336', linestyle='--', 
               alpha=0.8, linewidth=1.5, label=f'Threshold ({result1["adaptive_threshold"]:.2f})')
    ax4.axhline(y=results['sii'], color='#4CAF50', linestyle=':', 
               alpha=0.8, linewidth=1.5, label=f'SII ({results["sii"]:.2f})')
    
    # 标记弱区域
    for region in result1['weak_regions']:
        ax4.axvspan(region['start'], region['end'], alpha=0.3, color='#F44336')
    
    ax4.set_xlabel('Angle (degrees)', fontsize=10, color='#888')
    ax4.set_ylabel('Gradient Strength', fontsize=10, color='#888')
    ax4.set_title('Boundary Gradient', fontsize=11, color='white', pad=10)
    ax4.legend(fontsize=8, loc='upper right', facecolor='#1a1a1a', edgecolor='#333')
    ax4.set_xlim(0, 360)
    ax4.set_ylim(0, 1)
    ax4.grid(True, alpha=0.2, color='#444')
    ax4.tick_params(colors='#888')
    ax4.set_facecolor('#0d0d0d')
    
    # 5. 双轨曲线
    ax5 = fig.add_subplot(2, 3, 5)
    ax5.plot(angles, result2['inner_values'], color='#2196F3', alpha=0.8, 
            linewidth=1.5, label='Inner')
    ax5.plot(angles, result2['outer_values'], color='#FF9800', alpha=0.8, 
            linewidth=1.5, label='Outer')
    ax5.fill_between(angles, result2['inner_values'], result2['outer_values'], 
                    alpha=0.2, color='#4CAF50')
    
    ax5.set_xlabel('Angle (degrees)', fontsize=10, color='#888')
    ax5.set_ylabel('Intensity', fontsize=10, color='#888')
    ax5.set_title('Bilinear Tracks', fontsize=11, color='white', pad=10)
    ax5.legend(fontsize=8, loc='upper right', facecolor='#1a1a1a', edgecolor='#333')
    ax5.set_xlim(0, 360)
    ax5.grid(True, alpha=0.2, color='#444')
    ax5.tick_params(colors='#888')
    ax5.set_facecolor('#0d0d0d')
    
    # 6. 诊断报告
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis('off')
    ax6.set_facecolor('#0d0d0d')
    
    morph = results.get('morphology', {})
    
    # 构建报告
    report_lines = [
        ('DIAGNOSIS SUMMARY', 'title'),
        ('-' * 32, 'line'),
        (f'Predicted: {stage}', 'result'),
        (f'Confidence: {results["confidence"]}', 'normal'),
        ('', 'space'),
        ('METRICS:', 'header'),
        ('-' * 32, 'line'),
        (f'  SII (Gradient):   {results["sii"]:.3f}', 'metric'),
        (f'  BCI (Boundary):   {results["bci"]:.3f}', 'metric'),
        (f'  CRI (Curvature):  {results["cri"]:.3f}', 'metric'),
        ('', 'space'),
        (f'Danger Zones: {results["total_danger_regions"]}', 'warning' if results["total_danger_regions"] > 10 else 'normal'),
        ('', 'space'),
        ('-' * 32, 'line'),
        (results['explanation'][:60] + '...', 'explanation'),
    ]
    
    y_pos = 0.95
    for text, style in report_lines:
        if style == 'title':
            ax6.text(0.05, y_pos, text, transform=ax6.transAxes, fontsize=12, 
                    fontweight='bold', color='white', fontfamily='monospace')
        elif style == 'line':
            ax6.text(0.05, y_pos, text, transform=ax6.transAxes, fontsize=9, 
                    color='#444', fontfamily='monospace')
        elif style == 'result':
            ax6.text(0.05, y_pos, text, transform=ax6.transAxes, fontsize=14, 
                    fontweight='bold', color=stage_color, fontfamily='monospace')
        elif style == 'header':
            ax6.text(0.05, y_pos, text, transform=ax6.transAxes, fontsize=10, 
                    fontweight='bold', color='#888', fontfamily='monospace')
        elif style == 'metric':
            ax6.text(0.05, y_pos, text, transform=ax6.transAxes, fontsize=10, 
                    color='#aaa', fontfamily='monospace')
        elif style == 'warning':
            ax6.text(0.05, y_pos, text, transform=ax6.transAxes, fontsize=10, 
                    color='#F44336', fontfamily='monospace')
        elif style == 'explanation':
            ax6.text(0.05, y_pos, text, transform=ax6.transAxes, fontsize=9, 
                    color='#888', fontfamily='monospace', wrap=True)
        elif style == 'space':
            pass
        else:
            ax6.text(0.05, y_pos, text, transform=ax6.transAxes, fontsize=10, 
                    color='#888', fontfamily='monospace')
        y_pos -= 0.06
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    # 保存到内存
    buf = BytesIO()
    plt.savefig(buf, format='png', dpi=120, bbox_inches='tight', 
               facecolor='#0a0a0a', edgecolor='none')
    plt.close(fig)
    buf.seek(0)
    
    # 转换为 base64
    return base64.b64encode(buf.read()).decode('utf-8')


def generate_comprehensive_report_visualization(
    patient_id: str,
    all_results: list,
    summary: dict
) -> str:
    """生成综合报告可视化"""
    
    plt.style.use('dark_background')
    
    n_images = len(all_results)
    # 动态计算布局
    n_cols = min(3, n_images)
    n_rows = (n_images + n_cols - 1) // n_cols + 2  # 额外两行用于摘要
    
    fig = plt.figure(figsize=(16, 4 * n_rows), facecolor='#0a0a0a')
    
    # 标题颜色
    stage = summary['final_stage']
    stage_color = '#F44336' if 'T4' in stage else '#FF9800' if 'T3' in stage else '#4CAF50'
    
    fig.suptitle(
        f"Comprehensive Analysis Report - Patient {patient_id}\n"
        f"Final Assessment: {stage} ({summary['final_confidence']} Confidence)",
        fontsize=16, fontweight='bold', color=stage_color, y=0.98
    )
    
    # ============ 第一行：综合摘要 ============
    
    # 1. 指标雷达图
    ax_radar = fig.add_subplot(n_rows, 3, 1, projection='polar')
    
    categories = ['SII', 'BCI', 'CRI', 'Continuity', 'Consensus']
    values = [
        summary['avg_sii'],
        summary['avg_bci'],
        summary['avg_cri'],
        summary.get('avg_continuity', 0.5),
        {'High': 1.0, 'Medium': 0.6, 'Low': 0.3}.get(summary['consensus_level'], 0.5)
    ]
    
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    values_plot = values + [values[0]]
    angles += [angles[0]]
    
    ax_radar.fill(angles, values_plot, color='#2196F3', alpha=0.25)
    ax_radar.plot(angles, values_plot, color='#2196F3', linewidth=2)
    ax_radar.set_xticks(angles[:-1])
    ax_radar.set_xticklabels(categories, fontsize=10, color='white')
    ax_radar.set_ylim(0, 1)
    ax_radar.set_title('Quality Metrics', fontsize=12, color='white', pad=20)
    ax_radar.set_facecolor('#0d0d0d')
    
    # 2. 分期分布饼图
    ax_pie = fig.add_subplot(n_rows, 3, 2)
    
    stage_dist = summary['stage_distribution']
    if stage_dist:
        labels = list(stage_dist.keys())
        sizes = list(stage_dist.values())
        colors_pie = ['#4CAF50', '#8BC34A', '#FFEB3B', '#FF9800', '#F44336'][:len(labels)]
        
        wedges, texts, autotexts = ax_pie.pie(
            sizes, labels=labels, autopct='%1.0f%%',
            colors=colors_pie, startangle=90,
            textprops={'color': 'white', 'fontsize': 10}
        )
        ax_pie.set_title('Stage Distribution', fontsize=12, color='white')
    else:
        ax_pie.text(0.5, 0.5, 'No Data', ha='center', va='center', 
                   fontsize=14, color='#666')
        ax_pie.axis('off')
    
    # 3. 关键发现和建议
    ax_summary = fig.add_subplot(n_rows, 3, 3)
    ax_summary.axis('off')
    ax_summary.set_facecolor('#0d0d0d')
    
    summary_text = f"""
COMPREHENSIVE SUMMARY
{'='*35}

Final Stage: {summary['final_stage']}
Confidence: {summary['final_confidence']}
Consensus: {summary['consensus_level']}

Total Images Analyzed: {summary['total_images']}

Average Metrics:
  SII: {summary['avg_sii']:.3f}
  BCI: {summary['avg_bci']:.3f}
  CRI: {summary['avg_cri']:.3f}

KEY FINDINGS:
"""
    for i, finding in enumerate(summary['key_findings'][:3], 1):
        summary_text += f"  {i}. {finding[:40]}...\n"
    
    summary_text += f"""
CLINICAL SUGGESTION:
{summary['clinical_suggestion'][:100]}...
"""
    
    ax_summary.text(0.02, 0.98, summary_text, transform=ax_summary.transAxes,
                   fontsize=9, verticalalignment='top', fontfamily='monospace',
                   color='white', bbox=dict(boxstyle='round', facecolor='#1a1a1a', 
                                           edgecolor='#333', alpha=0.9))
    
    # ============ 第二行开始：各图片分析结果 ============
    
    for idx, result in enumerate(all_results):
        row = (idx // n_cols) + 1
        col = (idx % n_cols) + 1
        ax_idx = n_cols + idx + 1  # 跳过第一行的3个位置
        
        ax = fig.add_subplot(n_rows, n_cols, ax_idx + n_cols)  # 从第二行开始
        
        # 获取该图片的分期颜色
        img_stage = result.get('predicted_stage', 'Unknown')
        img_color = '#F44336' if 'T4' in img_stage else '#FF9800' if 'T3' in img_stage else '#4CAF50'
        
        # 绘制简化的结果卡片
        ax.set_facecolor('#0d0d0d')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        
        # 图片名称
        img_name = result.get('image_name', f'Image {idx+1}')
        if len(img_name) > 25:
            img_name = img_name[:22] + '...'
        
        ax.text(0.5, 0.92, img_name, ha='center', fontsize=10, 
               color='white', fontweight='bold')
        
        # 分期结果
        ax.text(0.5, 0.75, img_stage, ha='center', fontsize=18, 
               color=img_color, fontweight='bold')
        
        # 置信度
        confidence = result.get('confidence', 'N/A')
        ax.text(0.5, 0.60, f'Confidence: {confidence}', ha='center', 
               fontsize=9, color='#888')
        
        # 指标
        sii = result.get('sii', 0)
        bci = result.get('bci', 0)
        cri = result.get('cri', 0)
        danger = result.get('total_danger_regions', 0)
        
        metrics_text = f"SII: {sii:.2f}  BCI: {bci:.2f}  CRI: {cri:.2f}"
        ax.text(0.5, 0.40, metrics_text, ha='center', fontsize=9, color='#aaa')
        
        danger_color = '#F44336' if danger > 15 else '#FF9800' if danger > 10 else '#4CAF50'
        ax.text(0.5, 0.25, f'Danger Zones: {danger}', ha='center', 
               fontsize=10, color=danger_color)
        
        # 边框颜色
        for spine in ax.spines.values():
            spine.set_color(img_color)
            spine.set_linewidth(2)
        
        ax.set_xticks([])
        ax.set_yticks([])
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    # 保存到内存
    buf = BytesIO()
    plt.savefig(buf, format='png', dpi=120, bbox_inches='tight',
               facecolor='#0a0a0a', edgecolor='none')
    plt.close(fig)
    buf.seek(0)
    
    return base64.b64encode(buf.read()).decode('utf-8')


def compute_comprehensive_summary(all_results: list) -> dict:
    """计算综合分析摘要"""
    
    if not all_results:
        return {
            'final_stage': 'Unknown',
            'final_confidence': 'Low',
            'consensus_level': 'Low',
            'avg_sii': 0,
            'avg_bci': 0,
            'avg_cri': 0,
            'total_images': 0,
            'stage_distribution': {},
            'key_findings': ['No images analyzed'],
            'clinical_suggestion': 'Unable to provide assessment without image analysis.'
        }
    
    # 收集所有指标
    sii_values = [r.get('sii', 0) for r in all_results]
    bci_values = [r.get('bci', 0) for r in all_results]
    cri_values = [r.get('cri', 0) for r in all_results]
    stages = [r.get('predicted_stage', 'Unknown') for r in all_results]
    danger_zones = [r.get('total_danger_regions', 0) for r in all_results]
    
    # 计算平均值
    avg_sii = np.mean(sii_values)
    avg_bci = np.mean(bci_values)
    avg_cri = np.mean(cri_values)
    
    # 分期分布
    stage_dist = {}
    for s in stages:
        # 简化分期名称
        if 'T4' in s:
            key = 'T4'
        elif 'T3-T4' in s:
            key = 'T3-T4'
        elif 'T3' in s:
            key = 'T3'
        elif 'T2-T3' in s:
            key = 'T2-T3'
        elif 'T2' in s:
            key = 'T2'
        elif 'T1-T2' in s:
            key = 'T1-T2'
        elif 'T1' in s:
            key = 'T1'
        else:
            key = 'Unknown'
        stage_dist[key] = stage_dist.get(key, 0) + 1
    
    # 确定最终分期（取最严重的分期）
    stage_order = ['T4', 'T3-T4', 'T3', 'T2-T3', 'T2', 'T1-T2', 'T1', 'Unknown']
    final_stage = 'Unknown'
    for s in stage_order:
        if s in stage_dist:
            final_stage = s
            break
    
    # 计算一致性
    unique_stages = set(stages)
    if len(unique_stages) == 1:
        consensus_level = 'High'
    elif len(unique_stages) <= 2:
        consensus_level = 'Medium'
    else:
        consensus_level = 'Low'
    
    # 确定置信度
    if consensus_level == 'High' and avg_sii > 0.3:
        final_confidence = 'High'
    elif consensus_level in ['High', 'Medium']:
        final_confidence = 'Medium'
    else:
        final_confidence = 'Low'
    
    # 关键发现
    key_findings = []
    
    max_danger = max(danger_zones)
    max_danger_idx = danger_zones.index(max_danger)
    key_findings.append(f"Highest risk in image {max_danger_idx + 1} ({max_danger} danger zones)")
    
    if avg_sii < 0.2:
        key_findings.append(f"Overall weak boundary (avg SII: {avg_sii:.2f})")
    elif avg_sii > 0.35:
        key_findings.append(f"Generally clear boundary (avg SII: {avg_sii:.2f})")
    
    if 'T4' in stage_dist or 'T3-T4' in stage_dist:
        key_findings.append("Evidence of possible serosal invasion in some images")
    
    if consensus_level == 'Low':
        key_findings.append("Significant variation between images - recommend review")
    
    # 临床建议
    if 'T4' in final_stage:
        clinical_suggestion = (
            "High suspicion of serosal invasion (T4). Recommend comprehensive "
            "preoperative staging including CT/MRI and consider neoadjuvant therapy. "
            "Multidisciplinary team discussion advised."
        )
    elif 'T3' in final_stage:
        clinical_suggestion = (
            "Findings consistent with T3 stage (subserosal invasion). "
            "Recommend further imaging for accurate staging. "
            "Consider neoadjuvant therapy based on overall clinical assessment."
        )
    elif 'T2' in final_stage:
        clinical_suggestion = (
            "Findings suggest T2 stage (muscularis propria invasion). "
            "Standard surgical approach may be appropriate. "
            "Confirm with additional imaging modalities."
        )
    else:
        clinical_suggestion = (
            "Findings suggest early stage (T1-T2). "
            "Consider endoscopic evaluation for precise depth assessment. "
            "ESD may be an option for T1a lesions."
        )
    
    return {
        'final_stage': final_stage,
        'final_confidence': final_confidence,
        'consensus_level': consensus_level,
        'avg_sii': float(avg_sii),
        'avg_bci': float(avg_bci),
        'avg_cri': float(avg_cri),
        'avg_continuity': float(np.mean([r.get('algorithm_details', {}).get('continuity', 0.5) 
                                         for r in all_results if isinstance(r.get('algorithm_details'), dict)])) if all_results else 0.5,
        'total_images': len(all_results),
        'stage_distribution': stage_dist,
        'key_findings': key_findings,
        'clinical_suggestion': clinical_suggestion
    }


@app.get("/")
async def root():
    """API 根路径"""
    return {
        "message": "Gastric Cancer Explainable AI API V2",
        "version": "2.0.0",
        "algorithm": "Multi-scale Normal Gradient Analysis V4",
        "endpoints": {
            "/analyze": "POST - 执行可解释性分析（单图或多图）",
            "/analyze/comprehensive": "POST - 综合报告（分析病人所有图片）",
            "/patients": "GET - 获取可用患者列表",
            "/health": "GET - 健康检查"
        }
    }


@app.get("/health")
async def health_check():
    """健康检查"""
    return {"status": "healthy", "version": "2.0.0"}


@app.get("/patients")
async def list_patients():
    """获取可用患者列表"""
    # 遍历所有数据集目录
    patients = {}
    
    for dataset_dir in DATASET_DIRS:
        if not dataset_dir.exists():
            continue
            
        images_dir = dataset_dir / "images"
        if not images_dir.exists():
            continue
            
        # 获取所有 jpg 文件
        images = list(images_dir.glob("*.jpg"))
        
        for img in images:
            name = img.stem
            parts = name.split('_')
            # 兼容不同格式
            # Format 1: Surgery_2024_1-1345052-4
            # Format 2: Chemo_1MC_1427500
            
            if len(parts) >= 3:
                # 简单解析逻辑，可能需要根据具体格式调整
                # 尝试提取病人 ID
                # 对于 2024: parts[2] 可能是 "1-1345052-4" 这种形式
                # 对于 2025/Old: parts[2] 可能是 ID
                
                patient_id = "Unknown"
                if "2024" in name:
                    # e.g. Surgery_2024_1-1345052-4
                    # ID: 1-1345052
                    id_parts = parts[2].split('-')
                    if len(id_parts) >= 2:
                        patient_id = f"{id_parts[0]}-{id_parts[1]}"
                        # 如果有第三部分，也可能是ID的一部分，视具体情况定
                        if len(id_parts) > 2 and len(id_parts[-1]) > 2: # heuristic
                             patient_id = parts[2]
                    else:
                        patient_id = parts[2]
                else:
                    # e.g. Chemo_1MC_1427500 (9)
                    patient_id = parts[2].split(' ')[0]
                
                t_stage = '?'
                if parts[1].startswith('T'):
                    t_stage = parts[1]
                elif parts[1][0].isdigit():
                     t_stage = f'T{parts[1][0]}'
                
                unique_key = patient_id # 简化，假设ID唯一
                
                if unique_key not in patients:
                    patients[unique_key] = {
                        'id': unique_key,
                        't_stage': t_stage,
                        'type': parts[0],
                        'images': []
                    }
                patients[unique_key]['images'].append(name + '.jpg')
    
    return list(patients.values())


@app.post("/analyze", response_model=AnalysisResponse)
async def analyze_patient(request: AnalysisRequest):
    """
    执行可解释性分析 (V4 算法)
    
    Args:
        request: 包含 patient_id 和可选的 image_name
        
    Returns:
        分析结果，包括预测分期、各项指标和可视化图像
    """
    try:
        image_path = None
        
        # 查找图像文件
        if request.image_name:
            image_path = find_image_path(request.image_name)
        else:
            # 查找该病人的第一张图
            matches = find_patient_images(request.patient_id)
            if matches:
                image_path = matches[0]
                
        if not image_path:
            return AnalysisResponse(
                success=False,
                patient_id=request.patient_id,
                error=f"Image not found for patient {request.patient_id}"
            )
            
        json_path = find_annotation_path(image_path)
        
        if not json_path or not json_path.exists():
            return AnalysisResponse(
                success=False,
                patient_id=request.patient_id,
                error=f"Annotation not found for image: {image_path.name}"
            )
        
        # 使用 V4 提取器进行分析
        results = extractor.analyze_image(
            str(image_path),
            str(json_path),
            visualize=False  # 我们自己生成可视化
        )
        
        # 加载图像用于可视化
        image = cv2.imread(str(image_path))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # 重新获取轮廓用于可视化
        points, image_size = extractor.load_annotation(str(json_path))
        mask = extractor.create_mask_from_points(points, image_size)
        contour = extractor.get_smooth_contour(mask, num_points=360)
        
        # 提取结果
        morphology = results['morphology']
        result1 = results['algorithm1']
        result2 = results['algorithm2']
        result3 = results['algorithm3']
        
        morphology_data = MorphologyData(
            diameter_mm=morphology['equivalent_diameter_mm'],
            area_mm2=morphology['area_mm2'],
            circularity=morphology['circularity'],
            irregularity=morphology['irregularity'],
            aspect_ratio=morphology['aspect_ratio']
        )
        
        algorithm_details = AlgorithmDetails(
            num_weak_regions=result1['num_weak_regions'],
            num_breach_regions=result2['num_breach_regions'],
            num_high_risk_regions=result3['num_high_risk_regions'],
            continuity=result1['continuity'],
            mean_correlation=result2['mean_correlation']
        )
        
        # 傅立叶分析数据
        fourier_result = results.get('fourier', {})
        fourier_data = FourierData(
            low_freq_energy=fourier_result.get('low_freq_energy', 0),
            mid_freq_energy=fourier_result.get('mid_freq_energy', 0),
            high_freq_energy=fourier_result.get('high_freq_energy', 0),
            shape_complexity=fourier_result.get('shape_complexity', 0),
            boundary_roughness=fourier_result.get('boundary_roughness', 0),
            spectral_entropy=fourier_result.get('spectral_entropy', 0),
            irregularity_index=fourier_result.get('irregularity_index', 0),
            smoothness_index=fourier_result.get('smoothness_index', 0)
        )
        
        # 生成傅立叶可视化
        fourier_viz_base64 = None
        try:
            fourier_viz_img = extractor.visualize_fourier_analysis(contour, fourier_result)
            # 转换为 base64
            import base64 as b64
            from io import BytesIO
            buf = BytesIO()
            plt.imsave(buf, fourier_viz_img, format='png')
            buf.seek(0)
            fourier_viz_base64 = b64.b64encode(buf.read()).decode('utf-8')
        except Exception as viz_err:
            print(f"Fourier visualization error: {viz_err}")
        
        # 生成可视化
        viz_base64 = generate_visualization_base64(
            image, gray, contour, result1, result2, result3, results
        )
        
        # 如果请求分析所有图片
        all_images_results = None
        comprehensive_summary = None
        
        if request.analyze_all:
            all_matches = find_patient_images(request.patient_id)
            
            if len(all_matches) > 1:
                all_images_results = []
                
                for img_path in all_matches:
                    img_json_path = find_annotation_path(img_path)
                    
                    if img_json_path and img_json_path.exists():
                        try:
                            img_results = extractor.analyze_image(
                                str(img_path),
                                str(img_json_path),
                                visualize=False
                            )
                            
                            img_morph = img_results['morphology']
                            
                            all_images_results.append({
                                'image_name': img_path.name,
                                'predicted_stage': img_results['predicted_t_stage'],
                                'confidence': img_results['confidence'],
                                'sii': img_results['sii'],
                                'bci': img_results['bci'],
                                'cri': img_results['cri'],
                                'total_danger_regions': img_results['total_danger_regions'],
                                'morphology': {
                                    'diameter_mm': img_morph['equivalent_diameter_mm'],
                                    'area_mm2': img_morph['area_mm2'],
                                    'circularity': img_morph['circularity']
                                },
                                'explanation': img_results['explanation'],
                                'algorithm_details': {
                                    'continuity': img_results['algorithm1']['continuity']
                                }
                            })
                        except Exception as img_error:
                            all_images_results.append({
                                'image_name': img_path.name,
                                'predicted_stage': 'Error',
                                'confidence': 'N/A',
                                'error': str(img_error)
                            })
                
                # 计算综合摘要
                summary_dict = compute_comprehensive_summary(all_images_results)
                comprehensive_summary = ComprehensiveSummary(**summary_dict)
        
        return AnalysisResponse(
            success=True,
            patient_id=request.patient_id,
            predicted_stage=results['predicted_t_stage'],
            confidence=results['confidence'],
            sii=results['sii'],
            bci=results['bci'],
            cri=results['cri'],
            composite_score=results['composite_score'],
            morphology=morphology_data,
            fourier=fourier_data,
            algorithm_details=algorithm_details,
            explanation=results['explanation'],
            total_danger_regions=results['total_danger_regions'],
            visualization_base64=viz_base64,
            fourier_visualization_base64=fourier_viz_base64,
            all_images_results=all_images_results,
            comprehensive_summary=comprehensive_summary
        )
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return AnalysisResponse(
            success=False,
            patient_id=request.patient_id,
            error=str(e)
        )


@app.post("/analyze/comprehensive")
async def analyze_comprehensive(request: ComprehensiveReportRequest):
    """
    综合分析病人所有图片并生成报告
    
    Args:
        request: 包含 patient_id
        
    Returns:
        所有图片的分析结果和综合报告可视化
    """
    try:
        all_matches = find_patient_images(request.patient_id)
        
        if not all_matches:
            return {
                "success": False,
                "patient_id": request.patient_id,
                "error": f"No images found for patient {request.patient_id}"
            }
        
        all_images_results = []
        
        for img_path in sorted(all_matches, key=lambda p: p.name):
            img_json_path = find_annotation_path(img_path)
            
            if img_json_path and img_json_path.exists():
                try:
                    img_results = extractor.analyze_image(
                        str(img_path),
                        str(img_json_path),
                        visualize=False
                    )
                    
                    img_morph = img_results['morphology']
                    
                    # 生成单图可视化
                    image = cv2.imread(str(img_path))
                    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                    points, image_size = extractor.load_annotation(str(img_json_path))
                    mask = extractor.create_mask_from_points(points, image_size)
                    contour = extractor.get_smooth_contour(mask, num_points=360)
                    
                    viz_base64 = generate_visualization_base64(
                        image, gray, contour,
                        img_results['algorithm1'],
                        img_results['algorithm2'],
                        img_results['algorithm3'],
                        img_results
                    )
                    
                    all_images_results.append({
                        'image_name': img_path.name,
                        'predicted_stage': img_results['predicted_t_stage'],
                        'confidence': img_results['confidence'],
                        'sii': img_results['sii'],
                        'bci': img_results['bci'],
                        'cri': img_results['cri'],
                        'total_danger_regions': img_results['total_danger_regions'],
                        'morphology': {
                            'diameter_mm': img_morph['equivalent_diameter_mm'],
                            'area_mm2': img_morph['area_mm2'],
                            'circularity': img_morph['circularity']
                        },
                        'explanation': img_results['explanation'],
                        'algorithm_details': {
                            'continuity': img_results['algorithm1']['continuity'],
                            'num_weak_regions': img_results['algorithm1']['num_weak_regions'],
                            'num_breach_regions': img_results['algorithm2']['num_breach_regions']
                        },
                        'visualization_base64': viz_base64
                    })
                except Exception as img_error:
                    import traceback
                    traceback.print_exc()
                    all_images_results.append({
                        'image_name': img_path.name,
                        'predicted_stage': 'Error',
                        'confidence': 'N/A',
                        'sii': 0,
                        'bci': 0,
                        'cri': 0,
                        'total_danger_regions': 0,
                        'error': str(img_error)
                    })
            else:
                all_images_results.append({
                    'image_name': img_path.name,
                    'predicted_stage': 'No Annotation',
                    'confidence': 'N/A',
                    'sii': 0,
                    'bci': 0,
                    'cri': 0,
                    'total_danger_regions': 0,
                    'error': 'Annotation file not found'
                })
        
        # 计算综合摘要
        valid_results = [r for r in all_images_results if r.get('predicted_stage') not in ['Error', 'No Annotation']]
        summary = compute_comprehensive_summary(valid_results)
        
        # 生成综合报告可视化
        comprehensive_viz = generate_comprehensive_report_visualization(
            request.patient_id,
            all_images_results,
            summary
        )
        
        return {
            "success": True,
            "patient_id": request.patient_id,
            "total_images": len(all_matches),
            "analyzed_images": len(valid_results),
            "all_images_results": all_images_results,
            "comprehensive_summary": summary,
            "comprehensive_visualization_base64": comprehensive_viz
        }
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {
            "success": False,
            "patient_id": request.patient_id,
            "error": str(e)
        }


if __name__ == "__main__":
    import uvicorn
    print("Starting Explainable AI API V2 server...")
    print(f"Dataset directories configured: {len(DATASET_DIRS)}")
    for d in DATASET_DIRS:
        print(f" - {d}: {'Found' if d.exists() else 'Not Found'}")
        
    uvicorn.run(app, host="0.0.0.0", port=8001)
