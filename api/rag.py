from fastapi import FastAPI, APIRouter, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Any, Dict, List, Optional
from pathlib import Path
import os
import logging
from logging.handlers import RotatingFileHandler

try:
    from api.patient_id import extract_longest_id
except ImportError:  # pragma: no cover
    from patient_id import extract_longest_id

# 尝试导入 RAG 相关模块
try:
    from api.rag_reasoning import RAGReasoningEngine
except ImportError:
    try:
        from rag_reasoning import RAGReasoningEngine
    except ImportError:
        RAGReasoningEngine = None
        logging.warning("RAGReasoningEngine not available. RAG endpoints will be disabled.")

# try:
#     from api.explainable_api import app as explainable_app
# except ImportError:
#     try:
#         from explainable_api import app as explainable_app
#     except ImportError:
#         explainable_app = None
#         logging.warning("Explainable API not available.")

# 配置日志
handler = RotatingFileHandler('app.log', maxBytes=10*1024*1024, backupCount=5)
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logger.addHandler(handler)

# RAG 配置常量
DEFAULT_K_SIMILAR_CASES = 5
# 使用绝对路径（相对于此脚本的父目录）
_API_DIR = Path(__file__).parent
_PROJECT_ROOT = _API_DIR.parent
CLINICAL_DATA_PATH = str(_PROJECT_ROOT / "gastric-scan-next" / "data" / "clinical_data_2019.json")

# 创建 RAG 路由器
rag_router = APIRouter(prefix="/rag", tags=["RAG"])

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
    # 可选：限制检索候选集合（用于与前端当前 cohort/dataset 保持一致，确保相似病例图像可展示）
    candidate_patient_ids: Optional[List[str]] = None

    # 可选高级检索参数
    use_bm25: bool = True
    vector_weight: Optional[float] = None
    bm25_weight: Optional[float] = None
    diversity_alpha: Optional[float] = None
    search_k: Optional[int] = None
    distance_threshold: Optional[float] = None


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
@rag_router.post("/retrieve-similar-cases", response_model=RAGRetrievalResponse)
async def retrieve_similar_cases(req: RAGRetrievalRequest):
    """
    检索相似患者并进行 RAG 推理

    **功能说明：**
    - 基于患者特征检索最相似的 K 个已验证患者
    - 使用 LLM 基于相似患者进行推理
    - 返回综合诊断推荐和置信度

    **参数：**
    - patient_id: 待查询患者 ID
    - clinical_data: 原始临床数据（与 clinical_data_2019.json 同结构，优先使用）
    - concept_features: 备用特征（向后兼容）
    - biomarkers: 形态学特征（可选）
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
                numeric_features = [
                    'sex', 'age', 'tumor_length', 'tumor_thickness',
                    'location', 'cea', 'ca199', 'ultrasound_report'
                ]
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
            use_bm25=req.use_bm25,
            vector_weight=req.vector_weight if req.vector_weight is not None else 0.7,
            bm25_weight=req.bm25_weight if req.bm25_weight is not None else 0.3,
            diversity_alpha=req.diversity_alpha if req.diversity_alpha is not None else 0.3,
            search_k=req.search_k,
            distance_threshold=req.distance_threshold,
            restrict_patient_ids=req.candidate_patient_ids,
        )

        # 计算病例一致性
        case_agreement = calculate_case_agreement(rag_report.similar_cases)

        logger.info(f"Retrieved {len(rag_report.similar_cases)} similar cases, agreement: {case_agreement:.2f}")

        # 将原始 dict 转换为 SimilarCaseDetail
        sex_map = {0: "F", 1: "M"}  # Female, Male
        # 与 rule_based_filtering.py 的简化分期保持一致：T4a/T4b -> T4
        t_map = {0: "T0", 1: "T1", 2: "T2", 3: "T3", 4: "T4", 5: "T4"}
        n_map = {0: "N0", 1: "N1", 2: "N2", 3: "N3", 4: "N3", 5: "N4"}

        similar_details = []
        for c in rag_report.similar_cases:
            similar_details.append(SimilarCaseDetail(
                patient_id=str(c.get("patient_id", "unknown")),
                similarity=float(c.get("similarity", 0)),
                age=int(c.get("age", 0)),
                gender=sex_map.get(c.get("sex", 0), "Unknown"),
                t_stage=t_map.get(c.get("t_stage"), str(c.get("t_stage", "未知"))),
                n_stage=n_map.get(c.get("n_stage"), str(c.get("n_stage", "未知")))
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


@rag_router.post("/unified-retrieve", response_model=UnifiedRetrievalResponse)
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
                numeric_features = [
                    'sex', 'age', 'tumor_length', 'tumor_thickness',
                    'location', 'cea', 'ca199', 'ultrasound_report'
                ]
                for feat in numeric_features:
                    if feat in req.concept_features:
                        query_patient[feat] = req.concept_features[feat]
            if req.morphology:
                query_patient.update(req.morphology)

        logger.info(f"[unified-retrieve] Query patient: {query_patient}, k={req.k}")

        rag_report = rag_engine.retrieve_and_reason(
            query_patient=query_patient,
            k=req.k,
            use_bm25=True,
            restrict_patient_ids=req.candidate_patient_ids,
        )

        case_agreement = calculate_case_agreement(rag_report.similar_cases)

        sex_map = {0: "F", 1: "M"}
        t_map = {0: "T0", 1: "T1", 2: "T2", 3: "T3", 4: "T4", 5: "T4"}
        n_map = {0: "N0", 1: "N1", 2: "N2", 3: "N3", 4: "N3", 5: "N4"}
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
                "ultrasound_report": c.get("ultrasound_report", ""),
                "similarity_breakdown": c.get("similarity_breakdown"),
            }
            # Remove None values to keep response clean
            metadata = {k: v for k, v in metadata.items() if v is not None}
            unified_cases.append(UnifiedSimilarCase(
                patient_id=pid,
                similarity=sim,
                metadata=metadata,
            ))

        # print(f"Original Recommendation Stage: {rag_report.recommendation}")

        # 提取推荐分期
        rec = rag_report.recommendation
        if isinstance(rec, dict):
            t_stage = rec.get("recommended_t_stage", "未知") or "未知"
            n_stage = rec.get("recommended_n_stage", "N0") or "N0"
            m_stage = rec.get("recommended_m_stage", "M0") or "M0"
            recommended_stage = f"{t_stage}{n_stage}{m_stage}"
        else:
            recommended_stage = str(rec)

        # print(f"Recommended Stage: {recommended_stage}")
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


@rag_router.post("/build-vector-db")
async def build_vector_db():
    """
    构建或更新向量数据库

    **功能说明：**
    - 批量处理 clinical_data_2019.json 中的所有患者数据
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


@rag_router.post("/build-similarity-dbs")
async def build_similarity_dbs(rebuild_vector_db: bool = False):
    """
    构建多维相似检索所需的数据库（语义/纹理/形态/物理）——当前仅处理 2019 数据。

    注意：
    - 纹理/形态/物理维度会基于 `student_package_2019/original_images` + `student_package_2019/annotations`
      批量处理并持久化每个病人的特征向量；
      若缺少图片或标注，将为该病人写入零向量（该维度贡献为 0）。
    - 默认不会重建向量库（仅在 rebuild_vector_db=True 时重建）。
    """
    if rag_engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG service is not available."
        )

    try:
        logger.info(f"Building similarity feature DBs from {CLINICAL_DATA_PATH} (rebuild_vector_db={rebuild_vector_db})")

        if rebuild_vector_db:
            rag_engine.vector_db.bulk_add_from_json(CLINICAL_DATA_PATH)

        stats = rag_engine.similarity_retriever.build_feature_dbs_2019(
            clinical_json_path=CLINICAL_DATA_PATH,
        )

        return {
            "status": "success",
            "message": "Similarity feature DBs built successfully",
            "data_source": CLINICAL_DATA_PATH,
            "stats": stats,
        }
    except FileNotFoundError:
        logger.error(f"Clinical data file not found: {CLINICAL_DATA_PATH}")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Clinical data file not found: {CLINICAL_DATA_PATH}"
        )
    except Exception as e:
        logger.error(f"Error building similarity DBs: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to build similarity DBs: {str(e)}"
        )


# ============ RAG 向量数据库状态查询 ============
@rag_router.get("/vector-db-status")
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


app = FastAPI(
    title="胃癌治疗规划API",
    description="基于RAG和LLM的胃癌治疗规划系统",
    version="1.0.0"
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
    app.include_router(rag_router)
    logger.info("RAG endpoints enabled at /rag/*")
else:
    logger.warning("RAG endpoints disabled - RAGReasoningEngine not available")

# # 挂载可解释性 API
# if explainable_app is not None:
#     # 提取可解释性 API 的路由并注册到主应用
#     for route in explainable_app.routes:
#         if hasattr(route, "path") and not route.path.startswith("/rag"):
#             app.routes.append(route)
#     logger.info("Explainable API endpoints enabled")
# else:
#     logger.warning("Explainable API endpoints disabled")


@app.get("/")
async def root():
    return {"message": "胃癌治疗规划API服务运行中"}


@app.get("/health")
async def health_check():
    return {"status": "healthy"}


# ============ 启动时自动填充向量数据库 ============
@app.on_event("startup")
async def _auto_populate_vector_db():
    """
    服务启动时检测向量数据库是否为空，若为空则自动从
    clinical_data_2019.json 中批量导入，确保 RAG 检索可用。
    """
    if rag_engine is None:
        return
    try:
        count = rag_engine.vector_db.get_patient_count()

        # 尝试多种可能的路径（向量库/多维特征库都共用此 clinical_data_2019.json）
        candidate_paths = [
            Path(__file__).parent / "data" / "clinical_data_2019.json",           # api/data/
            Path(__file__).parent.parent / "gastric-scan-next" / "data" / "clinical_data_2019.json",
            Path(CLINICAL_DATA_PATH),
        ]
        data_path = None
        for p in candidate_paths:
            if p.exists():
                data_path = str(p)
                break

        if data_path is None:
            logger.warning(
                "Auto-populate skipped: clinical_data_2019.json not found in any candidate path. "
                "Call POST /rag/build-vector-db manually after placing the file."
            )
            return

        # 1) 向量库（如果为空才构建）
        if count > 0:
            logger.info(f"Vector DB already populated with {count} patients, skipping auto-build.")
        else:
            logger.info(f"Vector DB is empty. Auto-populating from {data_path} ...")
            added, failed = rag_engine.vector_db.bulk_add_from_json(data_path)
            logger.info(f"Auto-populate complete: {added} patients added, {failed} failed.")

        # 2) 2019 多维特征库（语义/纹理/形态/物理）
        auto_build_2019 = os.getenv("SIM_AUTO_BUILD_2019", "true").strip().lower() in ("1", "true", "yes", "y", "on")
        if not auto_build_2019:
            logger.info("SIM_AUTO_BUILD_2019 disabled; skipping similarity feature DB auto-build.")
            return

        sem_cnt = rag_engine.similarity_retriever.semantic_db.count()
        tex_cnt = rag_engine.similarity_retriever.texture_db.count()
        mor_cnt = rag_engine.similarity_retriever.morphology_db.count()
        phy_cnt = rag_engine.similarity_retriever.physical_db.count()
        if sem_cnt > 0 and tex_cnt > 0 and mor_cnt > 0 and phy_cnt > 0:
            logger.info(
                "Similarity feature DBs already populated (semantic=%s texture=%s morphology=%s physical=%s), skipping auto-build.",
                sem_cnt, tex_cnt, mor_cnt, phy_cnt,
            )
            return

        logger.info(
            "Similarity feature DBs missing (semantic=%s texture=%s morphology=%s physical=%s). Auto-building for 2019 ...",
            sem_cnt, tex_cnt, mor_cnt, phy_cnt,
        )
        stats = rag_engine.similarity_retriever.build_feature_dbs_2019(clinical_json_path=data_path)
        logger.info("Similarity feature DB auto-build complete: %s", stats)
    except Exception as e:
        logger.error(f"Auto-populate vector DB failed: {e}", exc_info=True)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002)
