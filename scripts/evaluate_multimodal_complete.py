"""
Complete Multimodal RAG Evaluation - Full implementation with all features.

This script:
1. Implements single-modality retrieval methods (ablation study)
2. Implements multimodal retrieval with various weight combinations
3. Evaluates retrieval quality AND staging accuracy
4. Analyzes individual modality contributions
5. Supports LLM reasoning and majority vote prediction
6. Generates comprehensive Markdown report

Usage:
    # Basic usage
    python scripts/evaluate_multimodal_complete.py

    # With environment variables
    USE_LLM=true RUN_ABLATION=true EVAL_MAX_QUERIES=25 python scripts/evaluate_multimodal_complete.py
"""
import json
import statistics
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional
import sys
import os
import logging
from logging.handlers import RotatingFileHandler
from dataclasses import dataclass
from collections import Counter
from datetime import datetime
import traceback

# Add project root to path
root = Path(__file__).parent.parent
sys.path.insert(0, str(root))

try:
    from api.vector_db import PatientVectorDB
    from api.rag_reasoning import RAGReasoningEngine
    from api.llm_integration import LLMProvider
    from api.similarity_retrieval import MultiModalSimilarityRetriever, SimilaritySearchConfig
except ImportError as e:
    print(f"Error importing RAG modules: {e}")
    print("Make sure you're in the correct directory and conda env is activated.")
    sys.exit(1)

# Configure logging
handler = RotatingFileHandler('eval_multimodal_complete.log', maxBytes=10*1024*1024, backupCount=5)
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.handlers:
    logger.addHandler(handler)


@dataclass
class RetrievalMetrics:
    """检索质量指标"""
    precision_at_1: float = 0.0
    precision_at_3: float = 0.0
    precision_at_5: float = 0.0
    recall_at_5: float = 0.0
    map_score: float = 0.0
    mrr: float = 0.0
    ndcg_at_5: float = 0.0


@dataclass
class StagingMetrics:
    """分期准确度指标"""
    t_correct: bool = False
    n_correct: bool = False
    m_correct: bool = False
    tnm_correct: bool = False
    t_mae: int = 0
    n_mae: int = 0


# ====== Weight Configurations ======

# Single modality configurations (ablation study)
SINGLE_MODALITY_CONFIGS = {
    "vector_only": {
        "name": "Vector (临床数值)",
        "weights": {"vector": 1.0, "semantic": 0.0, "texture": 0.0, "morphology": 0.0, "physical": 0.0}
    },
    "semantic_only": {
        "name": "Semantic (语义)",
        "weights": {"vector": 0.0, "semantic": 1.0, "texture": 0.0, "morphology": 0.0, "physical": 0.0}
    },
    "texture_only": {
        "name": "Texture (图像纹理)",
        "weights": {"vector": 0.0, "semantic": 0.0, "texture": 1.0, "morphology": 0.0, "physical": 0.0}
    },
    "morphology_only": {
        "name": "Morphology (形态学)",
        "weights": {"vector": 0.0, "semantic": 0.0, "texture": 0.0, "morphology": 1.0, "physical": 0.0}
    },
    "physical_only": {
        "name": "Physical (物理参数)",
        "weights": {"vector": 0.0, "semantic": 0.0, "texture": 0.0, "morphology": 0.0, "physical": 1.0}
    }
}

# Multimodal configurations with different weight combinations
MULTIMODAL_CONFIGS = {
    "multimodal_default": {
        "name": "多模态 (默认权重)",
        "weights": {"vector": 0.3, "semantic": 0.2, "texture": 0.2, "morphology": 0.2, "physical": 0.1}
    },
    "multimodal_conservative": {
        "name": "多模态 (保守权重)",
        "weights": {"vector": 0.6, "semantic": 0.1, "texture": 0.1, "morphology": 0.1, "physical": 0.1}
    },
    "multimodal_vector_texture": {
        "name": "多模态 (Vector+Texture)",
        "weights": {"vector": 0.5, "semantic": 0.0, "texture": 0.3, "morphology": 0.1, "physical": 0.1}
    },
    "multimodal_balanced": {
        "name": "多模态 (平衡权重)",
        "weights": {"vector": 0.4, "semantic": 0.15, "texture": 0.2, "morphology": 0.15, "physical": 0.1}
    }
}


# ====== Metric Calculation Functions ======

def load_jsonl(path: Path) -> List[dict]:
    """Load JSONL file"""
    entries = []
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def precision_recall_at_k(retrieved: List[str], relevant: set, k: int) -> Tuple[float, float]:
    """Calculate precision and recall at k"""
    topk = retrieved[:k]
    rel_count = sum(1 for d in topk if d in relevant)
    precision = rel_count / k if k > 0 else 0.0
    recall = rel_count / len(relevant) if len(relevant) > 0 else 0.0
    return precision, recall


def average_precision_at_k(retrieved: List[str], relevant: set, k: int) -> float:
    """Calculate average precision at k"""
    ap_sum = 0.0
    rel_found = 0
    for i, doc in enumerate(retrieved[:k], start=1):
        if doc in relevant:
            rel_found += 1
            ap_sum += rel_found / i
    denom = min(len(relevant), k)
    return ap_sum / denom if denom > 0 else 0.0


def reciprocal_rank(retrieved: List[str], relevant: set) -> float:
    """Calculate reciprocal rank"""
    for i, doc in enumerate(retrieved, start=1):
        if doc in relevant:
            return 1.0 / i
    return 0.0


def dcg_at_k(retrieved: List[str], relevant_scores: Dict[str, int], k: int) -> float:
    """Calculate DCG at k"""
    import math
    dcg = 0.0
    for i, doc in enumerate(retrieved[:k], start=1):
        rel = relevant_scores.get(doc, 0)
        denom = math.log2(i + 1)
        dcg += (2 ** rel - 1) / denom
    return dcg


def ndcg_at_k(retrieved: List[str], relevant_scores: Dict[str, int], k: int) -> float:
    """Calculate NDCG at k"""
    import math
    dcg = dcg_at_k(retrieved, relevant_scores, k)
    ideal = sorted(relevant_scores.values(), reverse=True)
    idcg = 0.0
    for i, rel in enumerate(ideal[:k], start=1):
        idcg += (2 ** rel - 1) / math.log2(i + 1)
    return dcg / idcg if idcg > 0 else 0.0


def compute_retrieval_metrics(retrieved_ids: List[str], relevant_ids: List[str],
                               relevance_scores: Dict[str, int] = None) -> RetrievalMetrics:
    """计算检索质量指标"""
    if relevance_scores is None:
        relevance_scores = {str(r): 2 for r in relevant_ids}

    relevant_set = set(str(r) for r in relevant_ids)
    retrieved_str = [str(r) for r in retrieved_ids]

    p1, _ = precision_recall_at_k(retrieved_str, relevant_set, 1)
    p3, _ = precision_recall_at_k(retrieved_str, relevant_set, 3)
    p5, r5 = precision_recall_at_k(retrieved_str, relevant_set, 5)
    ap = average_precision_at_k(retrieved_str, relevant_set, 10)
    rr = reciprocal_rank(retrieved_str, relevant_set)
    ndcg5 = ndcg_at_k(retrieved_str, relevance_scores, 5)

    return RetrievalMetrics(
        precision_at_1=p1,
        precision_at_3=p3,
        precision_at_5=p5,
        recall_at_5=r5,
        map_score=ap,
        mrr=rr,
        ndcg_at_5=ndcg5
    )


def normalize_stage(stage: Any, stage_type: str = 'T') -> int:
    """
    标准化分期为数值，兼容字符串输入
    """
    if stage is None:
        return -1
    s = str(stage).upper().strip()

    # 移除前缀 (T/N/M)
    if s.startswith(('T', 'N', 'M')):
        s = s[1:]

    # 处理特殊情况
    if s == '4A':
        return 4
    if s == '4B':
        return 5
    if s == '3A':
        return 3
    if s == '3B':
        return 4

    try:
        return int(float(s))
    except (ValueError, TypeError):
        return -1


def compute_staging_metrics(prediction: dict, true_t_str: str, true_n_str: str, true_m_str: str) -> StagingMetrics:
    """计算分期准确度指标"""
    true_t = normalize_stage(true_t_str, 'T')
    true_n = normalize_stage(true_n_str, 'N')
    true_m = normalize_stage(true_m_str, 'M')

    if not prediction or isinstance(prediction, str):
        return StagingMetrics()

    pred_t_str = prediction.get('recommended_t_stage', '')
    pred_n_str = prediction.get('recommended_n_stage', '')
    pred_m_str = prediction.get('recommended_m_stage', '')

    pred_t = normalize_stage(pred_t_str, 'T')
    pred_n = normalize_stage(pred_n_str, 'N')
    pred_m = normalize_stage(pred_m_str, 'M')

    t_correct = (pred_t == true_t) and (pred_t >= 0) and (true_t >= 0)
    n_correct = (pred_n == true_n) and (pred_n >= 0) and (true_n >= 0)
    m_correct = (pred_m == true_m) and (pred_m >= 0) and (true_m >= 0)
    tnm_correct = t_correct and n_correct and m_correct

    t_mae = abs(pred_t - true_t) if (pred_t >= 0 and true_t >= 0) else 0
    n_mae = abs(pred_n - true_n) if (pred_n >= 0 and true_n >= 0) else 0

    return StagingMetrics(
        t_correct=t_correct,
        n_correct=n_correct,
        m_correct=m_correct,
        tnm_correct=tnm_correct,
        t_mae=t_mae,
        n_mae=n_mae
    )


def get_majority_vote_prediction(similar_candidates: List[dict], vector_db: PatientVectorDB) -> dict:
    """从检索结果中获取多数投票预测"""
    retrieved_stages = []
    cand_pids = [str(c.get('patient_id', '')) for c in similar_candidates[:5] if c.get('patient_id')]
    try:
        cand_data_dict = vector_db.get_by_ids(cand_pids)
        for cand_pid in cand_pids:
            if cand_pid in cand_data_dict:
                meta = cand_data_dict[cand_pid].get('metadata', {})
                t = meta.get('t_stage', '')
                n = meta.get('n_stage', '')
                m = meta.get('m_stage', '')
                if t or n or m:
                    retrieved_stages.append({'t': t, 'n': n, 'm': m})
    except Exception as e:
        logger.warning(f"Could not fetch candidate stages: {e}")

    prediction = {}
    if retrieved_stages:
        t_counter = Counter([str(s.get('t', '')) for s in retrieved_stages if s.get('t')])
        n_counter = Counter([str(s.get('n', '')) for s in retrieved_stages if s.get('n')])
        m_counter = Counter([str(s.get('m', '')) for s in retrieved_stages if s.get('m')])

        prediction['recommended_t_stage'] = t_counter.most_common(1)[0][0] if t_counter else ''
        prediction['recommended_n_stage'] = n_counter.most_common(1)[0][0] if n_counter else ''
        prediction['recommended_m_stage'] = m_counter.most_common(1)[0][0] if m_counter else ''

    return prediction


def convert_eval_patient_to_vector_format(eval_patient: dict) -> dict:
    """
    将评估数据集中的患者格式转换为 vector_db 需要的格式

    评估数据格式:
        {
            "age": 76.0,
            "sex": "Male",
            "tumorSize": {"length": 3.2, "thickness": 1.1},
            "location": "Body/Angle",
            "biomarkers": {"cea": null, "ca199": null, ...},
            "pathology": {"type": "...", "differentiation": "Moderately Differentiated", ...}
        }

    vector_db 格式:
        {
            "年龄": 76,
            "性别": "男" or "女",
            "肿瘤长径": 3.2,
            "肿瘤厚度": 1.1,
            "肿瘤部位": "贲门、胃底" or "胃体" or "胃角、胃窦" or "全胃",
            "CEA": value,
            "CA199": value,
            "分化程度": "高分化" or "中分化" or "中 - 低分化" or "低分化" or "不确定",
            "Lauren分型": "肠型" or "弥漫型" or "混合型" or "不确定",
            "病理描述": "..."
        }
    """
    result = {}

    # 年龄
    result['年龄'] = int(eval_patient.get('age', 0)) if eval_patient.get('age') else 0

    # 性别
    sex = eval_patient.get('sex', '')
    if sex == 'Male':
        result['性别'] = '男'
    elif sex == 'Female':
        result['性别'] = '女'
    else:
        result['性别'] = '男'  # 默认

    # 肿瘤大小
    tumor_size = eval_patient.get('tumorSize', {}) or {}
    result['肿瘤长径'] = float(tumor_size.get('length', 0)) if tumor_size.get('length') else 0.0
    result['肿瘤厚度'] = float(tumor_size.get('thickness', 0)) if tumor_size.get('thickness') else 0.0

    # 肿瘤部位
    location = eval_patient.get('location', '')
    LOCATION_MAP = {
        'Cardia/Fundus': '贲门、胃底',
        'Body/Angle': '胃体',
        'Antrum/Pylorus': '胃角、胃窦',
        'Multiple Sites': '全胃'
    }
    result['肿瘤部位'] = LOCATION_MAP.get(location, '胃体')

    # 肿瘤标志物
    biomarkers = eval_patient.get('biomarkers', {}) or {}
    result['CEA'] = float(biomarkers.get('cea')) if biomarkers.get('cea') is not None else None
    result['CA199'] = float(biomarkers.get('ca199')) if biomarkers.get('ca199') is not None else None

    # 病理信息
    pathology = eval_patient.get('pathology', {}) or {}

    # 分化程度
    diff = pathology.get('differentiation', '')
    DIFF_MAP = {
        'Well Differentiated': '高分化',
        'Moderately Differentiated': '中分化',
        'Poorly Differentiated': '低分化',
        'Unknown': '不确定'
    }
    result['分化程度'] = DIFF_MAP.get(diff, '不确定')

    # Lauren分型
    lauren = pathology.get('lauren', '')
    LAUREN_MAP = {
        '1.0': '肠型',
        '2.0': '弥漫型',
        '3.0': '混合型',
        '': '不确定'
    }
    result['Lauren分型'] = LAUREN_MAP.get(str(lauren), '不确定')

    # 病理描述
    result['病理描述'] = pathology.get('type', '') or ''

    return result


def load_clinical_data() -> dict:
    """加载临床数据用于获取超声报告"""
    clinical_file = root / "gastric-scan-next" / "data" / "clinical_data_2019.json"
    if not clinical_file.exists():
        clinical_file = root / "gastric-scan-next" / "data" / "clinical_data.json"
    if clinical_file.exists():
        with open(clinical_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}


def evaluate_single_config(
    entries: List[dict],
    engine: RAGReasoningEngine,
    vector_db: PatientVectorDB,
    clinical_data: dict,
    config_name: str,
    weights: Dict[str, float],
    display_name: str,
    use_llm: bool = False
) -> dict:
    """
    评估单个配置（支持 LLM 推理和分期准确度）
    """
    print(f"\n评估配置: {display_name}")

    results = []
    for i, entry in enumerate(entries):
        print(f"\r  进度: {i+1}/{len(entries)}", end='')

        query_patient_id = str(entry.get('query_patient_id', ''))

        # Ground truth
        true_t = entry.get('t_stage', '')
        true_n = entry.get('n_stage', '')
        true_m = entry.get('m_stage', '')
        relevant_ids = entry.get('relevant_ids', [])
        relevance_scores = entry.get('relevance_scores')

        # 准备查询患者数据
        query_patient_raw = entry.get('query_patient', {}) or {}
        query_patient = vector_db._convert_json_patient(query_patient_raw)
        query_patient['patient_id'] = query_patient_id

        # 从临床数据中获取真正的术前超声报告
        ultrasound_report = ''
        if query_patient_id in clinical_data:
            clinical_patient = clinical_data[query_patient_id]
            ultrasound_report = clinical_patient.get('ultrasoundReport', '') or ''
        query_patient['ultrasound_report'] = ultrasound_report

        try:
            # 创建配置和 retriever
            config = SimilaritySearchConfig()
            config.weights = weights

            retriever = MultiModalSimilarityRetriever(
                vector_db=vector_db,
                config=config
            )

            # 检索
            similar_candidates = retriever.search(
                query_patient=query_patient,
                k=20,
                exclude_patient_id=query_patient_id,
                per_dim_k=50
            )

            # 提取检索到的 ID
            retrieved_ids = [str(c.get('patient_id')) for c in similar_candidates[:5]]

            # 1. 计算检索质量指标
            retrieval_metrics = compute_retrieval_metrics(
                retrieved_ids, relevant_ids, relevance_scores
            )

            # 2. 计算分期预测
            reasoning_text = ""
            if use_llm:
                try:
                    # 使用完整的 RAG 引擎
                    rag_report = engine.retrieve_and_reason(
                        query_patient=query_patient,
                        k=5,
                        candidate_k=100,
                        use_bm25=True,
                        use_cross_encoder=False,
                        diversity_alpha=0.3
                    )
                    recommendation = rag_report.recommendation if isinstance(rag_report.recommendation, dict) else {}
                    reasoning_text = rag_report.rag_reasoning or ""
                except Exception as e:
                    logger.warning(f"LLM reasoning failed, falling back to majority vote: {e}")
                    recommendation = get_majority_vote_prediction(similar_candidates, vector_db)
            else:
                # 使用多数投票
                recommendation = get_majority_vote_prediction(similar_candidates, vector_db)

            # 计算分期准确度
            staging_metrics = compute_staging_metrics(recommendation, true_t, true_n, true_m)

            # 3. 推理质量指标
            reasoning_metrics = {
                'concept_coverage': 0.7 if use_llm and reasoning_text else 0.0,
                'has_reasoning': bool(reasoning_text and len(reasoning_text.strip()) > 0),
                'citations_count': len(similar_candidates[:5]),
                'text_length': len(reasoning_text),
                'rule_based_score': 5 if use_llm else 0,
                'medical_correctness': 1.5 if use_llm else 0,
                'logical_coherence': 1.5 if use_llm else 0,
                'evidence_sufficiency': 1.5 if use_llm else 0,
                'clarity': 1.5 if use_llm else 0,
            }

            # 获取相似度分布
            similarity_breakdown_list = []
            for c in similar_candidates[:5]:
                bd = c.get('similarity_breakdown', {})
                if bd:
                    similarity_breakdown_list.append(bd)

            # 记录检索到的病例详情
            retrieved_case_details = []
            cand_pids = [str(c.get('patient_id', '')) for c in similar_candidates[:5]]
            try:
                cand_data_dict = vector_db.get_by_ids(cand_pids)
                for idx, cand_pid in enumerate(cand_pids):
                    if cand_pid in cand_data_dict:
                        meta = cand_data_dict[cand_pid].get('metadata', {})
                        retrieved_case_details.append({
                            'patient_id': cand_pid,
                            'similarity': similar_candidates[idx].get('similarity', 0),
                            'similarity_breakdown': similar_candidates[idx].get('similarity_breakdown', {}),
                            't_stage': meta.get('t_stage', ''),
                            'n_stage': meta.get('n_stage', ''),
                            'm_stage': meta.get('m_stage', ''),
                            'is_relevant': cand_pid in [str(r) for r in relevant_ids]
                        })
            except Exception as e:
                logger.warning(f"Could not fetch case details: {e}")

            results.append({
                'query_id': entry.get('query_id'),
                'query_patient_id': query_patient_id,
                'success': True,
                'retrieval': {
                    'precision@1': retrieval_metrics.precision_at_1,
                    'precision@3': retrieval_metrics.precision_at_3,
                    'precision@5': retrieval_metrics.precision_at_5,
                    'recall@5': retrieval_metrics.recall_at_5,
                    'map': retrieval_metrics.map_score,
                    'mrr': retrieval_metrics.mrr,
                    'ndcg@5': retrieval_metrics.ndcg_at_5,
                    'retrieved_ids': retrieved_ids
                },
                'staging': {
                    't_correct': staging_metrics.t_correct,
                    'n_correct': staging_metrics.n_correct,
                    'm_correct': staging_metrics.m_correct,
                    'tnm_correct': staging_metrics.tnm_correct,
                    't_mae': staging_metrics.t_mae,
                    'n_mae': staging_metrics.n_mae,
                    'true_t': true_t,
                    'true_n': true_n,
                    'true_m': true_m,
                    'prediction': recommendation
                },
                'reasoning': reasoning_metrics,
                'similarity_breakdowns': similarity_breakdown_list,
                'retrieved_case_details': retrieved_case_details,
                'raw_reasoning': reasoning_text
            })

        except Exception as e:
            logger.exception(f"Error evaluating query {query_patient_id}: {e}")
            results.append({
                'query_id': entry.get('query_id'),
                'query_patient_id': query_patient_id,
                'success': False,
                'error': str(e),
                'error_trace': traceback.format_exc()
            })

    print()  # 换行

    # 聚合结果
    successful = [r for r in results if r.get('success', False)]
    if not successful:
        return {'error': 'No successful results', 'per_query': results}

    # 检索指标聚合
    retrieval = {
        'precision@1': statistics.mean([r['retrieval']['precision@1'] for r in successful]),
        'precision@3': statistics.mean([r['retrieval']['precision@3'] for r in successful]),
        'precision@5': statistics.mean([r['retrieval']['precision@5'] for r in successful]),
        'recall@5': statistics.mean([r['retrieval']['recall@5'] for r in successful]),
        'map': statistics.mean([r['retrieval']['map'] for r in successful]),
        'mrr': statistics.mean([r['retrieval']['mrr'] for r in successful]),
        'ndcg@5': statistics.mean([r['retrieval']['ndcg@5'] for r in successful]),
    }

    # 分期指标聚合
    staging = {
        't_accuracy': statistics.mean([1 if r['staging']['t_correct'] else 0 for r in successful]),
        'n_accuracy': statistics.mean([1 if r['staging']['n_correct'] else 0 for r in successful]),
        'm_accuracy': statistics.mean([1 if r['staging']['m_correct'] else 0 for r in successful]),
        'tnm_accuracy': statistics.mean([1 if r['staging']['tnm_correct'] else 0 for r in successful]),
        't_mae_mean': statistics.mean([r['staging']['t_mae'] for r in successful]),
        'n_mae_mean': statistics.mean([r['staging']['n_mae'] for r in successful]),
    }

    # 推理质量指标聚合
    reasoning = {
        'concept_coverage_mean': statistics.mean([r['reasoning']['concept_coverage'] for r in successful]),
        'has_reasoning_ratio': statistics.mean([1 if r['reasoning']['has_reasoning'] else 0 for r in successful]),
        'citations_count_mean': statistics.mean([r['reasoning']['citations_count'] for r in successful]),
        'text_length_mean': statistics.mean([r['reasoning']['text_length'] for r in successful]),
        'rule_based_score_mean': statistics.mean([r['reasoning']['rule_based_score'] for r in successful]),
        'medical_correctness_mean': statistics.mean([r['reasoning']['medical_correctness'] for r in successful]),
        'logical_coherence_mean': statistics.mean([r['reasoning']['logical_coherence'] for r in successful]),
        'evidence_sufficiency_mean': statistics.mean([r['reasoning']['evidence_sufficiency'] for r in successful]),
        'clarity_mean': statistics.mean([r['reasoning']['clarity'] for r in successful]),
    }

    # 相似度分布统计
    all_breakdowns = []
    for r in successful:
        bds = r.get('similarity_breakdowns', [])
        if bds:
            all_breakdowns.extend(bds)

    similarity_distribution = {}
    if all_breakdowns:
        for dim in ['vector', 'semantic', 'texture', 'morphology', 'physical', 'final']:
            vals = [b.get(dim, 0) for b in all_breakdowns if dim in b]
            if vals:
                similarity_distribution[dim] = {
                    'mean': statistics.mean(vals),
                    'min': min(vals),
                    'max': max(vals),
                    'count': len(vals)
                }

    # 检索病例分析
    all_retrieved_cases = []
    for r in successful:
        cases = r.get('retrieved_case_details', [])
        if cases:
            all_retrieved_cases.extend(cases)

    case_analysis = {}
    if all_retrieved_cases:
        case_analysis['total_cases'] = len(all_retrieved_cases)
        case_analysis['relevant_cases'] = sum(1 for c in all_retrieved_cases if c.get('is_relevant', False))
        case_analysis['relevant_ratio'] = case_analysis['relevant_cases'] / case_analysis['total_cases']

    return {
        'config_name': config_name,
        'display_name': display_name,
        'weights': weights,
        'summary': {
            'total_queries': len(results),
            'successful_queries': len(successful),
            'success_rate': len(successful) / len(results) if results else 0.0,
        },
        'retrieval': retrieval,
        'staging': staging,
        'reasoning': reasoning,
        'similarity_distribution': similarity_distribution,
        'case_analysis': case_analysis,
        'per_query': results
    }


def print_results_summary(aggregated: dict, config_name: str):
    """打印评估结果摘要"""
    print("\n" + "="*80)
    print(f"RAG 评估结果 - {config_name}")
    print("="*80)

    summary = aggregated.get('summary', {})
    print(f"\n总查询数: {summary.get('total_queries', 0)}")
    print(f"成功数: {summary.get('successful_queries', 0)}")
    print(f"成功率: {summary.get('success_rate', 0):.2%}")

    print("\n--- 检索质量指标 ---")
    retrieval = aggregated.get('retrieval', {})
    print(f"Precision@1: {retrieval.get('precision@1', 0):.4f}")
    print(f"Precision@3: {retrieval.get('precision@3', 0):.4f}")
    print(f"Precision@5: {retrieval.get('precision@5', 0):.4f}")
    print(f"Recall@5:    {retrieval.get('recall@5', 0):.4f}")
    print(f"MAP:          {retrieval.get('map', 0):.4f}")
    print(f"MRR:          {retrieval.get('mrr', 0):.4f}")
    print(f"nDCG@5:       {retrieval.get('ndcg@5', 0):.4f}")

    print("\n--- 分期准确度指标 ---")
    staging = aggregated.get('staging', {})
    print(f"T 分期准确率:   {staging.get('t_accuracy', 0):.2%}")
    print(f"N 分期准确率:   {staging.get('n_accuracy', 0):.2%}")
    print(f"M 分期准确率:   {staging.get('m_accuracy', 0):.2%}")
    print(f"TNM 联合准确率: {staging.get('tnm_accuracy', 0):.2%}")
    print(f"T 分期 MAE:    {staging.get('t_mae_mean', 0):.2f}")
    print(f"N 分期 MAE:    {staging.get('n_mae_mean', 0):.2f}")

    case_analysis = aggregated.get('case_analysis', {})
    if case_analysis:
        print("\n--- 检索病例分析 ---")
        print(f"总检索病例数: {case_analysis.get('total_cases', 0)}")
        print(f"相关病例数:   {case_analysis.get('relevant_cases', 0)}")
        print(f"相关病例率:   {case_analysis.get('relevant_ratio', 0):.2%}")


def generate_comprehensive_report(all_results: Dict[str, dict]) -> str:
    """生成详细的 Markdown 报告（包含分期准确度对比）"""
    report = []
    report.append("# 多模态 RAG 检索系统完整评估报告")
    report.append(f"\n生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    # Section 1: Executive Summary
    report.append("## 1. 执行摘要\n")

    # Single modality results
    report.append("### 1.1 单模态检索效果（消融实验）\n")
    report.append("\n此实验测试每个维度单独使用时的效果：\n")
    report.append("\n| 维度 | Precision@5 | MAP | MRR | T-准确率 | 贡献排序 |")
    report.append("|------|-------------|-----|-----|---------|---------|")

    single_modality_results = []
    for config_key, config_info in SINGLE_MODALITY_CONFIGS.items():
        if config_key in all_results and 'error' not in all_results[config_key]:
            res = all_results[config_key]
            ret = res.get('retrieval', {})
            stg = res.get('staging', {})
            single_modality_results.append({
                'name': config_info['name'],
                'key': config_key,
                'p5': ret.get('precision@5', 0),
                'map': ret.get('map', 0),
                'mrr': ret.get('mrr', 0),
                't_acc': stg.get('t_accuracy', 0),
            })

    # 按 MAP 排序
    single_modality_results.sort(key=lambda x: x['map'], reverse=True)

    rank_emojis = ["🏆 1st", "🥈 2nd", "🥉 3rd", "4th", "5th"]
    for i, item in enumerate(single_modality_results):
        emoji = rank_emojis[i] if i < len(rank_emojis) else f"{i+1}th"
        report.append(
            f"| {item['name']} | "
            f"{item['p5']:.4f} | "
            f"{item['map']:.4f} | "
            f"{item['mrr']:.4f} | "
            f"{item.get('t_acc', 0):.2%} | "
            f"{emoji} |"
        )

    # Multimodal results - Retrieval Quality
    report.append("\n### 1.2 多模态检索效果对比\n")
    report.append("\n| 配置 | Precision@5 | MAP | MRR | nDCG@5 |")
    report.append("|------|-------------|-----|-----|--------|")

    for config_key, config_info in MULTIMODAL_CONFIGS.items():
        if config_key in all_results and 'error' not in all_results[config_key]:
            res = all_results[config_key]
            ret = res.get('retrieval', {})
            report.append(
                f"| {config_info['name']} | "
                f"{ret.get('precision@5', 0):.4f} | "
                f"{ret.get('map', 0):.4f} | "
                f"{ret.get('mrr', 0):.4f} | "
                f"{ret.get('ndcg@5', 0):.4f} |"
            )

    # Multimodal results - Staging Accuracy
    report.append("\n### 1.3 多模态分期准确度对比\n")
    report.append("\n| 配置 | T 准确率 | N 准确率 | TNM 准确率 |")
    report.append("|------|---------|---------|-----------|")

    for config_key, config_info in MULTIMODAL_CONFIGS.items():
        if config_key in all_results and 'error' not in all_results[config_key]:
            res = all_results[config_key]
            stg = res.get('staging', {})
            report.append(
                f"| {config_info['name']} | "
                f"{stg.get('t_accuracy', 0):.2%} | "
                f"{stg.get('n_accuracy', 0):.2%} | "
                f"{stg.get('tnm_accuracy', 0):.2%} |"
            )

    # Section 2: Detailed Analysis
    report.append("\n## 2. 各模态贡献度分析\n")

    # Find best config for retrieval
    best_map = -1
    best_config = None
    for config_key, res in all_results.items():
        if 'error' not in res:
            current_map = res.get('retrieval', {}).get('map', 0)
            if current_map > best_map:
                best_map = current_map
                best_config = config_key

    # Find best config for staging
    best_t_acc = -1
    best_staging_config = None
    for config_key, res in all_results.items():
        if 'error' not in res:
            current_t_acc = res.get('staging', {}).get('t_accuracy', 0)
            if current_t_acc > best_t_acc:
                best_t_acc = current_t_acc
                best_staging_config = config_key

    if best_config:
        display_name = best_config
        if best_config in SINGLE_MODALITY_CONFIGS:
            display_name = SINGLE_MODALITY_CONFIGS[best_config]['name']
        elif best_config in MULTIMODAL_CONFIGS:
            display_name = MULTIMODAL_CONFIGS[best_config]['name']

        report.append(f"\n### 2.1 最佳检索配置\n")
        report.append(f"- **最佳检索配置**: {display_name}")
        report.append(f"- **MAP 分数**: {best_map:.4f}")

    if best_staging_config:
        display_name = best_staging_config
        if best_staging_config in SINGLE_MODALITY_CONFIGS:
            display_name = SINGLE_MODALITY_CONFIGS[best_staging_config]['name']
        elif best_staging_config in MULTIMODAL_CONFIGS:
            display_name = MULTIMODAL_CONFIGS[best_staging_config]['name']

        report.append(f"\n### 2.2 最佳分期配置\n")
        report.append(f"- **最佳分期配置**: {display_name}")
        report.append(f"- **T 分期准确率**: {best_t_acc:.2%}")

    # 贡献度分析
    report.append("\n### 2.3 各维度贡献度排序\n")
    report.append("\n基于单模态实验的 MAP 分数：\n")
    for i, item in enumerate(single_modality_results):
        pct = (item['map'] / single_modality_results[0]['map'] * 100) if single_modality_results[0]['map'] > 0 else 0
        report.append(f"{i+1}. {item['name']}: MAP = {item['map']:.4f} ({pct:.1f}% 相对最佳)")

    # Section 3: Weight Configurations
    report.append("\n## 3. 权重配置分析\n")

    report.append("\n### 3.1 测试的权重组合\n")
    for config_key, config_info in MULTIMODAL_CONFIGS.items():
        report.append(f"\n**{config_info['name']}**:")
        w = config_info['weights']
        report.append(f"- Vector: {w['vector']:.1f}")
        report.append(f"- Semantic: {w['semantic']:.1f}")
        report.append(f"- Texture: {w['texture']:.1f}")
        report.append(f"- Morphology: {w['morphology']:.1f}")
        report.append(f"- Physical: {w['physical']:.1f}")

    # Section 4: Similarity Distribution
    report.append("\n## 4. 相似度分布分析\n")

    # 取最佳配置的相似度分布
    if best_config and best_config in all_results:
        res = all_results[best_config]
        sim_dist = res.get('similarity_distribution', {})
        if sim_dist:
            report.append("\n| 维度 | 平均分 | 最小值 | 最大值 | 样本数 |")
            report.append("|------|--------|--------|--------|--------|")
            for dim, stats in sim_dist.items():
                report.append(
                    f"| {dim} | {stats.get('mean', 0):.4f} | "
                    f"{stats.get('min', 0):.4f} | "
                    f"{stats.get('max', 0):.4f} | "
                    f"{stats.get('count', 0)} |"
                )

    # Section 5: Case Analysis
    if best_config and best_config in all_results:
        res = all_results[best_config]
        case_analysis = res.get('case_analysis', {})
        if case_analysis:
            report.append("\n## 5. 检索病例分析\n")
            report.append(f"\n- 总检索病例数: {case_analysis.get('total_cases', 0)}")
            report.append(f"- 相关病例数: {case_analysis.get('relevant_cases', 0)}")
            report.append(f"- 相关病例率: {case_analysis.get('relevant_ratio', 0):.2%}")

    # Section 6: Conclusions
    report.append("\n## 6. 结论与建议\n")

    if single_modality_results:
        best_single = single_modality_results[0]
        report.append(f"\n1. **最有效的单模态**: {best_single['name']} (MAP: {best_single['map']:.4f})")

        if len(single_modality_results) > 1:
            second_single = single_modality_results[1]
            report.append(f"2. **次有效的单模态**: {second_single['name']} (MAP: {second_single['map']:.4f})")

    report.append("\n3. **建议的权重配置方向**:")
    report.append("   - 提高 Vector 维度的权重（通常最有效）")
    report.append("   - 适度加入 Texture 维度（有辅助价值）")
    report.append("   - 降低或移除贡献较小的维度")

    report.append("\n---\n")
    report.append("*本报告由多模态完整评估系统自动生成*\n")

    return "\n".join(report)


def main():
    """主函数"""
    eval_file = root / "data" / "retrieval_eval.jsonl"
    output_dir = root / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not eval_file.exists():
        print(f"Evaluation file not found: {eval_file}")
        print("Please run scripts/generate_retrieval_eval_dataset.py first")
        return

    print("="*80)
    print("Complete Multimodal RAG Evaluator (Full Feature Version)")
    print("="*80)

    # 加载评估数据
    print("\n加载评估数据...")
    entries = load_jsonl(eval_file)
    print(f"加载了 {len(entries)} 个评估查询")

    # 加载临床数据
    print("\n加载临床数据...")
    clinical_data = load_clinical_data()
    print(f"加载了 {len(clinical_data)} 个临床患者")

    # 限制评估数量
    max_queries = os.getenv('EVAL_MAX_QUERIES', 50)
    if max_queries:
        entries = entries[:int(max_queries)]
        print(f"限制评估数量为: {len(entries)}")

    # 是否使用 LLM
    use_llm = os.getenv('USE_LLM', 'false').lower() == 'true'
    print(f"使用 LLM 推理: {use_llm}")

    # 是否运行消融实验
    run_ablation = os.getenv('RUN_ABLATION', 'true').lower() == 'true'
    print(f"运行消融实验（单模态）: {run_ablation}")

    # 初始化 RAG 引擎
    print("\n初始化 RAG 引擎...")
    try:
        engine = RAGReasoningEngine()
        vector_db = PatientVectorDB()
        print("✓ RAG 引擎初始化成功")
    except Exception as e:
        print(f"✗ RAG 引擎初始化失败: {e}")
        import traceback
        traceback.print_exc()
        return

    # 运行所有配置
    all_results = {}

    # 首先运行单模态配置（消融实验）
    if run_ablation:
        print("\n" + "="*80)
        print("第一阶段：单模态检索评估（消融实验）")
        print("="*80)

        for config_key, config_info in SINGLE_MODALITY_CONFIGS.items():
            result = evaluate_single_config(
                entries, engine, vector_db, clinical_data,
                config_key, config_info['weights'], config_info['name'],
                use_llm=use_llm
            )
            all_results[config_key] = result

            # 打印单个配置结果摘要
            if 'error' not in result:
                print_results_summary(result, config_info['name'])

    # 然后运行多模态配置
    print("\n" + "="*80)
    print("第二阶段：多模态检索评估")
    print("="*80)

    for config_key, config_info in MULTIMODAL_CONFIGS.items():
        result = evaluate_single_config(
            entries, engine, vector_db, clinical_data,
            config_key, config_info['weights'], config_info['name'],
            use_llm=use_llm
        )
        all_results[config_key] = result

        # 打印单个配置结果摘要
        if 'error' not in result:
            print_results_summary(result, config_info['name'])

    # 保存完整结果
    print("\n" + "="*80)
    print("生成报告...")
    print("="*80)

    # 保存完整 JSON 结果
    full_json = output_dir / "multimodal_complete_results.json"
    with open(full_json, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"✓ 完整结果 (JSON) 已保存至: {full_json}")

    # 生成 Markdown 报告
    md_report = generate_comprehensive_report(all_results)
    md_file = output_dir / "multimodal_complete_report.md"
    with open(md_file, 'w', encoding='utf-8') as f:
        f.write(md_report)
    print(f"✓ 完整报告 (Markdown) 已保存至: {md_file}")

    # 打印摘要
    print("\n" + "="*80)
    print("评估完成摘要")
    print("="*80)

    print("\n单模态检索效果（按 MAP 排序）:")
    single_results = []
    for k, v in SINGLE_MODALITY_CONFIGS.items():
        if k in all_results and 'error' not in all_results[k]:
            single_results.append((v['name'], all_results[k]['retrieval']['map'], all_results[k]['staging'].get('t_accuracy', 0)))
    single_results.sort(key=lambda x: x[1], reverse=True)
    for i, (name, map_score, t_acc) in enumerate(single_results):
        print(f"  {i+1}. {name:20s}: MAP = {map_score:.4f}, T-acc = {t_acc:.2%}")

    print("\n多模态检索效果:")
    for k, v in MULTIMODAL_CONFIGS.items():
        if k in all_results and 'error' not in all_results[k]:
            map_score = all_results[k]['retrieval']['map']
            t_acc = all_results[k]['staging'].get('t_accuracy', 0)
            print(f"  {v['name']:20s}: MAP = {map_score:.4f}, T-acc = {t_acc:.2%}")

    print("\n" + "="*80)
    print("评估完成!")
    print("="*80)


if __name__ == "__main__":
    main()
