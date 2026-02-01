from dataclasses import dataclass
from typing import List
import numpy as np
import json
import re
import logging
from pathlib import Path

try:
    from api.vector_db import PatientVectorDB
    from api.llm_integration import LLMProvider
except ImportError:
    from vector_db import PatientVectorDB
    from llm_integration import LLMProvider
from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)


# 解码映射表（与 vector_db.py 编码映射保持一致）
SEX_DECODE = {0: "女", 1: "男"}
LOCATION_DECODE = {0: "贲门、胃底", 1: "胃体", 2: "胃角、胃窦", 3: "全胃"}
DIFF_DECODE = {1: "高分化", 2: "中分化", 3: "中-低分化", 4: "低分化", 5: "不确定"}
LAUREN_DECODE = {1: "肠型", 2: "弥漫型", 3: "混合型", 4: "不确定"}
T_STAGE_DECODE = {0: "T0", 1: "T1", 2: "T2", 3: "T3", 4: "T4a", 5: "T4b"}
N_STAGE_DECODE = {0: "N0", 1: "N1", 2: "N2", 3: "N3a", 4: "N3b"}
M_STAGE_DECODE = {0: "M0", 1: "M1"}
PSTAGE_DECODE = {0: "未确定", 1: "I", 2: "II", 3: "III", 4: "IV"}


def _strip_think_blocks(text: str) -> str:
    """
    清除 deepseek-r1 等推理模型返回的 <think>...</think> 块。
    这些块包含模型的内部推理过程，会干扰 JSON 提取。
    """
    if not text:
        return ""
    # 移除 <think>...</think> 块（含多行内容）
    cleaned = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    return cleaned.strip()


def _safe_decode(value, decode_map: dict, default: str = "未知") -> str:
    """
    安全解码函数：处理类型转换和缺失值
    
    Args:
        value: 要解码的值（可能是int、float、str、None）
        decode_map: 解码映射表
        default: 解码失败时的默认值
    
    Returns:
        解码后的字符串
    """
    if value is None:
        return default
    
    try:
        # 尝试转换为整数
        value_int = int(value)
        return decode_map.get(value_int, default)
    except (ValueError, TypeError):
        return default


@dataclass
class RAGReport:
    """RAG推理报告"""
    query_patient_id: str
    similar_cases: List[dict]
    rag_reasoning: str
    recommendation: dict
    confidence: float


def _normalize_bm25(scores: np.ndarray) -> np.ndarray:
    """将BM25分数归一化到 [0, 1]"""
    if scores.max() == scores.min():
        return np.zeros_like(scores)
    return (scores - scores.min()) / (scores.max() - scores.min())


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """计算余弦距离"""
    dot = np.dot(a, b)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if norm == 0:
        return 1.0
    return 1.0 - dot / norm


def extract_recommendation(reasoning_text: str) -> dict:
    """从LLM推理文本中提取推荐结果。

    支持 deepseek-r1 等推理模型的 <think>...</think> 输出格式。
    使用多重策略提取 JSON：先清理思考块，再尝试多种匹配方式。
    """
    if not reasoning_text or not reasoning_text.strip():
        return {"raw_reasoning": "", "extraction_failed": True}

    # 第一步：清除 <think> 块，只保留实际回复内容
    cleaned = _strip_think_blocks(reasoning_text)

    if not cleaned:
        # 如果清除后为空（整个回复都在 <think> 块内），尝试从原文提取
        cleaned = reasoning_text

    # 第二步：尝试从清理后的文本中提取 JSON
    # 策略1：查找最后一个完整的 JSON 对象（通常是最终答案）
    json_candidates = list(re.finditer(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', cleaned))
    for match in reversed(json_candidates):
        try:
            result = json.loads(match.group())
            # 验证是否包含预期的分期字段
            if any(k in result for k in ['recommended_t_stage', 'reasoning', 'confidence']):
                return result
        except json.JSONDecodeError:
            continue

    # 策略2：寻找从 { 到 } 的最大 JSON 块（贪婪匹配）
    try:
        start = cleaned.find('{')
        end = cleaned.rfind('}') + 1
        if start >= 0 and end > start:
            result = json.loads(cleaned[start:end])
            return result
    except (json.JSONDecodeError, ValueError):
        pass

    # 策略3：如果上述都失败，尝试从原始文本（不清理）提取
    # 此时只查找 </think> 之后的内容
    think_end = reasoning_text.rfind('</think>')
    if think_end >= 0:
        after_think = reasoning_text[think_end + len('</think>'):].strip()
        try:
            start = after_think.find('{')
            end = after_think.rfind('}') + 1
            if start >= 0 and end > start:
                result = json.loads(after_think[start:end])
                return result
        except (json.JSONDecodeError, ValueError):
            pass

    logger.warning("JSON提取失败，返回原始推理文本")
    return {"raw_reasoning": cleaned, "extraction_failed": True}


def calculate_confidence(similar_cases: List[dict]) -> float:
    """基于相似病例的分期一致性计算置信度"""
    if not similar_cases:
        return 0.0

    t_stages = [c.get('t_stage', -1) for c in similar_cases if c.get('t_stage') is not None]
    if not t_stages:
        return 0.0

    # 众数占比作为置信度
    from collections import Counter
    counter = Counter(t_stages)
    most_common_count = counter.most_common(1)[0][1]
    return round(most_common_count / len(t_stages), 2)


class RAGReasoningEngine:
    """RAG推理引擎"""

    def __init__(self, clinical_data_path: str = None):
        self.vector_db = PatientVectorDB()
        self.llm = LLMProvider('gemma3:12b')
        # self.llm = LLMProvider('openai')

        # 如果没有提供路径，使用动态计算的绝对路径
        if clinical_data_path is None:
            api_dir = Path(__file__).parent
            project_root = api_dir.parent
            clinical_data_path = str(project_root / "gastric-scan-next" / "data" / "clinical_data.json")
        self.clinical_data_path = clinical_data_path

    def retrieve_and_reason(
        self,
        query_patient: dict,
        k: int = 5,
        use_bm25: bool = True,
    ) -> RAGReport:
        """检索相似患者并进行推理"""

        # Step 1: 向量化查询
        query_vector = self.vector_db.vectorize_query(query_patient)

        # Step 2: 向量检索（取 2k 个候选），排除query本人
        candidate_patients = self.vector_db.search(
            query_vector, 
            k=k * 2,
            exclude_patient_id=query_patient.get('patient_id')
        )

        # Step 3: BM25重排（可选）
        if use_bm25 and len(candidate_patients) > 0:
            candidate_patients = self._rerank_with_bm25(
                query_patient, candidate_patients
            )

        # Step 4: 多样性过滤
        final_patients = self._ensure_diversity(
            candidate_patients, query_vector, k
        )

        # Step 5: 获取详细信息（metadata已在search结果中）
        similar_cases = []
        for p in final_patients:
            case = p['metadata'].copy()
            case['patient_id'] = p['patient_id']
            case['similarity'] = p['similarity']
            case['pathology'] = p.get('pathology', '')
            similar_cases.append(case)

        # Step 5.5: 检查诊断数据完整性 (DATA QUALITY CHECK)
        diagnosis_complete_count = sum(
            1 for c in similar_cases 
            if c.get('t_stage') is not None and c.get('n_stage') is not None 
            and c.get('m_stage') is not None
        )
        diagnosis_completeness = diagnosis_complete_count / len(similar_cases) if similar_cases else 0

        # Step 6: LLM推理
        reasoning_prompt = self._build_rag_reasoning_prompt(
            query_patient, similar_cases, diagnosis_completeness
        )

        try:
            raw_reasoning = self.llm.invoke(reasoning_prompt, max_tokens=2048)
        except Exception as e:
            logger.error(f"LLM调用失败: {e}")
            raw_reasoning = ""

        # Step 6.5: 清理推理模型的 <think> 块，提取实际回复
        cleaned_reasoning = _strip_think_blocks(raw_reasoning)
        recommendation = extract_recommendation(raw_reasoning)

        # 如果 JSON 提取失败，生成基于统计的兜底推荐
        if recommendation.get("extraction_failed"):
            recommendation = self._generate_fallback_recommendation(similar_cases)
            # 保留推理文本用于展示（已清理 <think> 块）
            if cleaned_reasoning:
                recommendation["reasoning"] = cleaned_reasoning

        # Step 7: 生成报告
        # rag_reasoning 使用清理后的内容（便于前端展示和 JSON 解析）
        display_reasoning = cleaned_reasoning if cleaned_reasoning else raw_reasoning
        return RAGReport(
            query_patient_id=str(query_patient.get('patient_id', 'unknown')),
            similar_cases=similar_cases,
            rag_reasoning=display_reasoning,
            recommendation=recommendation,
            confidence=calculate_confidence(similar_cases)
        )

    def _rerank_with_bm25(self, query_patient: dict, candidates: list) -> list:
        """使用BM25对候选患者重排"""

        query_text = (
            f"患者 {query_patient.get('age', '')}岁 "
            f"{SEX_DECODE.get(query_patient.get('sex', 0), '')} "
            f"分化{DIFF_DECODE.get(query_patient.get('differentiation', 0), '')} "
            f"Lauren{LAUREN_DECODE.get(query_patient.get('lauren', 0), '')} "
            f"位置{LOCATION_DECODE.get(query_patient.get('location', 0), '')} "
            f"长径{query_patient.get('tumor_length', '')}cm "
            f"厚径{query_patient.get('tumor_thickness', '')}cm"
        )

        # 用每个候选患者的病理文本构建语料
        corpus = []
        for p in candidates:
            text = p.get('pathology', '')
            meta = p.get('metadata', {})
            meta_text = (
                f"{SEX_DECODE.get(meta.get('sex', 0), '')} "
                f"{meta.get('age', '')}岁 "
                f"{DIFF_DECODE.get(meta.get('differentiation', 0), '')} "
                f"Lauren{LAUREN_DECODE.get(meta.get('lauren', 0), '')} "
                f"{LOCATION_DECODE.get(meta.get('location', 0), '')}"
            )
            corpus.append((text + " " + meta_text).split())

        if not corpus:
            return candidates

        bm25 = BM25Okapi(corpus)
        bm25_scores = bm25.get_scores(query_text.split())
        normalized_bm25 = _normalize_bm25(bm25_scores)

        # 融合向量相似度 + BM25分数
        for candidate, bm25_score in zip(candidates, normalized_bm25):
            candidate['hybrid_score'] = (
                0.7 * candidate['similarity'] +
                0.3 * float(bm25_score)
            )

        return sorted(candidates, key=lambda x: x['hybrid_score'], reverse=True)

    def _ensure_diversity(
        self, candidates: list, query_vector: np.ndarray, k: int
    ) -> list:
        """MMR多样性过滤"""
        if len(candidates) <= k:
            return candidates

        # 为每个候选生成向量（从metadata重建）
        candidate_vectors = []
        for c in candidates:
            meta = c.get('metadata', {})
            vec = self.vector_db.vectorize_query(meta)
            candidate_vectors.append(vec)

        selected_indices = [0]  # 先选最相似的
        remaining = list(range(1, len(candidates)))

        while len(selected_indices) < k and remaining:
            best_idx = None
            best_mmr = -1

            for idx in remaining:
                # 与查询的相关性
                relevance = candidates[idx].get(
                    'hybrid_score', candidates[idx]['similarity']
                )
                # 与已选集合的最大相似度（惩罚冗余）
                max_sim = max(
                    1 - _cosine_distance(candidate_vectors[idx], candidate_vectors[s])
                    for s in selected_indices
                )
                mmr = 0.7 * relevance - 0.3 * max_sim
                if mmr > best_mmr:
                    best_mmr = mmr
                    best_idx = idx

            if best_idx is not None:
                selected_indices.append(best_idx)
                remaining.remove(best_idx)

        return [candidates[i] for i in selected_indices]

    def _build_rag_reasoning_prompt(
        self, query_patient: dict, similar_cases: list, diagnosis_completeness: float = 1.0
    ) -> str:
        """构建RAG推理提示
        
        Args:
            query_patient: 查询患者数据
            similar_cases: 相似患者列表
            diagnosis_completeness: 诊断数据完整度 (0-1)
        """

        sex_str = _safe_decode(query_patient.get('sex'), SEX_DECODE)
        loc_str = _safe_decode(query_patient.get('location'), LOCATION_DECODE)
        diff_str = _safe_decode(query_patient.get('differentiation'), DIFF_DECODE)
        lauren_str = _safe_decode(query_patient.get('lauren'), LAUREN_DECODE)

        # 数据质量警告
        quality_warning = ""
        if diagnosis_completeness < 1.0:
            warning_pct = int((1 - diagnosis_completeness) * 100)
            quality_warning = f"\n⚠️ 注意：{warning_pct}%的参考患者诊断数据不完整，推理结果可能有偏差。"

        prompt = f"""你是一位胃癌病理诊断专家。现在有一个新患者需要诊断。{quality_warning}

                **新患者信息:**
                - ID: {query_patient.get('patient_id', 'unknown')}
                - 性别: {sex_str} | 年龄: {query_patient.get('age', '未知')}岁
                - 肿瘤大小: 长径{query_patient.get('tumor_length', '?')}cm × 厚径{query_patient.get('tumor_thickness', '?')}cm
                - 超声位置: {loc_str}
                - CEA: {'阳性' if query_patient.get('cea') == 1 else '阴性'}
                - CA199: {'阳性' if query_patient.get('ca199') == 1 else '阴性'}
                - 分化程度: {diff_str}
                - Lauren分型: {lauren_str}
                - 病理: {query_patient.get('pathology', '无')}

                **最相似的{len(similar_cases)}个历史患者（已证实诊断）:**
                """

        for i, case in enumerate(similar_cases, 1):
            c_sex = _safe_decode(case.get('sex'), SEX_DECODE)
            c_loc = _safe_decode(case.get('location'), LOCATION_DECODE)
            c_diff = _safe_decode(case.get('differentiation'), DIFF_DECODE)
            c_lauren = _safe_decode(case.get('lauren'), LAUREN_DECODE)
            c_t = _safe_decode(case.get('t_stage'), T_STAGE_DECODE)
            c_n = _safe_decode(case.get('n_stage'), N_STAGE_DECODE)
            c_m = _safe_decode(case.get('m_stage'), M_STAGE_DECODE)
            c_ps = _safe_decode(case.get('p_stage'), PSTAGE_DECODE)

            prompt += f"""
                    患者{i}（相似度: {case.get('similarity', '?')}）:
                    - 性别: {c_sex} | 年龄: {case.get('age', '?')}岁
                    - 肿瘤: 长径{case.get('tumor_length', '?')}cm × 厚径{case.get('tumor_thickness', '?')}cm | 位置: {c_loc}
                    - CEA: {'阳性' if case.get('cea') == 1 else '阴性'} | CA199: {'阳性' if case.get('ca199') == 1 else '阴性'}
                    - 分化: {c_diff} | Lauren: {c_lauren}
                    - **已验证分期: {c_t} {c_n} {c_m} | pStage {c_ps}**
                    - 病理: {case.get('pathology', '无')[:100]}...
                    """

        prompt += """
                **任务:**
                1. 分析新患者与这些参考患者的相似性和差异性
                2. 基于相似患者的已验证诊断，为新患者推断T/N/M分期
                3. 评估推荐的可靠性（基于相似患者的诊断一致性）
                4. 识别新患者的独特特征或风险因素

                **重要：请直接以纯JSON格式返回结果，不要包含任何其他文本、注释或markdown代码块标记。**
                **JSON 必须包含以下所有字段：**
                {
                "recommended_t_stage": "T3",
                "recommended_n_stage": "N1",
                "recommended_m_stage": "M0",
                "recommended_p_stage": "III",
                "reasoning": "该患者与患者1和患者3高度相似，综合分析...",
                "confidence": 0.82,
                "similar_case_agreement": "5/5患者诊断为T3或T4a，显示诊断一致性高",
                "unique_features": ["低分化", "印戒细胞癌"],
                "uncertainty_flags": []
                }
                """
        return prompt

    @staticmethod
    def _generate_fallback_recommendation(similar_cases: list) -> dict:
        """当LLM推理失败时，基于相似病例的统计信息生成兜底推荐。"""
        from collections import Counter

        if not similar_cases:
            return {
                "recommended_t_stage": "未知",
                "recommended_n_stage": "未知",
                "recommended_m_stage": "未知",
                "recommended_p_stage": "未知",
                "confidence": 0.0,
                "reasoning": "无法获取LLM推理结果，且无可用的相似病例数据。",
                "similar_case_agreement": "无数据",
                "unique_features": [],
                "uncertainty_flags": ["LLM推理失败", "结果基于统计兜底"]
            }

        # 基于相似病例的众数进行统计推荐
        t_stages = [c.get('t_stage') for c in similar_cases if c.get('t_stage') is not None]
        n_stages = [c.get('n_stage') for c in similar_cases if c.get('n_stage') is not None]
        m_stages = [c.get('m_stage') for c in similar_cases if c.get('m_stage') is not None]
        p_stages = [c.get('p_stage') for c in similar_cases if c.get('p_stage') is not None]

        def _most_common(values, decode_map):
            if not values:
                return "未知"
            counter = Counter(values)
            most_val = counter.most_common(1)[0][0]
            return _safe_decode(most_val, decode_map)

        rec_t = _most_common(t_stages, T_STAGE_DECODE)
        rec_n = _most_common(n_stages, N_STAGE_DECODE)
        rec_m = _most_common(m_stages, M_STAGE_DECODE)
        rec_p = _most_common(p_stages, PSTAGE_DECODE)

        # 一致性描述
        t_counter = Counter(t_stages)
        if t_stages:
            most_count = t_counter.most_common(1)[0][1]
            agreement_str = f"{most_count}/{len(t_stages)}个相似病例的T分期一致"
        else:
            agreement_str = "无分期数据"

        return {
            "recommended_t_stage": rec_t,
            "recommended_n_stage": rec_n,
            "recommended_m_stage": rec_m,
            "recommended_p_stage": rec_p,
            "confidence": calculate_confidence(similar_cases),
            "reasoning": f"此推荐基于{len(similar_cases)}个最相似历史病例的统计分析（LLM推理不可用时的兜底方案）。",
            "similar_case_agreement": agreement_str,
            "unique_features": [],
            "uncertainty_flags": ["LLM推理失败，结果基于相似病例统计"]
        }
