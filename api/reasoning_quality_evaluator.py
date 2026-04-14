"""
Reasoning Quality Evaluator for RAG System.

This module evaluates the quality of LLM-generated reasoning text
for gastric cancer staging.
"""
import re
from typing import Dict, List, Set, Any
from dataclasses import dataclass


@dataclass
class ReasoningQualityMetrics:
    """推理质量评估结果"""
    concept_coverage: float = 0.0
    has_reasoning: bool = False
    citations_count: int = 0
    text_length: int = 0
    rule_based_score: int = 0
    medical_correctness: int = 0
    logical_coherence: int = 0
    evidence_sufficiency: int = 0
    clarity: int = 0


class ReasoningQualityEvaluator:
    """推理文本质量评估器"""

    # 医学关键词典 - 用于评估推理是否涵盖关键医学特征
    MEDICAL_KEYWORDS = {
        'tumor_location': ['贲门', '胃底', '胃体', '胃角', '胃窦', '幽门', '全胃'],
        't_stage': ['T1', 'T2', 'T3', 'T4', 'T4a', 'T4b',
                   '粘膜层', '黏膜层', '粘膜下层', '黏膜下层',
                   '固有肌层', '肌层', '浆膜层', '浆膜下层',
                   '侵犯', '穿透', '累及'],
        'n_stage': ['N0', 'N1', 'N2', 'N3', '淋巴结', '转移'],
        'm_stage': ['M0', 'M1', '远处转移', '腹膜', '肝转移', '肺转移'],
        'tumor_features': ['低回声', '等回声', '高回声', '混合回声',
                          '边界', '清晰', '模糊', '规则', '不规则',
                          '肿瘤', '长径', '厚径', '大小', '尺寸'],
        'biomarkers': ['CEA', 'CA199', '阳性', '阴性']
    }

    # 推理结构关键词
    REASONING_KEYWORDS = ['因为', '由于', '因此', '所以', '综上', '综上所述',
                         '考虑到', '基于', '根据', '可见', '表明', '提示',
                         '理由', '原因', '证据', '支持', '符合', '不符合',
                         'reason', 'because', 'therefore', 'thus', 'hence',
                         'based on', 'according to', 'evidence', 'support']

    # 病例引用模式
    CASE_CITATION_PATTERNS = [
        r'病例[#\s]?(\d+)',
        r'case[#\s]?(\d+)',
        r'患者[#\s]?(\d+)',
        r'patient[#\s]?(\d+)',
        r'相似病例[#\s]?(\d+)',
        r'similar case[#\s]?(\d+)',
        r'参考[#\s]?(\d+)',
        r'reference[#\s]?(\d+)',
    ]

    def __init__(self):
        pass

    def _extract_medical_concepts(self, text: str) -> Set[str]:
        """从推理文本中提取医学概念"""
        concepts = set()
        text_lower = text.lower()
        for category, keywords in self.MEDICAL_KEYWORDS.items():
            for kw in keywords:
                if kw in text or kw.lower() in text_lower:
                    concepts.add(kw)
        return concepts

    def _compute_concept_coverage(self, reasoning_text: str, query_patient: dict) -> float:
        """
        计算医学概念覆盖率

        比较推理文本中提到的医学概念与患者相关的医学概念
        """
        # 从推理中提取的概念
        reasoning_concepts = self._extract_medical_concepts(reasoning_text)

        # 患者相关的概念（基于患者特征）
        patient_concepts = set()

        # 位置相关
        location = query_patient.get('location', '')
        if location:
            loc_str = str(location)
            for kw in self.MEDICAL_KEYWORDS['tumor_location']:
                if kw in loc_str:
                    patient_concepts.add(kw)

        # 肿瘤大小
        if query_patient.get('tumor_length') or query_patient.get('tumor_thickness'):
            patient_concepts.update(['肿瘤', '长径', '厚径', '大小'])

        # 生物标志物
        if query_patient.get('cea') is not None:
            patient_concepts.add('CEA')
            patient_concepts.add('阳性' if query_patient.get('cea') == 1 else '阴性')
        if query_patient.get('ca199') is not None:
            patient_concepts.add('CA199')
            patient_concepts.add('阳性' if query_patient.get('ca199') == 1 else '阴性')

        # 分期相关概念总是相关的
        patient_concepts.update(['T1', 'T2', 'T3', 'T4', 'N0', 'N1', 'N2', 'N3', 'M0', 'M1'])

        if not patient_concepts:
            return 0.5

        # 计算覆盖率
        covered = len(reasoning_concepts & patient_concepts)
        total = len(patient_concepts)
        return covered / total if total > 0 else 0.0

    def _check_has_reasoning(self, reasoning_text: str) -> bool:
        """检查是否包含推理过程（而不仅仅是结论）"""
        text_lower = reasoning_text.lower()

        # 检查推理关键词
        has_keywords = any(kw in reasoning_text or kw.lower() in text_lower
                          for kw in self.REASONING_KEYWORDS)

        # 检查文本长度（至少要有一定长度的说明）
        has_length = len(reasoning_text) >= 50

        # 检查是否有分期说明
        has_stage_explanation = any(
            stage in reasoning_text for stage in ['T1', 'T2', 'T3', 'T4', 'N0', 'N1', 'N2', 'N3']
        )

        return has_keywords or (has_length and has_stage_explanation)

    def _count_case_citations(self, reasoning_text: str, similar_cases: list) -> int:
        """计算推理中明确引用的相似病例数"""
        cited_indices = set()

        for pattern in self.CASE_CITATION_PATTERNS:
            matches = re.findall(pattern, reasoning_text, re.IGNORECASE)
            for match in matches:
                try:
                    idx = int(match) - 1  # 转换为0-based索引
                    if 0 <= idx < len(similar_cases):
                        cited_indices.add(idx)
                except ValueError:
                    continue

        # 也检查是否有间接引用（通过 patient_id）
        for i, case in enumerate(similar_cases):
            pid = str(case.get('patient_id', ''))
            if pid and pid in reasoning_text:
                cited_indices.add(i)

        return len(cited_indices)

    def _rule_based_scoring(self, reasoning_text: str, query_patient: dict, similar_cases: list) -> int:
        """
        基于规则的质量评分 (0-8分)

        评分维度：
        - 医学正确性 (0-2)
        - 逻辑连贯性 (0-2)
        - 证据充分性 (0-2)
        - 解释清晰度 (0-2)
        """
        score = 0
        text_lower = reasoning_text.lower()

        # 1. 医学正确性 (0-2)
        # 检查是否有明显的医学错误，以及是否包含关键医学术语
        has_stage_terms = any(stage in reasoning_text for stage in ['T1', 'T2', 'T3', 'T4'])
        has_location = any(loc in reasoning_text for loc in self.MEDICAL_KEYWORDS['tumor_location'])
        has_tumor_features = any(feat in reasoning_text for feat in self.MEDICAL_KEYWORDS['tumor_features'])

        medical_score = 0
        if has_stage_terms:
            medical_score += 1
        if has_location or has_tumor_features:
            medical_score += 1
        score += medical_score

        # 2. 逻辑连贯性 (0-2)
        has_reasoning_words = any(kw in reasoning_text or kw.lower() in text_lower
                                  for kw in self.REASONING_KEYWORDS)
        has_structure = len(reasoning_text.split('\n')) >= 2 or len(reasoning_text) >= 100

        logic_score = 0
        if has_reasoning_words:
            logic_score += 1
        if has_structure:
            logic_score += 1
        score += logic_score

        # 3. 证据充分性 (0-2)
        citations = self._count_case_citations(reasoning_text, similar_cases)
        has_evidence = citations > 0 or '病例' in reasoning_text or 'case' in reasoning_text.lower()
        has_detail = len(reasoning_text) >= 150

        evidence_score = 0
        if has_evidence:
            evidence_score += 1
        if citations >= 1 or has_detail:
            evidence_score += 1
        score += evidence_score

        # 4. 解释清晰度 (0-2)
        has_clear_conclusion = 'T' in reasoning_text and 'N' in reasoning_text  # 有明确的分期结论
        is_readable = len(reasoning_text) >= 30 and len(reasoning_text) <= 2000  # 长度适中

        clarity_score = 0
        if has_clear_conclusion:
            clarity_score += 1
        if is_readable:
            clarity_score += 1
        score += clarity_score

        return score

    def _detail_rule_based_scoring(self, reasoning_text: str, query_patient: dict, similar_cases: list) -> Dict[str, int]:
        """详细的规则评分，返回各维度得分"""
        text_lower = reasoning_text.lower()

        # 1. 医学正确性
        has_stage_terms = any(stage in reasoning_text for stage in ['T1', 'T2', 'T3', 'T4'])
        has_location = any(loc in reasoning_text for loc in self.MEDICAL_KEYWORDS['tumor_location'])
        has_tumor_features = any(feat in reasoning_text for feat in self.MEDICAL_KEYWORDS['tumor_features'])
        medical_correctness = (1 if has_stage_terms else 0) + (1 if (has_location or has_tumor_features) else 0)

        # 2. 逻辑连贯性
        has_reasoning_words = any(kw in reasoning_text or kw.lower() in text_lower
                                  for kw in self.REASONING_KEYWORDS)
        has_structure = len(reasoning_text.split('\n')) >= 2 or len(reasoning_text) >= 100
        logical_coherence = (1 if has_reasoning_words else 0) + (1 if has_structure else 0)

        # 3. 证据充分性
        citations = self._count_case_citations(reasoning_text, similar_cases)
        has_evidence = citations > 0 or '病例' in reasoning_text or 'case' in reasoning_text.lower()
        has_detail = len(reasoning_text) >= 150
        evidence_sufficiency = (1 if has_evidence else 0) + (1 if (citations >= 1 or has_detail) else 0)

        # 4. 解释清晰度
        has_clear_conclusion = 'T' in reasoning_text and 'N' in reasoning_text
        is_readable = len(reasoning_text) >= 30 and len(reasoning_text) <= 2000
        clarity = (1 if has_clear_conclusion else 0) + (1 if is_readable else 0)

        return {
            'medical_correctness': medical_correctness,
            'logical_coherence': logical_coherence,
            'evidence_sufficiency': evidence_sufficiency,
            'clarity': clarity
        }

    def evaluate(self, reasoning_text: str, query_patient: dict, similar_cases: list) -> ReasoningQualityMetrics:
        """
        评估推理文本质量

        Args:
            reasoning_text: LLM 返回的推理文本
            query_patient: 查询患者信息
            similar_cases: 检索到的相似病例列表

        Returns:
            ReasoningQualityMetrics: 推理质量评估结果
        """
        if not reasoning_text or not reasoning_text.strip():
            return ReasoningQualityMetrics()

        # 计算各指标
        concept_coverage = self._compute_concept_coverage(reasoning_text, query_patient)
        has_reasoning = self._check_has_reasoning(reasoning_text)
        citations_count = self._count_case_citations(reasoning_text, similar_cases)
        text_length = len(reasoning_text)
        rule_based_score = self._rule_based_scoring(reasoning_text, query_patient, similar_cases)
        detail_scores = self._detail_rule_based_scoring(reasoning_text, query_patient, similar_cases)

        return ReasoningQualityMetrics(
            concept_coverage=concept_coverage,
            has_reasoning=has_reasoning,
            citations_count=citations_count,
            text_length=text_length,
            rule_based_score=rule_based_score,
            medical_correctness=detail_scores['medical_correctness'],
            logical_coherence=detail_scores['logical_coherence'],
            evidence_sufficiency=detail_scores['evidence_sufficiency'],
            clarity=detail_scores['clarity']
        )

    def evaluate_to_dict(self, reasoning_text: str, query_patient: dict, similar_cases: list) -> Dict[str, Any]:
        """评估并返回字典格式"""
        metrics = self.evaluate(reasoning_text, query_patient, similar_cases)
        return {
            'concept_coverage': metrics.concept_coverage,
            'has_reasoning': metrics.has_reasoning,
            'citations_count': metrics.citations_count,
            'text_length': metrics.text_length,
            'rule_based_score': metrics.rule_based_score,
            'medical_correctness': metrics.medical_correctness,
            'logical_coherence': metrics.logical_coherence,
            'evidence_sufficiency': metrics.evidence_sufficiency,
            'clarity': metrics.clarity
        }
