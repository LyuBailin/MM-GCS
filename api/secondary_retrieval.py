"""
Module: secondary_retrieval.py
Description: Diversity-aware secondary retrieval tool for similar case retrieval.
"""

from typing import Dict, List, Optional

import numpy as np

try:
    from api.similarity_retrieval import MultiModalSimilarityRetriever
    from api.utils import cosine_distance
    from api.vector_db import PatientVectorDB
except ImportError:
    from similarity_retrieval import MultiModalSimilarityRetriever
    from utils import cosine_distance
    from vector_db import PatientVectorDB

class SecondaryRetrievalTool:
    """相似病例二次检索工具"""
    
    def __init__(
        self,
        *,
        similarity_retriever: Optional[MultiModalSimilarityRetriever] = None,
        vector_db: Optional[PatientVectorDB] = None,
    ):
        # Prefer reusing an existing retriever/DB instance to avoid multiple Chroma clients
        # opening the same persistence path (can cause locks/perf issues).
        if similarity_retriever is not None:
            self.similarity_retriever = similarity_retriever
            self.vector_db = similarity_retriever.vector_db
        else:
            self.vector_db = vector_db or PatientVectorDB()
            self.similarity_retriever = MultiModalSimilarityRetriever(vector_db=self.vector_db)
    
    def secondary_retrieval(
        self,
        query_patient: Dict,
        initial_cases: List[Dict],
        k: int = 5,
        diversity_alpha: float = 0.2,
        focus_on_staging: bool = True
    ) -> List[Dict]:
        """
        执行相似病例二次检索
        
        Args:
            query_patient: 查询患者数据
            initial_cases: 初始检索的相似病例
            k: 最终返回的病例数量
            diversity_alpha: 多样性参数（0-1），值越大多样性越高
            focus_on_staging: 是否重点关注分期相似的病例
            
        Returns:
            增强后的相似病例列表
        """
        # 1. 向量化查询患者
        query_vector = self.vector_db.vectorize_query(query_patient)
        
        # 2. 提取初始病例的分期信息作为参考
        staging_preferences = self._extract_staging_preferences(initial_cases)
        
        # 3. 执行二次检索
        # 使用更大的候选集以确保覆盖更多相关病例
        candidate_patients = self.similarity_retriever.search(
            query_patient=query_patient,
            k=k * 3,  # 扩大检索范围
            exclude_patient_id=query_patient.get('patient_id'),
            per_dim_k=max(50, k * 3),
            distance_threshold=None,
        )
        
        # 4. 如果重点关注分期，对候选病例进行分期相关性排序
        if focus_on_staging and staging_preferences:
            candidate_patients = self._rerank_by_staging_similarity(
                candidate_patients, staging_preferences
            )
        
        # 5. 应用多样性过滤
        final_patients = self._ensure_diversity(
            candidate_patients, query_vector, k, alpha=diversity_alpha
        )
        
        # 6. 转换为与初始病例相同的格式
        similar_cases = []
        for p in final_patients:
            case = p['metadata'].copy()
            case['patient_id'] = p['patient_id']
            case['similarity'] = p['similarity']
            case['ultrasound_report'] = p.get('ultrasound_report', '')
            similar_cases.append(case)
        
        return similar_cases
    
    def _extract_staging_preferences(self, initial_cases: List[Dict]) -> Dict:
        """
        从初始病例中提取分期偏好
        
        Args:
            initial_cases: 初始检索的相似病例
            
        Returns:
            分期偏好字典
        """
        staging_preferences = {}
        
        # 统计初始病例的分期分布
        t_stages = []
        n_stages = []
        m_stages = []
        
        for case in initial_cases:
            if case.get('t_stage') is not None:
                t_stages.append(case['t_stage'])
            if case.get('n_stage') is not None:
                n_stages.append(case['n_stage'])
            if case.get('m_stage') is not None:
                m_stages.append(case['m_stage'])
        
        # 计算每个分期的频率
        if t_stages:
            staging_preferences['t_stage'] = self._get_most_common(t_stages)
        if n_stages:
            staging_preferences['n_stage'] = self._get_most_common(n_stages)
        if m_stages:
            staging_preferences['m_stage'] = self._get_most_common(m_stages)
        
        return staging_preferences
    
    def _get_most_common(self, values: List) -> int:
        """
        获取列表中最常见的值
        
        Args:
            values: 值列表
            
        Returns:
            最常见的值
        """
        from collections import Counter
        counter = Counter(values)
        return counter.most_common(1)[0][0]
    
    def _rerank_by_staging_similarity(
        self, candidates: List[Dict], staging_preferences: Dict
    ) -> List[Dict]:
        """
        根据分期相似性对候选病例重排
        
        Args:
            candidates: 候选病例列表
            staging_preferences: 分期偏好
            
        Returns:
            重排后的候选病例列表
        """
        for candidate in candidates:
            metadata = candidate.get('metadata', {})
            staging_score = 0
            
            # 计算分期匹配分数
            if 't_stage' in staging_preferences and metadata.get('t_stage') == staging_preferences['t_stage']:
                staging_score += 0.4
            if 'n_stage' in staging_preferences and metadata.get('n_stage') == staging_preferences['n_stage']:
                staging_score += 0.3
            if 'm_stage' in staging_preferences and metadata.get('m_stage') == staging_preferences['m_stage']:
                staging_score += 0.3
            
            # 融合分期分数与原始相似度
            candidate['staging_score'] = staging_score
            candidate['hybrid_score'] = 0.7 * candidate['similarity'] + 0.3 * staging_score
        
        # 按混合分数排序
        return sorted(candidates, key=lambda x: x['hybrid_score'], reverse=True)
    
    def _ensure_diversity(
        self, candidates: List[Dict], query_vector: np.ndarray, k: int, alpha: float = 0.3
    ) -> List[Dict]:
        """
        MMR多样性过滤
        
        Args:
            candidates: 候选列表
            query_vector: 查询向量
            k: 目标数量
            alpha: 多样性参数
            
        Returns:
            多样性过滤后的候选列表
        """
        if len(candidates) <= k:
            return candidates
        
        # 为每个候选生成向量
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
                    'final_score',
                    candidates[idx].get('hybrid_score', candidates[idx]['similarity']),
                )
                # 与已选集合的最大相似度（惩罚冗余）
                max_sim = max(
                    1 - cosine_distance(candidate_vectors[idx], candidate_vectors[s])
                    for s in selected_indices
                )
                mmr = (1 - alpha) * relevance - alpha * max_sim
                if mmr > best_mmr:
                    best_mmr = mmr
                    best_idx = idx
            
            if best_idx is not None:
                selected_indices.append(best_idx)
                remaining.remove(best_idx)
        
        return [candidates[i] for i in selected_indices]
    
    def enhance_similar_cases(
        self,
        query_patient: Dict,
        initial_cases: List[Dict],
        confidence_threshold: float = 0.7
    ) -> List[Dict]:
        """
        增强相似病例列表
        
        Args:
            query_patient: 查询患者数据
            initial_cases: 初始检索的相似病例
            confidence_threshold: 置信度阈值
            
        Returns:
            增强后的相似病例列表
        """
        # 执行二次检索
        secondary_cases = self.secondary_retrieval(
            query_patient, initial_cases, k=len(initial_cases)
        )
        
        # 合并初始病例和二次检索结果，去重
        merged_cases = self._merge_and_deduplicate(initial_cases, secondary_cases)
        
        # 按相似度排序并返回前k个
        merged_cases.sort(key=lambda x: x.get('similarity', 0), reverse=True)
        
        return merged_cases[:len(initial_cases)]
    
    def _merge_and_deduplicate(self, list1: List[Dict], list2: List[Dict]) -> List[Dict]:
        """
        合并两个病例列表并去重
        
        Args:
            list1: 第一个病例列表
            list2: 第二个病例列表
            
        Returns:
            合并去重后的病例列表
        """
        seen_ids = set()
        merged = []
        
        # 先添加list1的病例
        for case in list1:
            patient_id = case.get('patient_id')
            if patient_id not in seen_ids:
                seen_ids.add(patient_id)
                merged.append(case)
        
        # 再添加list2中不在list1的病例
        for case in list2:
            patient_id = case.get('patient_id')
            if patient_id not in seen_ids:
                seen_ids.add(patient_id)
                merged.append(case)
        
        return merged
