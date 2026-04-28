"""
Module: vector_db.py
Description: Patient vector database management using ChromaDB for similarity search.
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

try:
    import chromadb
except ImportError:  # pragma: no cover
    chromadb = None

# Configure logger
logger = logging.getLogger(__name__)

# 特征权重配置（方案四：动态模态权重重构）
FEATURE_WEIGHTS = {
    "tumor_thickness": 3.0,   # 放大 3 倍
    "tumor_length": 3.0,      # 放大 3 倍
    "age": 0.1,               # 缩减至 0.1
    "sex": 0.1,               # 缩减至 0.1
    "location": 1.0,
    "cea": 1.0,
    "ca199": 1.0,
}


# Excel列名到字段名的映射
COLUMN_MAP = {
    '性别': 'sex',
    '年龄': 'age',
    '长径': 'tumor_length',
    '厚径': 'tumor_thickness',
    '超声位置': 'location',
    'CEA': 'cea',
    'CA199': 'ca199',
    '病理': 'pathology',
    '分化程度': 'differentiation',
    'Lauren': 'lauren',
    'T分期': 't_stage',
    'N分期': 'n_stage',
    'M分期': 'm_stage',
    'pStage': 'p_stage',
}

# 反向映射表：字符串值转数字编码
SEX_MAP = {"Female": 0, "Male": 1, "女": 0, "男": 1}
LOCATION_MAP = {
    # New JSON dataset (clinical_data_2019.json)
    "Cardia/Fundus": 0, "贲门、胃底": 0,
    "Body/Angle": 1, "Body": 1, "胃体": 1,
    "Antrum/Pylorus": 2, "Angle/Antrum": 2, "胃角、胃窦": 2,
    "Multiple Sites": 3, "Whole stomach": 3, "Whole Stomach": 3, "全胃": 3
}
CEA_MAP = {"Negative": 0, "Positive": 1, "阴性": 0, "阳性": 1}
CA199_MAP = {"Negative": 0, "Positive": 1, "阴性": 0, "阳性": 1}
DIFF_MAP = {
    "Well": 1, "Well Differentiated": 1, "高分化": 1,
    "Moderate": 2, "Moderately Differentiated": 2, "中分化": 2,
    "Moderately-low": 3, "Mod-Poorly Differentiated": 3, "中-低分化": 3,
    "Poor": 4, "Poorly Differentiated": 4, "低分化": 4,
    "Undetermined": 5, "不确定": 5
}
LAUREN_MAP = {
    "Intestinal": 1, "肠型": 1, "1": 1,
    "Diffuse": 2, "弥漫型": 2, "2": 2,
    "Mixed": 3, "混合型": 3, "3": 3,
    "Undetermined": 4, "不确定": 4, "4": 4
}
T_STAGE_MAP = {
    # 兼容旧分期（T4a/T4b）并支持简化分期（T0-T4）
    "T0": 0, "T1": 1, "T2": 2, "T3": 3, "T4": 4,
    "T4a": 4, "T4b": 5,
    "0": 0, "1": 1, "2": 2, "3": 3, "4": 4, "5": 5
}
N_STAGE_MAP = {
    # 兼容旧分期（N3a/N3b）并支持简化分期（N0-N4）
    "N0": 0, "N1": 1, "N2": 2, "N3": 3, "N4": 5,
    "N3a": 3, "N3b": 4,
    "0": 0, "1": 1, "2": 2, "3": 3, "4": 4, "5": 5
}
M_STAGE_MAP = {
    "M0": 0, "M1": 1,
    "0": 0, "1": 1
}
PSTAGE_MAP = {
    "I": 1, "II": 2, "III": 3, "IV": 4,
    "1": 1, "2": 2, "3": 3, "4": 4
}

# 用于构建向量的数值特征（不含病理文本和分期标签）
NUMERIC_FEATURES = [
    # IMPORTANT: Do NOT include pathology-derived fields (differentiation/lauren/pathology text)
    # in the embedding to avoid information leakage.
    'sex', 'age', 'tumor_length', 'tumor_thickness',
    'location', 'cea', 'ca199'
]

# 各特征的归一化范围 [min, max]
FEATURE_RANGES = {
    'sex': (0, 1),
    'age': (0, 100),
    'tumor_length': (0, 20),
    'tumor_thickness': (0, 5),
    'location': (0, 3),
    'cea': (0, 1),
    'ca199': (0, 1),
}


class _InMemoryCollection:
    """A tiny Chroma-like collection fallback (dev/tests only)."""

    def __init__(self, *, space: str = "cosine"):
        self._space = space
        self._store: dict[str, tuple[np.ndarray, str, dict]] = {}

    def upsert(self, *, ids, embeddings, documents, metadatas):
        for pid, emb, doc, meta in zip(ids, embeddings, documents, metadatas):
            self._store[str(pid)] = (np.asarray(emb, dtype=np.float32), str(doc or ""), dict(meta or {}))

    def get(self, *, ids, include):
        out = {"ids": [], "documents": [], "metadatas": []}
        for pid in ids:
            pid = str(pid)
            if pid not in self._store:
                continue
            _, doc, meta = self._store[pid]
            out["ids"].append(pid)
            if "documents" in include:
                out["documents"].append(doc)
            if "metadatas" in include:
                out["metadatas"].append(meta)
        return out

    def count(self) -> int:
        return len(self._store)

    def query(self, *, query_embeddings, n_results: int, include):
        q = np.asarray(query_embeddings[0], dtype=np.float32)
        ids = list(self._store.keys())

        def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
            na = float(np.linalg.norm(a))
            nb = float(np.linalg.norm(b))
            if na == 0.0 or nb == 0.0:
                return 1.0
            sim = float(np.dot(a, b) / (na * nb))
            return 1.0 - sim

        scored = []
        for pid in ids:
            emb, doc, meta = self._store[pid]
            if emb.shape != q.shape:
                # Skip mismatched dims (e.g., stale vectors from different schema)
                continue
            dist = cosine_distance(q, emb)
            scored.append((pid, dist, doc, meta))

        scored.sort(key=lambda x: x[1])
        top = scored[: max(0, int(n_results))]

        out = {"ids": [[]], "distances": [[]], "documents": [[]], "metadatas": [[]]}
        for pid, dist, doc, meta in top:
            out["ids"][0].append(pid)
            out["distances"][0].append(float(dist))
            out["documents"][0].append(doc)
            out["metadatas"][0].append(meta)
        return out


class PatientVectorDB:
    """患者向量数据库管理"""

    def __init__(self, db_path=None):
        if db_path is None:
            # 使用项目根目录作为参考，确保数据库存在于 项目/data/patient_vectors
            project_root = Path(__file__).parent.parent  # 回到项目根目录
            db_path = str(project_root / "data" / "patient_vectors")

        # Embedding schema versioning:
        # - 2026-03-21: numeric-only embedding for "vector" dimension retrieval.
        #   Ultrasound report text is no longer part of this embedding (moved to semantic retrieval).
        # Use a new collection name to avoid dimension mismatch with old persisted vectors.
        collection_name = "gastric_patients_numeric_v2"

        if chromadb is None:  # pragma: no cover
            # Minimal offline fallback to keep the system importable/runnable in constrained envs.
            # NOTE: this is non-persistent and intended for dev/tests only.
            self.client = None
            self.collection = _InMemoryCollection(space="cosine")
        else:
            self.client = chromadb.PersistentClient(path=db_path)
            self.collection = self.client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"}
            )
        self.scaler = StandardScaler()
        self._scaler_fitted = False

    @staticmethod
    def _convert_json_patient(raw_patient: dict) -> dict:
        """将嵌套JSON格式转换为内部格式"""
        converted = {}

        # 基本信息
        age = raw_patient.get('age')
        converted['age'] = float(age) if age is not None else 0.0
        sex = raw_patient.get('sex')
        converted['sex'] = SEX_MAP.get(str(sex) if sex is not None else '', 0)

        # 肿瘤大小
        tumor_size = raw_patient.get('tumorSize', {}) or {}
        length = tumor_size.get('length')
        thickness = tumor_size.get('thickness')
        converted['tumor_length'] = float(length) if length is not None else 0.0
        converted['tumor_thickness'] = float(thickness) if thickness is not None else 0.0

        # 位置
        location = raw_patient.get('location')
        location_str = str(location) if location is not None else ''
        converted['location'] = LOCATION_MAP.get(location_str, 0)

        # 生物标志物
        biomarkers = raw_patient.get('biomarkers', {}) or {}
        converted['cea'] = 1 if biomarkers.get('cea_positive', False) else 0
        converted['ca199'] = 1 if biomarkers.get('ca199_positive', False) else 0

        # 超声报告（用于语义嵌入）
        ultrasound_report = raw_patient.get('ultrasoundReport')
        converted['ultrasound_report'] = str(ultrasound_report) if ultrasound_report is not None else ''

        # 病理信息
        pathology = raw_patient.get('pathology', {})
        if isinstance(pathology, dict):
            # 提取病理文本
            pathology_type = pathology.get('type')
            converted['pathology'] = str(pathology_type) if pathology_type is not None else ''
            
            # 分化程度
            diff = pathology.get('differentiation')
            diff_str = str(diff) if diff is not None else ''
            converted['differentiation'] = DIFF_MAP.get(diff_str, 5)
            
            # Lauren分型
            lauren = pathology.get('lauren')
            lauren_str = str(lauren) if lauren is not None else ''
            converted['lauren'] = LAUREN_MAP.get(lauren_str, 4)
            
            # TNM分期
            t = pathology.get('pT')
            t_str = str(t) if t is not None else ''
            converted['t_stage'] = T_STAGE_MAP.get(t_str, 0)
            
            n = pathology.get('pN')
            n_str = str(n) if n is not None else ''
            converted['n_stage'] = N_STAGE_MAP.get(n_str, 0)
            
            m = pathology.get('pM')
            m_str = str(m) if m is not None else ''
            converted['m_stage'] = M_STAGE_MAP.get(m_str, 0)
            
            pstage = pathology.get('pStage')
            pstage_str = str(pstage) if pstage is not None else ''
            converted['p_stage'] = PSTAGE_MAP.get(pstage_str, 0)
        else:
            converted['pathology'] = str(pathology) if pathology is not None else ''
            converted['differentiation'] = 5
            converted['lauren'] = 4
            converted['t_stage'] = 0
            converted['n_stage'] = 0
            converted['m_stage'] = 0
            converted['p_stage'] = 0

        return converted

    def _normalize_features(self, patient: dict) -> np.ndarray:
        """将患者数值特征归一化到 [0, 1]"""
        features = []
        for feat in NUMERIC_FEATURES:
            val = float(patient.get(feat, 0))
            lo, hi = FEATURE_RANGES[feat]
            normalized = (val - lo) / (hi - lo) if hi > lo else 0.0
            features.append(np.clip(normalized, 0.0, 1.0))

        return np.array(features, dtype=np.float32)

    def add_patient(self, patient_id: str, patient_data: dict):
        """添加单个患者到向量库"""
        numeric_vector = self._normalize_features(patient_data)
        ultrasound_report_text = str(patient_data.get('ultrasound_report', '') or '')

        metadata = {
            "sex": int(patient_data.get('sex', 0)),
            "age": int(patient_data.get('age', 0)),
            # Keep pathology-derived fields as metadata only (not part of embedding).
            "differentiation": int(patient_data.get('differentiation', 0)),
            "lauren": int(patient_data.get('lauren', 0)),
            "t_stage": int(patient_data.get('t_stage', 0)),
            "n_stage": int(patient_data.get('n_stage', 0)),
            "m_stage": int(patient_data.get('m_stage', 0)),
            "p_stage": int(patient_data.get('p_stage', 0)),
            "cea": int(patient_data.get('cea', 0)),
            "ca199": int(patient_data.get('ca199', 0)),
            "tumor_length": float(patient_data.get('tumor_length', 0)),
            "tumor_thickness": float(patient_data.get('tumor_thickness', 0)),
            "location": int(patient_data.get('location', 0)),
            "ultrasound_report_present": bool(ultrasound_report_text.strip()),
            # Embedding schema info
            "numeric_dim": len(numeric_vector),
        }

        self.collection.upsert(
            ids=[patient_id],
            embeddings=[numeric_vector.tolist()],
            documents=[ultrasound_report_text],
            metadatas=[metadata]
        )

    def bulk_add_from_excel(self, excel_path: str, id_column: str = None):
        """从Excel文件批量导入患者数据"""
        df = pd.read_excel(excel_path)

        # 重命名列
        rename_map = {k: v for k, v in COLUMN_MAP.items() if k in df.columns}
        df.rename(columns=rename_map, inplace=True)

        added, failed = 0, 0
        for idx, row in df.iterrows():
            try:
                patient_data = row.to_dict()
                # 生成患者ID
                if id_column and id_column in patient_data:
                    pid = str(patient_data[id_column])
                else:
                    pid = f"patient_{idx}"

                self.add_patient(pid, patient_data)
                added += 1
            except Exception as e:
                print(f"Failed row {idx}: {e}")
                failed += 1

        print(f"Imported {added} patients, {failed} failed")
        return added, failed

    def bulk_add_from_json(self, json_path: str):
        """从JSON文件批量导入患者数据"""
        with open(json_path) as f:
            patients = json.load(f)

        added, failed = 0, 0
        for patient_id, raw_patient_data in patients.items():
            try:
                patient_data = self._convert_json_patient(raw_patient_data)
                self.add_patient(patient_id, patient_data)
                added += 1
            except Exception as e:
                print(f"Failed {patient_id}: {e}")
                failed += 1

        print(f"Imported {added} patients, {failed} failed")
        return added, failed

    def vectorize_query(self, patient_data: dict, apply_weights: bool = True) -> np.ndarray:
        """将查询患者向量化（供外部调用）

        Args:
            patient_data: 患者数据字典
            apply_weights: 是否应用特征权重增强（方案四）
        """
        numeric_vector = self._normalize_features(patient_data)

        if apply_weights:
            numeric_vector = self._apply_feature_weights(numeric_vector, patient_data)

        return numeric_vector

    def _apply_feature_weights(self, base_vec: np.ndarray, patient: dict) -> np.ndarray:
        """
        应用特征权重到数值向量（方案四：动态模态权重重构）

        假设 base_vec 的顺序为：
        [sex, age, tumor_length, tumor_thickness, location, cea, ca199]
        """
        vec = base_vec.copy()

        # 对关键特征进行放大
        # tumor_length (索引 2)
        vec[2] = vec[2] * FEATURE_WEIGHTS["tumor_length"]

        # tumor_thickness (索引 3)
        vec[3] = vec[3] * FEATURE_WEIGHTS["tumor_thickness"]

        # age (索引 1) - 缩减
        vec[1] = vec[1] * FEATURE_WEIGHTS["age"]

        # sex (索引 0) - 缩减
        vec[0] = vec[0] * FEATURE_WEIGHTS["sex"]

        logger.info(
            f"[vector_db] Feature weights applied: "
            f"thickness×{FEATURE_WEIGHTS['tumor_thickness']}, "
            f"length×{FEATURE_WEIGHTS['tumor_length']}, "
            f"age×{FEATURE_WEIGHTS['age']}, "
            f"sex×{FEATURE_WEIGHTS['sex']}"
        )

        return vec

    def search_with_metadata_filter(
        self,
        query_vector: np.ndarray,
        *,
        k: int,
        exclude_patient_id: str = None,
        thickness_range: tuple[float, float] = None,
        length_range: tuple[float, float] = None,
    ):
        """
        带元数据预过滤的向量检索（方案一：硬性规则预过滤）

        Args:
            query_vector: 查询向量
            k: 最终返回的相似患者数
            exclude_patient_id: 要排除的患者ID
            thickness_range: (min_thickness, max_thickness) 厚度过滤范围
            length_range: (min_length, max_length) 长度过滤范围
        """
        # 首先获取更多候选（扩大4倍以便过滤）
        candidates = self.search(
            query_vector,
            k=k,
            exclude_patient_id=exclude_patient_id,
            search_k=k * 4
        )

        print(f"Retrieved {len(candidates)} candidates before metadata filtering")
        print(f"{k} candidates requested, thickness_range={thickness_range}, length_range={length_range}")

        # 如果没有过滤条件，直接返回
        if thickness_range is None and length_range is None:
            return candidates

        # 应用硬性规则过滤
        filtered = []
        for cand in candidates:
            meta = cand.get("metadata", {})
            cand_thickness = float(meta.get("tumor_thickness", 0.0) or 0.0)
            cand_length = float(meta.get("tumor_length", 0.0) or 0.0)

            # 厚度硬性过滤
            if thickness_range:
                min_t, max_t = thickness_range
                if not (min_t <= cand_thickness <= max_t):
                    continue

            # 长度硬性过滤
            if length_range:
                min_l, max_l = length_range
                if not (min_l <= cand_length <= max_l):
                    continue

            filtered.append(cand)
            if len(filtered) >= k:
                break

        logger.info(
            f"[vector_db] Metadata filter applied: {len(candidates)} -> {len(filtered)} candidates "
            f"(thickness_range={thickness_range}, length_range={length_range})"
        )

        # 如果过滤后结果不足，回退到不过滤（补充一些结果）
        if len(filtered) < k:
            logger.warning(
                f"[vector_db] Only {len(filtered)} candidates after filtering, "
                f"falling back to unfiltered for remaining {k - len(filtered)}"
            )
            existing_ids = {c["patient_id"] for c in filtered}
            for cand in candidates:
                if cand["patient_id"] not in existing_ids:
                    filtered.append(cand)
                    if len(filtered) >= k:
                        break

        return filtered[:k]

    def get_by_ids(self, patient_ids: list[str]) -> dict[str, dict]:
        """Batch fetch metadata + ultrasound_report by patient ids.

        Returns:
            {patient_id: {"metadata": dict, "ultrasound_report": str}}
        """
        if not patient_ids:
            return {}

        # Chroma's get returns aligned arrays; our in-memory fallback does too.
        result = self.collection.get(ids=[str(i) for i in patient_ids], include=["documents", "metadatas"])
        out: dict[str, dict] = {}
        ids = result.get("ids", []) or []
        docs = result.get("documents", []) or []
        metas = result.get("metadatas", []) or []
        for pid, doc, meta in zip(ids, docs, metas):
            out[str(pid)] = {"metadata": meta or {}, "ultrasound_report": str(doc or "")}
        return out

    def search(
        self,
        query_vector: np.ndarray,
        k: int = 5,
        exclude_patient_id: str = None,
        search_k: int = None,
        distance_threshold: float = None,
    ):
        """检索相似患者并提供可配置选项

        Args:
            query_vector: 查询向量
            k: 最终返回的相似患者数（排除过滤后）
            exclude_patient_id: 要排除的患者ID（如query本人），避免100%相似度
            search_k: 在向量数据库中检索的候选数量，如果未指定将使用 k * 2
            distance_threshold: 仅返回距离小于该阈值的条目（0-2 范围内的余弦距离），
                有助于移除过于不相似的结果。
        """
        # 决定 n_results 参数
        if search_k is None:
            n_results = k * 2
        else:
            n_results = search_k

        results = self.collection.query(
            query_embeddings=[query_vector.tolist()],
            n_results=n_results,
            include=["distances", "documents", "metadatas"]
        )

        similar_patients = []
        for patient_id, distance, doc, metadata in zip(
            results['ids'][0],
            results['distances'][0],
            results['documents'][0],
            results['metadatas'][0]
        ):
            # 过滤掉query本人
            if exclude_patient_id and patient_id == exclude_patient_id:
                continue

            # 如果指定了阈值，则跳过距离较大的项
            if distance_threshold is not None and distance > distance_threshold:
                continue

            # cosine distance -> similarity: cos_dist ∈ [0, 2], similarity ∈ [0, 1]
            similarity = 1 - (distance / 2)
            similar_patients.append({
                'patient_id': patient_id,
                'similarity': round(similarity, 4),
                'metadata': metadata,
                'ultrasound_report': doc
            })

            # # 达到 k 个结果后停止
            # if len(similar_patients) >= k:
            #     break

        return similar_patients

    def get_patient_count(self):
        """返回数据库中患者总数"""
        return self.collection.count()

    # --------- new utility for retrieval metrics ------------
    def evaluate_retrieval(self, query_vector: np.ndarray, ground_truth_ids: list, k: int = 5) -> dict:
        """简单的检索质量评估，返回 recall@k。

        该方法不会修改数据库，只会对当前索引执行一次搜索并
        将结果 ID 与 ground_truth_ids 进行比较。
        """
        if not ground_truth_ids:
            return {"recall@k": 0.0}

        results = self.search(query_vector, k=k)
        predicted = [r['patient_id'] for r in results]
        recall = len(set(predicted) & set(ground_truth_ids)) / len(ground_truth_ids)
        return {"recall@k": recall}
