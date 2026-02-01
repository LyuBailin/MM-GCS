import chromadb
import numpy as np
from pathlib import Path
import json
import pandas as pd
from sklearn.preprocessing import StandardScaler

try:
    from api.embeddings import embed_texts, get_embedding_dim, get_embedding_model_name
except ImportError:
    from embeddings import embed_texts, get_embedding_dim, get_embedding_model_name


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
    "Cardia/Fundus": 0, "贲门、胃底": 0,
    "Body": 1, "胃体": 1,
    "Angle/Antrum": 2, "胃角、胃窦": 2,
    "Whole stomach": 3, "Whole Stomach": 3, "全胃": 3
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
    "T1": 1, "T2": 2, "T3": 3, "T4a": 4, "T4b": 5,
    "1": 1, "2": 2, "3": 3, "4": 4, "5": 5
}
N_STAGE_MAP = {
    "N0": 0, "N1": 1, "N2": 2, "N3a": 3, "N3b": 4,
    "0": 0, "1": 1, "2": 2, "3": 3, "4": 4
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
    'sex', 'age', 'tumor_length', 'tumor_thickness',
    'location', 'cea', 'ca199', 'differentiation', 'lauren'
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
    'differentiation': (1, 5),
    'lauren': (0, 4),
}


class PatientVectorDB:
    """患者向量数据库管理"""

    def __init__(self, db_path=None):
        if db_path is None:
            # 使用项目根目录作为参考，确保数据库存在于 项目/data/patient_vectors
            project_root = Path(__file__).parent.parent  # 回到项目根目录
            db_path = str(project_root / "data" / "patient_vectors")
        
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection = self.client.get_or_create_collection(
            name="gastric_patients",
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

        # 派生特征：长径/厚径比
        thickness = float(patient.get('tumor_thickness', 1))
        length = float(patient.get('tumor_length', 0))
        ratio = length / thickness if thickness > 0 else 0.0
        features.append(min(ratio / 10.0, 1.0))

        return np.array(features, dtype=np.float32)

    def _combine_numeric_and_semantic(
        self, 
        numeric_vector: np.ndarray, 
        pathology_text: str
    ) -> tuple:
        """
        将数值向量与语义嵌入拼接
        
        Returns:
            (combined_vector, text_embedding) 其中 combined_vector 是拼接后的向量，
            text_embedding 是文本嵌入原始值（用于元数据存储）
        """
        # 嵌入路径文本
        if pathology_text and pathology_text.strip():
            text_embeddings = embed_texts([pathology_text])
            text_embedding = text_embeddings[0]  # (text_dim,)
        else:
            text_dim = get_embedding_dim()
            text_embedding = np.zeros(text_dim, dtype=np.float32)
        
        # 拼接：numeric_vector + text_embedding
        combined_vector = np.concatenate([numeric_vector, text_embedding], axis=0)
        
        return combined_vector.astype(np.float32), text_embedding.astype(np.float32)

    def add_patient(self, patient_id: str, patient_data: dict):
        """添加单个患者到向量库"""
        numeric_vector = self._normalize_features(patient_data)
        pathology_text = str(patient_data.get('pathology', ''))
        
        # 拼接数值向量与语义嵌入
        combined_vector, text_embedding = self._combine_numeric_and_semantic(
            numeric_vector, pathology_text
        )

        metadata = {
            "sex": int(patient_data.get('sex', 0)),
            "age": int(patient_data.get('age', 0)),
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
            # 新增：嵌入配置信息
            "numeric_dim": len(numeric_vector),
            "text_dim": len(text_embedding),
            "text_embed_model": get_embedding_model_name(),
            "combined_vector_dim": len(combined_vector),
        }

        self.collection.upsert(
            ids=[patient_id],
            embeddings=[combined_vector.tolist()],
            documents=[pathology_text],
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

    def vectorize_query(self, patient_data: dict) -> np.ndarray:
        """将查询患者向量化（供外部调用）"""
        numeric_vector = self._normalize_features(patient_data)
        pathology_text = str(patient_data.get('pathology', ''))
        
        # 拼接数值向量与语义嵌入
        combined_vector, _ = self._combine_numeric_and_semantic(
            numeric_vector, pathology_text
        )
        
        return combined_vector

    def search(self, query_vector: np.ndarray, k: int = 5, exclude_patient_id: str = None):
        """检索相似患者
        
        Args:
            query_vector: 查询向量
            k: 返回的相似患者数
            exclude_patient_id: 要排除的患者ID（如query本人），避免100%相似度
        """
        results = self.collection.query(
            query_embeddings=[query_vector.tolist()],
            n_results=k * 2,  # 取2倍数量，以便过滤后还有足够的结果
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
            
            # cosine distance -> similarity: cos_dist ∈ [0, 2], similarity ∈ [0, 1]
            similarity = 1 - (distance / 2)
            similar_patients.append({
                'patient_id': patient_id,
                'similarity': round(similarity, 4),
                'metadata': metadata,
                'pathology': doc
            })
            
            # 达到k个结果后停止
            if len(similar_patients) >= k:
                break

        return similar_patients[:k]

    def get_patient_count(self):
        """返回数据库中患者总数"""
        return self.collection.count()
