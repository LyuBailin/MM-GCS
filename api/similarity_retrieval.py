"""
Module: similarity_retrieval.py
Description: Multi-modal similarity retrieval with semantic, texture, morphology, and physical dimensions.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from dataclasses import dataclass
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# Add parent directory to Python path to import scripts module
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    import chromadb
except ImportError:  # pragma: no cover
    chromadb = None

try:
    from api.embeddings import embed_texts, get_embedding_dim, get_embedding_model_name
    from api.vector_db import PatientVectorDB
except ImportError:  # pragma: no cover
    from embeddings import embed_texts, get_embedding_dim, get_embedding_model_name
    from vector_db import PatientVectorDB

# Configure logger (align with other api modules writing to app.log)
_handler = RotatingFileHandler("app.log", maxBytes=10 * 1024 * 1024, backupCount=5)
_formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
_handler.setFormatter(_formatter)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not any(isinstance(h, RotatingFileHandler) and getattr(h, "baseFilename", "").endswith("app.log") for h in logger.handlers):
    logger.addHandler(_handler)

# =========================
# In-memory fallback storage
# =========================


class _InMemoryCollection:
    def __init__(self, *, space: str):
        self._space = str(space)
        self._store: dict[str, np.ndarray] = {}

    def upsert(self, *, ids, embeddings, documents=None, metadatas=None):
        for pid, emb in zip(ids, embeddings):
            self._store[str(pid)] = np.asarray(emb, dtype=np.float32)

    def get(self, *, ids, include):
        out = {"ids": [], "embeddings": []}
        for pid in ids:
            pid = str(pid)
            if pid not in self._store:
                continue
            out["ids"].append(pid)
            if "embeddings" in include:
                out["embeddings"].append(self._store[pid].tolist())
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

        def l2_distance(a: np.ndarray, b: np.ndarray) -> float:
            return float(np.linalg.norm(a - b))

        scored = []
        for pid in ids:
            emb = self._store[pid]
            if emb.shape != q.shape:
                continue
            if self._space == "l2":
                dist = l2_distance(q, emb)
            else:
                dist = cosine_distance(q, emb)
            scored.append((pid, dist))
        scored.sort(key=lambda x: x[1])

        top = scored[: max(0, int(n_results))]
        out = {"ids": [[]], "distances": [[]]}
        for pid, dist in top:
            out["ids"][0].append(pid)
            out["distances"][0].append(float(dist))
        return out


# =========================
# Semantic report extraction
# =========================


def _semantic_vector_from_report(report_text: str) -> np.ndarray:
    """直接将整份报告嵌入为单个 384 维向量。"""
    text = str(report_text or "").strip()
    if not text:
        # 空报告返回零向量
        return np.zeros((get_embedding_dim(),), dtype=np.float32)
    embs = embed_texts([text])  # (1, 384)
    return embs[0].astype(np.float32)


class SemanticVectorDB:
    """Semantic dimension DB for ultrasoundReport (single report embedding)."""


    def __init__(self, db_path: Optional[str] = None):
        if db_path is None:
            project_root = Path(__file__).parent.parent
            db_path = str(project_root / "data" / "patient_feature_dbs")

        model = get_embedding_model_name()
        dim = get_embedding_dim()
        collection_name = f"gastric_patients_semantic_{model}_d{dim}_v1"

        if chromadb is None:  # pragma: no cover
            self.client = None
            self.collection = _InMemoryCollection(space="cosine")
        else:
            self.client = chromadb.PersistentClient(path=db_path)
            self.collection = self.client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )

    @staticmethod
    def vectorize_report(report_text: str) -> np.ndarray:
        return _semantic_vector_from_report(report_text)

    def add_patient(self, patient_id: str, report_text: str):
        vec = self.vectorize_report(report_text)
        self.collection.upsert(
            ids=[str(patient_id)],
            embeddings=[vec.tolist()],
            documents=[str(report_text or "")],
            metadatas=[{"has_report": bool(str(report_text or "").strip())}],
        )

    def bulk_add_from_json(self, json_path: str) -> Tuple[int, int]:
        with open(json_path, "r", encoding="utf-8") as f:
            patients = json.load(f)
        added, failed = 0, 0
        for patient_id, raw in patients.items():
            try:
                report = raw.get("ultrasoundReport") if isinstance(raw, dict) else ""
                self.add_patient(patient_id, str(report or ""))
                added += 1
            except Exception:
                failed += 1
        return added, failed

    def count(self) -> int:
        return int(self.collection.count())

    def get_vector(self, patient_id: str) -> Optional[np.ndarray]:
        """Fetch stored semantic vector by patient id (if present)."""
        try:
            res = self.collection.get(ids=[str(patient_id)], include=["embeddings"])
            ids = res.get("ids", []) or []
            embs = res.get("embeddings", []) or []
            if not ids or not embs:
                return None
            return np.asarray(embs[0], dtype=np.float32)
        except Exception:
            return None

    def search(self, query_vec: np.ndarray, *, k: int, exclude_patient_id: Optional[str] = None) -> List[dict]:
        if k <= 0:
            return []
        results = self.collection.query(
            query_embeddings=[query_vec.tolist()],
            n_results=int(k) * 2,
            include=["distances"],
        )
        out: List[dict] = []
        for pid, dist in zip(results["ids"][0], results["distances"][0]):
            if exclude_patient_id and str(pid) == str(exclude_patient_id):
                continue
            sim = 1.0 - (float(dist) / 2.0)  # cosine dist in [0,2]
            out.append({"patient_id": str(pid), "similarity": float(max(0.0, min(1.0, sim))), "distance": float(dist)})
            if len(out) >= int(k):
                break
        return out


# =========================
# Image features (texture / morphology / physical)
# =========================


def _project_root() -> Path:
    return Path(__file__).parent.parent


DATASET_DIRS = [
    _project_root() / "Gastric_Cancer_Dataset_Cropped",
    _project_root() / "Gastric_Cancer_Dataset_2024_Cropped",
    _project_root() / "Gastric_Cancer_Dataset_2024_nac",
    _project_root() / "Gastric_Cancer_Dataset_2019_nac",
    _project_root() / "2019年直接手术" / "Cropped",
]

STUDENT_2019_ROOT = _project_root() / "student_package_2019"
STUDENT_2019_IMAGES = STUDENT_2019_ROOT / "original_images"
STUDENT_2019_ANN = STUDENT_2019_ROOT / "annotations"


def _extract_student2019_patient_id(filename: str) -> Optional[str]:
    # "GC2019-280_05.jpg" -> "280"
    import re

    m = re.search(r"GC\d{4}-(\d+)", str(filename or ""), flags=re.IGNORECASE)
    if not m:
        return None
    try:
        return str(int(m.group(1)))
    except Exception:
        return m.group(1)


def find_student2019_images(patient_id: str) -> List[Path]:
    """Find 2019 student-package images for a patient_id (supports leading zeros in filenames)."""
    pid = str(patient_id or "").strip()
    if not pid:
        return []
    padded3 = pid.zfill(3) if pid.isdigit() and len(pid) <= 3 else pid
    found: List[Path] = []
    if not STUDENT_2019_IMAGES.exists():
        return found
    for stage_dir in STUDENT_2019_IMAGES.glob("*"):
        if not stage_dir.is_dir():
            continue
        for pat in (f"GC2019-{padded3}_*.jpg", f"GC2019-{pid}_*.jpg"):
            found.extend(stage_dir.glob(pat))
    uniq: Dict[str, Path] = {}
    for p in found:
        uniq[str(p)] = p
    return sorted(uniq.values())


def find_student2019_annotation(img_path: Path) -> Optional[Path]:
    if not img_path:
        return None
    try:
        stage = img_path.parent.name
        ann = STUDENT_2019_ANN / stage / f"{img_path.stem}.json"
        return ann if ann.exists() else None
    except Exception:
        return None


def find_patient_images(patient_id: str) -> List[Path]:
    found: List[Path] = []
    seen = set()
    pattern = f"*{patient_id}*.jpg"
    for dataset_dir in DATASET_DIRS:
        images_dir = dataset_dir / "images"
        if not images_dir.exists():
            continue
        for img_path in images_dir.glob(pattern):
            if img_path.name in seen:
                continue
            found.append(img_path)
            seen.add(img_path.name)
    return sorted(found)


def find_annotation_path(image_path: Path) -> Optional[Path]:
    try:
        dataset_root = image_path.parent.parent
        json_path = dataset_root / "annotations" / f"{image_path.stem}.json"
        if json_path.exists():
            return json_path
    except Exception:
        return None
    return None


def _normalize01(x: float, lo: float, hi: float) -> float:
    if hi <= lo:
        return 0.0
    return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))


def _roi_pixels(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    roi = gray[mask > 0]
    return roi.astype(np.float32) if roi.size else roi.astype(np.float32)


def _glcm_features(gray_q: np.ndarray, mask: np.ndarray, *, levels: int = 16) -> Tuple[float, float, float]:
    """计算灰度共生矩阵特征
    
    特征说明：
    - contrast: 对比度，范围 [0, (levels-1)^2]
    - corr: 相关性，范围 [-1, 1]，已使用 np.clip 限制在 [-1, 1] 范围内
    - energy: 能量，范围 [0, 1]
    
    参数：
    - gray_q: 量化后的灰度图像
    - mask: 感兴趣区域掩码
    - levels: 灰度级别数
    
    返回：
    - (contrast, corr, energy) 元组
    """
    h, w = gray_q.shape
    m = mask > 0
    glcm = np.zeros((levels, levels), dtype=np.float64)

    offsets = [(0, 1), (1, 0), (1, 1), (-1, 1)]
    for dy, dx in offsets:
        y0 = max(0, dy)
        y1 = h + min(0, dy)
        x0 = max(0, dx)
        x1 = w + min(0, dx)
        a = gray_q[y0:y1, x0:x1]
        b = gray_q[y0 - dy : y1 - dy, x0 - dx : x1 - dx]
        ma = m[y0:y1, x0:x1]
        mb = m[y0 - dy : y1 - dy, x0 - dx : x1 - dx]
        valid = ma & mb
        if not np.any(valid):
            continue
        ai = a[valid].astype(np.int64)
        bi = b[valid].astype(np.int64)
        np.add.at(glcm, (ai, bi), 1.0)

    s = glcm.sum()
    if s <= 0:
        return 0.0, 0.0, 0.0
    p = glcm / s

    i = np.arange(levels, dtype=np.float64).reshape(-1, 1)
    j = np.arange(levels, dtype=np.float64).reshape(1, -1)
    mu_i = float((p * i).sum())
    mu_j = float((p * j).sum())
    si = float(np.sqrt((p * (i - mu_i) ** 2).sum()))
    sj = float(np.sqrt((p * (j - mu_j) ** 2).sum()))

    contrast = float((p * (i - j) ** 2).sum())
    energy = float((p**2).sum())
    if si <= 1e-12 or sj <= 1e-12:
        corr = 0.0
    else:
        corr = float((p * (i - mu_i) * (j - mu_j)).sum() / (si * sj))
        corr = float(np.clip(corr, -1.0, 1.0))

    return contrast, corr, energy


def _texture_vector(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """提取纹理特征向量
    
    特征说明：
    - mean: 像素均值，范围 [0, 255]，归一化到 [0, 1]
    - var: 像素方差，范围 [0, 255^2]，归一化到 [0, 1]
    - entropy: 熵，范围 [0, 8]，归一化到 [0, 1]
    - contrast: 对比度，范围 [0, (levels-1)^2]，归一化到 [0, 1]
    - corr: 相关性，范围 [-1, 1]，归一化到 [0, 1]（使用 (corr + 1.0) / 2.0 转换）
    - energy: 能量，范围 [0, 1]，归一化到 [0, 1]
    """
    roi = _roi_pixels(gray, mask)
    if roi.size == 0:
        return np.zeros((6,), dtype=np.float32)

    mean = float(roi.mean())
    var = float(roi.var())

    hist, _ = np.histogram(roi, bins=256, range=(0, 255))
    p = hist.astype(np.float64)
    p = p / max(1.0, float(p.sum()))
    entropy = float(-(p[p > 0] * np.log2(p[p > 0])).sum())

    levels = 16
    gray_q = np.floor(gray.astype(np.float32) / (256.0 / levels)).astype(np.int32)
    gray_q = np.clip(gray_q, 0, levels - 1)
    contrast, corr, energy = _glcm_features(gray_q, mask, levels=levels)

    # Normalize into [0, 1]
    mean_n = _normalize01(mean, 0.0, 255.0)
    var_n = _normalize01(var, 0.0, 255.0 * 255.0)
    ent_n = _normalize01(entropy, 0.0, 8.0)
    contrast_n = _normalize01(contrast, 0.0, float((levels - 1) ** 2))
    corr_n = _normalize01(corr, -1.0, 1.0)
    energy_n = _normalize01(energy, 0.0, 1.0)

    return np.asarray([mean_n, var_n, ent_n, contrast_n, corr_n, energy_n], dtype=np.float32)


def _contour_from_mask(mask: np.ndarray) -> Optional[np.ndarray]:
    import cv2

    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea).squeeze()
    if cnt.ndim == 1:
        cnt = cnt.reshape(-1, 2)
    return cnt.astype(np.float32)


def _morphology_vector(mask: np.ndarray) -> np.ndarray:
    """提取形态特征向量
    
    特征说明：
    - aspect_ratio: 宽高比，范围 [0, 5]，归一化到 [0, 1]
    - circularity: 圆形度，范围 [0, 1]，归一化到 [0, 1]
    - irregularity: 不规则度，范围 [1, 3]，归一化到 [0, 1]
    - solidity: 坚实度，范围 [0, 1]，归一化到 [0, 1]
    - size_norm: 尺寸归一化值，范围 [0, 1]，归一化到 [0, 1]
    """
    import cv2

    cnt = _contour_from_mask(mask)
    if cnt is None or len(cnt) < 3:
        return np.zeros((5,), dtype=np.float32)

    area = float(cv2.contourArea(cnt.astype(np.int32)))
    perim = float(cv2.arcLength(cnt.astype(np.int32), True))
    circularity = (4.0 * np.pi * area / (perim * perim)) if perim > 1e-6 else 0.0

    x, y, w, h = cv2.boundingRect(cnt.astype(np.int32))
    aspect_ratio = float(w / h) if h > 0 else 1.0

    hull = cv2.convexHull(cnt.astype(np.int32))
    hull_area = float(cv2.contourArea(hull))
    hull_perim = float(cv2.arcLength(hull, True))
    solidity = float(area / hull_area) if hull_area > 1e-6 else 0.0
    irregularity = float(perim / hull_perim) if hull_perim > 1e-6 else 1.0

    # scale-invariant size proxy (0..1)
    H, W = mask.shape[:2]
    size_norm = float(np.sqrt(max(area, 0.0)) / max(1.0, float(max(H, W))))

    # Normalize
    ar_n = _normalize01(aspect_ratio, 0.0, 5.0)
    circ_n = _normalize01(circularity, 0.0, 1.0)
    irr_n = _normalize01(irregularity, 1.0, 3.0)
    sol_n = _normalize01(solidity, 0.0, 1.0)
    size_n = _normalize01(size_norm, 0.0, 1.0)

    return np.asarray([ar_n, circ_n, irr_n, sol_n, size_n], dtype=np.float32)


def _physical_vector(gray: np.ndarray, mask: np.ndarray, *, tumor_length: float = 0.0, tumor_thickness: float = 0.0) -> np.ndarray:
    """提取物理特征向量
    
    特征说明：
    - echo_n: 回声类别，范围 [0, 2]，归一化到 [0, 1]
    - diff: 内外均值差，范围 [0, 1]，归一化到 [0, 1]
    - inside_mean: 内部均值，范围 [0, 1]，归一化到 [0, 1]
    - length_n: 肿瘤长度，范围 [0, 20]，归一化到 [0, 1]
    - thick_n: 肿瘤厚度，范围 [0, 5]，归一化到 [0, 1]
    """
    import cv2

    roi = _roi_pixels(gray, mask)
    if roi.size == 0:
        return np.zeros((5,), dtype=np.float32)

    inside_mean = float(roi.mean()) / 255.0

    # outside band: dilate - mask
    kernel = np.ones((15, 15), dtype=np.uint8)
    dil = cv2.dilate(mask.astype(np.uint8), kernel, iterations=1)
    band = (dil > 0) & ~(mask > 0)
    outside = gray[band].astype(np.float32)
    outside_mean = float(outside.mean()) / 255.0 if outside.size else inside_mean

    diff = float(abs(outside_mean - inside_mean))

    # Echo category: low/iso/high relative to surrounding tissue
    if inside_mean < outside_mean - 0.05:
        echo_cat = 0.0
    elif inside_mean > outside_mean + 0.05:
        echo_cat = 2.0
    else:
        echo_cat = 1.0
    echo_n = _normalize01(echo_cat, 0.0, 2.0)

    length_n = _normalize01(float(tumor_length or 0.0), 0.0, 20.0)
    thick_n = _normalize01(float(tumor_thickness or 0.0), 0.0, 5.0)

    return np.asarray(
        [echo_n, _normalize01(diff, 0.0, 1.0), _normalize01(inside_mean, 0.0, 1.0), length_n, thick_n],
        dtype=np.float32,
    )


class _ImageFeatureExtractor:
    def __init__(self):
        import cv2
        from scripts.explainable_features_v4 import ExplainableFeatureExtractorV4

        self._cv2 = cv2
        self._ann = ExplainableFeatureExtractorV4(tolerance_pixels=8, track_offset=5, window_size=11, pixel_spacing=0.1, multi_scale=True, scales=[3, 5, 7])

    def _load_mask(self, img_path: Path) -> Optional[np.ndarray]:
        ann_path = find_annotation_path(img_path)
        if not ann_path:
            return None
        try:
            points, (h, w) = self._ann.load_annotation(str(ann_path))
            mask = self._ann.create_mask_from_points(points, (h, w))
            return mask
        except Exception:
            return None

    def iter_image_features(self, patient_id: str, *, tumor_length: float = 0.0, tumor_thickness: float = 0.0):
        # Prefer the 2019 student package when present (requested cohort).
        for img_path in find_student2019_images(patient_id):
            img = self._cv2.imread(str(img_path))
            if img is None:
                continue
            gray = self._cv2.cvtColor(img, self._cv2.COLOR_BGR2GRAY)
            ann_path = find_student2019_annotation(img_path)
            if not ann_path:
                continue
            try:
                points, (h, w) = self._ann.load_annotation(str(ann_path))
                mask = self._ann.create_mask_from_points(points, (h, w))
            except Exception:
                continue
            if mask is None or mask.shape != gray.shape:
                continue
            yield gray, mask, img_path.name, tumor_length, tumor_thickness

        for img_path in find_patient_images(patient_id):
            img = self._cv2.imread(str(img_path))
            if img is None:
                continue
            gray = self._cv2.cvtColor(img, self._cv2.COLOR_BGR2GRAY)
            mask = self._load_mask(img_path)
            if mask is None or mask.shape != gray.shape:
                continue
            yield gray, mask, img_path.name, tumor_length, tumor_thickness


class _NullImageFeatureExtractor:
    def iter_image_features(self, patient_id: str, *, tumor_length: float = 0.0, tumor_thickness: float = 0.0):
        if False:  # pragma: no cover
            yield patient_id, tumor_length, tumor_thickness  # never reached


class _BaseFeatureDB:
    def __init__(self, *, space: str, collection_name: str, db_path: Optional[str] = None):
        if db_path is None:
            project_root = Path(__file__).parent.parent
            db_path = str(project_root / "data" / "patient_feature_dbs")

        if chromadb is None:  # pragma: no cover
            self.client = None
            self.collection = _InMemoryCollection(space=space)
        else:
            self.client = chromadb.PersistentClient(path=db_path)
            self.collection = self.client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": str(space)},
            )

        self.space = str(space)

    def count(self) -> int:
        return int(self.collection.count())

    def upsert_vector(self, patient_id: str, vec: np.ndarray):
        self.collection.upsert(ids=[str(patient_id)], embeddings=[vec.astype(np.float32).tolist()], documents=[""], metadatas=[{"patient_id": str(patient_id)}])

    def get_vector(self, patient_id: str) -> Optional[np.ndarray]:
        """Fetch stored feature vector by patient id (if present)."""
        try:
            res = self.collection.get(ids=[str(patient_id)], include=["embeddings"])
            ids = res.get("ids", []) or []
            embs = res.get("embeddings", []) or []
            if not ids or not embs:
                return None
            return np.asarray(embs[0], dtype=np.float32)
        except Exception:
            return None

    def search(self, query_vec: np.ndarray, *, k: int, exclude_patient_id: Optional[str] = None) -> List[dict]:
        if k <= 0:
            return []
        results = self.collection.query(query_embeddings=[query_vec.tolist()], n_results=int(k) * 2, include=["distances"])
        dim = int(query_vec.shape[0]) if getattr(query_vec, "shape", None) else 1
        scale = float(max(1.0, np.sqrt(dim)))

        out: List[dict] = []
        for pid, dist in zip(results["ids"][0], results["distances"][0]):
            if exclude_patient_id and str(pid) == str(exclude_patient_id):
                continue
            d = float(dist)
            if self.space == "cosine":
                sim = 1.0 - (d / 2.0)
            else:
                # L2: convert into [0,1]-ish similarity
                sim = 1.0 / (1.0 + (d / scale))
            out.append({"patient_id": str(pid), "similarity": float(max(0.0, min(1.0, sim))), "distance": d})
            if len(out) >= int(k):
                break
        return out


class TextureFeatureDB(_BaseFeatureDB):
    def __init__(self, db_path: Optional[str] = None):
        super().__init__(space="l2", collection_name="gastric_patients_texture_v1", db_path=db_path)


class MorphologyFeatureDB(_BaseFeatureDB):
    def __init__(self, db_path: Optional[str] = None):
        super().__init__(space="l2", collection_name="gastric_patients_morphology_v1", db_path=db_path)


class PhysicalFeatureDB(_BaseFeatureDB):
    def __init__(self, db_path: Optional[str] = None):
        super().__init__(space="l2", collection_name="gastric_patients_physical_v1", db_path=db_path)


# =========================
# Multi-modal similarity
# =========================


DEFAULT_WEIGHTS = {
    "vector": 0.6,
    "semantic": 0.1,
    "texture": 0.1,
    "morphology": 0.1,
    "physical": 0.1,
}

# 当核心影像特征缺失时使用的动态权重
MISSING_FEATURES_WEIGHTS = {
    "vector": 0.2,      # 从 0.6 降至 0.2
    "semantic": 0.3,    # 从 0.1 提升至 0.3
    "texture": 0.1,
    "morphology": 0.1,
    "physical": 0.1,
}


def has_missing_core_features(patient: dict) -> bool:
    """
    检测患者是否缺失核心影像特征（tumor_thickness 或 tumor_length）

    Args:
        patient: 患者数据字典

    Returns:
        bool: 如果核心特征缺失返回 True，否则返回 False
    """
    tumor_thickness = float(patient.get("tumor_thickness", 0.0) or 0.0)
    tumor_length = float(patient.get("tumor_length", 0.0) or 0.0)

    # 如果厚度或长度缺失（为0或None），视为核心特征缺失
    is_missing = tumor_thickness <= 0.0 or tumor_length <= 0.0

    if is_missing:
        logger.debug(f"Patient {patient.get('patient_id', 'unknown')} has missing core features: "
                    f"thickness={tumor_thickness}, length={tumor_length}")

    return is_missing


def get_dynamic_weights(patient: dict) -> Dict[str, float]:
    """
    根据患者数据完整性动态调整模态权重

    Args:
        patient: 患者数据字典

    Returns:
        Dict[str, float]: 调整后的权重字典
    """
    if has_missing_core_features(patient):
        logger.info(f"Core features missing for patient {patient.get('patient_id', 'unknown')}, "
                   f"using dynamic weights: {MISSING_FEATURES_WEIGHTS}")
        return dict(MISSING_FEATURES_WEIGHTS)
    else:
        return dict(DEFAULT_WEIGHTS)


def calculate_thickness_filter_range(query_thickness: float, tolerance_ratio: float = 0.7) -> tuple[float, float]:
    """
    计算厚度过滤范围（方案一：硬性规则预过滤）

    例如：查询厚度 0.9cm，tolerance_ratio=0.7，则范围是 [0.27, 1.53]

    Args:
        query_thickness: 查询患者的肿瘤厚度
        tolerance_ratio: 容差比例，默认 0.7（即 ±70%）

    Returns:
        (min_thickness, max_thickness) 元组
    """
    if query_thickness <= 0:
        return (0.0, 10.0)  # 无有效厚度时不过滤

    min_t = query_thickness * (1.0 - tolerance_ratio)
    max_t = query_thickness * (1.0 + tolerance_ratio)
    return (max(0.0, min_t), max_t)


def calculate_length_filter_range(query_length: float, tolerance_ratio: float = 0.7) -> tuple[float, float]:
    """
    计算长度过滤范围（方案一：硬性规则预过滤）

    Args:
        query_length: 查询患者的肿瘤长度
        tolerance_ratio: 容差比例，默认 0.7

    Returns:
        (min_length, max_length) 元组
    """
    if query_length <= 0:
        return (0.0, 20.0)  # 无有效长度时不过滤

    min_l = query_length * (1.0 - tolerance_ratio)
    max_l = query_length * (1.0 + tolerance_ratio)
    return (max(0.0, min_l), max_l)


def _load_weights_from_env() -> Dict[str, float]:
    w = dict(DEFAULT_WEIGHTS)
    for key in list(w.keys()):
        env = os.getenv(f"SIM_WEIGHT_{key.upper()}")
        if env is None:
            continue
        try:
            w[key] = float(env)
        except Exception:
            continue
    total = float(sum(max(0.0, v) for v in w.values()))
    if total > 0:
        for k in w:
            w[k] = float(max(0.0, w[k]) / total)
    return w


@dataclass
class SimilaritySearchConfig:
    per_dim_k: int = 50
    weights: Dict[str, float] = None  # type: ignore[assignment]

    def resolved_weights(self) -> Dict[str, float]:
        if self.weights:
            return dict(self.weights)
        return _load_weights_from_env()


class MultiModalSimilarityRetriever:
    def __init__(
        self,
        *,
        vector_db: Optional[PatientVectorDB] = None,
        semantic_db: Optional[SemanticVectorDB] = None,
        texture_db: Optional[TextureFeatureDB] = None,
        morphology_db: Optional[MorphologyFeatureDB] = None,
        physical_db: Optional[PhysicalFeatureDB] = None,
        image_extractor: Optional[_ImageFeatureExtractor] = None,
        config: Optional[SimilaritySearchConfig] = None,
    ):
        self.vector_db = vector_db or PatientVectorDB()
        self.semantic_db = semantic_db or SemanticVectorDB()
        self.texture_db = texture_db or TextureFeatureDB()
        self.morphology_db = morphology_db or MorphologyFeatureDB()
        self.physical_db = physical_db or PhysicalFeatureDB()
        if image_extractor is not None:
            self.image_extractor = image_extractor
        else:
            try:
                self.image_extractor = _ImageFeatureExtractor()
            except Exception:
                # Keep retrieval runnable even when image deps/datasets are missing.
                self.image_extractor = _NullImageFeatureExtractor()
        self.config = config or SimilaritySearchConfig()

    def _query_image_vectors_from_images(self, patient: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        pid = str(patient.get("patient_id", "") or "").strip()
        if not pid:
            return (
                np.zeros((6,), dtype=np.float32),
                np.zeros((5,), dtype=np.float32),
                np.zeros((5,), dtype=np.float32),
            )

        tl = float(patient.get("tumor_length", 0.0) or 0.0)
        tt = float(patient.get("tumor_thickness", 0.0) or 0.0)

        tex_list: List[np.ndarray] = []
        morph_list: List[np.ndarray] = []
        phys_list: List[np.ndarray] = []

        for gray, mask, _name, tumor_length, tumor_thickness in self.image_extractor.iter_image_features(pid, tumor_length=tl, tumor_thickness=tt):
            tex_list.append(_texture_vector(gray, mask))
            morph_list.append(_morphology_vector(mask))
            phys_list.append(_physical_vector(gray, mask, tumor_length=tumor_length, tumor_thickness=tumor_thickness))

        def agg(vs: List[np.ndarray], dim: int) -> np.ndarray:
            if not vs:
                return np.zeros((dim,), dtype=np.float32)
            arr = np.stack(vs, axis=0).astype(np.float32)
            return np.max(arr, axis=0).astype(np.float32)

        return agg(tex_list, 6), agg(morph_list, 5), agg(phys_list, 5)

    def _query_image_vectors(self, patient: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Resolve query vectors for texture/morphology/physical.

        Prefer fetching precomputed vectors by `patient_id` from feature DBs;
        fallback to on-the-fly image processing when missing.
        """
        pid = str(patient.get("patient_id", "") or "").strip()
        if pid:
            tex = self.texture_db.get_vector(pid)
            morph = self.morphology_db.get_vector(pid)
            phys = self.physical_db.get_vector(pid)
            if tex is not None and morph is not None and phys is not None:
                return tex.astype(np.float32), morph.astype(np.float32), phys.astype(np.float32)
        return self._query_image_vectors_from_images(patient)

    def search(
        self,
        query_patient: dict,
        *,
        k: int,
        exclude_patient_id: Optional[str] = None,
        per_dim_k: Optional[int] = None,
        distance_threshold: Optional[float] = None,
        restrict_patient_ids: Optional[List[str]] = None,
    ) -> List[dict]:
        """Return candidates compatible with existing RAG pipeline.

        Each result:
            {"patient_id","similarity","metadata","ultrasound_report"}
        """
        per_dim_k = int(per_dim_k or self.config.per_dim_k)

        # 动态权重调整：根据患者数据完整性调整模态权重
        original_weights = self.config.resolved_weights()
        if has_missing_core_features(query_patient):
            weights = get_dynamic_weights(query_patient)
            logger.info(f"Dynamic weights applied for patient {query_patient.get('patient_id', 'unknown')}: {weights}")
        else:
            weights = original_weights

        restrict_set = {str(x) for x in (restrict_patient_ids or []) if str(x).strip()}
        if restrict_set:
            # Expand retrieval window so that post-filtering still leaves enough candidates.
            # (We cannot efficiently filter-by-id within Chroma for all spaces.)
            per_dim_k = max(per_dim_k, min(200, len(restrict_set)))

        # 1) Vector (numeric) dimension candidates (master metadata/doc source)
        # 方案四：应用特征权重增强
        query_vec = self.vector_db.vectorize_query(query_patient, apply_weights=True)

        # 方案一：硬性规则预过滤（如果有有效厚度/长度数据）
        query_thickness = float(query_patient.get("tumor_thickness", 0.0) or 0.0)
        query_length = float(query_patient.get("tumor_length", 0.0) or 0.0)

        thickness_range = None
        length_range = None

        # 如果有有效厚度，应用硬性过滤
        if query_thickness > 0:
            thickness_range = calculate_thickness_filter_range(query_thickness)
            logger.info(f"Applying thickness filter: {thickness_range} (query_thickness={query_thickness})")

        # 如果有有效长度，应用硬性过滤
        if query_length > 0:
            length_range = calculate_length_filter_range(query_length)
            logger.info(f"Applying length filter: {length_range} (query_length={query_length})")

        # 使用带元数据过滤的检索（如果有过滤条件）
        if thickness_range is not None or length_range is not None:
            vec_candidates = self.vector_db.search_with_metadata_filter(
                query_vec,
                k=per_dim_k,
                exclude_patient_id=exclude_patient_id,
                thickness_range=thickness_range,
                length_range=length_range,
            )
        else:
            # 无过滤条件时使用普通检索
            vec_candidates = self.vector_db.search(
                query_vec,
                k=per_dim_k,
                exclude_patient_id=exclude_patient_id,
                distance_threshold=distance_threshold,
            )
        vec_sim = {c["patient_id"]: float(c.get("similarity", 0.0)) for c in vec_candidates}
        vec_meta = {c["patient_id"]: c for c in vec_candidates}  # includes metadata + ultrasound_report

        # 2) Semantic dimension
        report = str(query_patient.get("ultrasound_report", "") or "")
        if report.strip():
            sem_vec = self.semantic_db.vectorize_report(report)
        else:
            # If frontend didn't send report, but we have a patient_id, try use the stored semantic vector.
            pid = str(query_patient.get("patient_id", "") or "").strip()
            sem_vec = self.semantic_db.get_vector(pid) if pid else None
            if sem_vec is None:
                sem_vec = self.semantic_db.vectorize_report("")
        sem_candidates = self.semantic_db.search(sem_vec, k=per_dim_k, exclude_patient_id=exclude_patient_id) if self.semantic_db.count() > 0 else []
        sem_sim = {c["patient_id"]: float(c.get("similarity", 0.0)) for c in sem_candidates}

        # 3) Image dimensions
        tex_q, morph_q, phys_q = self._query_image_vectors(query_patient)
        tex_candidates = self.texture_db.search(tex_q, k=per_dim_k, exclude_patient_id=exclude_patient_id) if self.texture_db.count() > 0 else []
        morph_candidates = self.morphology_db.search(morph_q, k=per_dim_k, exclude_patient_id=exclude_patient_id) if self.morphology_db.count() > 0 else []
        phys_candidates = self.physical_db.search(phys_q, k=per_dim_k, exclude_patient_id=exclude_patient_id) if self.physical_db.count() > 0 else []

        tex_sim = {c["patient_id"]: float(c.get("similarity", 0.0)) for c in tex_candidates}
        morph_sim = {c["patient_id"]: float(c.get("similarity", 0.0)) for c in morph_candidates}
        phys_sim = {c["patient_id"]: float(c.get("similarity", 0.0)) for c in phys_candidates}

        candidate_ids = set(vec_sim) | set(sem_sim) | set(tex_sim) | set(morph_sim) | set(phys_sim)
        if exclude_patient_id:
            candidate_ids.discard(str(exclude_patient_id))
        
        # 检查是否有候选结果
        if not candidate_ids:
            logger.warning("[similarity] No candidates found from any dimension")
        
        # 应用限制条件
        if restrict_set:
            logger.info(f"[similarity] Applying restrict set with {len(restrict_set)} IDs")
            # 尝试转换ID格式以匹配数据库中的ID
            converted_restrict_set = set()
            for rid in restrict_set:
                # 尝试移除可能的前缀，如 "GC2019-"
                if isinstance(rid, str) and "GC2019-" in rid:
                    converted_id = rid.split("-")[-1]
                    converted_restrict_set.add(converted_id)
                # 尝试转换为整数再转换为字符串（去除前导零）
                try:
                    converted_id = str(int(rid))
                    converted_restrict_set.add(converted_id)
                except:
                    converted_restrict_set.add(str(rid))
            
            # 同时保留原始ID格式
            converted_restrict_set.update(restrict_set)
            
            original_count = len(candidate_ids)
            candidate_ids &= converted_restrict_set
            logger.info(f"[similarity] Restrict applied: {original_count} -> {len(candidate_ids)} candidates")
            
            # 如果过滤后为空，尝试直接从restrict_set中获取患者
            if not candidate_ids and restrict_set:
                logger.info(f"[similarity] No candidates after restrict, trying direct lookup from restrict set")
                # 从vector_db中直接获取restrict_set中的患者
                direct_ids = list(restrict_set)[:100]  # 限制数量
                fetched = self.vector_db.get_by_ids(direct_ids)
                for pid in fetched:
                    if pid not in candidate_ids:
                        candidate_ids.add(pid)

        # Fetch metadata/doc for any candidate not in vec_candidates
        missing = [pid for pid in candidate_ids if pid not in vec_meta]
        fetched = self.vector_db.get_by_ids(missing)

        # ---------- logging: query + per-dimension top results ----------
        qid = str(query_patient.get("patient_id", "") or "")
        logger.info(
            "[similarity] query_id=%s per_dim_k=%s k=%s restrict=%s weights=%s",
            qid,
            per_dim_k,
            int(k),
            len(restrict_set) if restrict_set else 0,
            {kk: round(float(vv), 3) for kk, vv in weights.items()},
        )
        logger.info(
            "[similarity] query_numeric=%s",
            {
                "sex": query_patient.get("sex"),
                "age": query_patient.get("age"),
                "tumor_length": query_patient.get("tumor_length"),
                "tumor_thickness": query_patient.get("tumor_thickness"),
                "location": query_patient.get("location"),
                "cea": query_patient.get("cea"),
                "ca199": query_patient.get("ca199"),
            },
        )
        if report.strip():
            report_brief = report[:80] + "…" if len(report) > 80 else report
            logger.info("[similarity] query_report=%s", report_brief)
        logger.info(
            "[similarity] query_image_vectors tex=%s morph=%s phys=%s",
            [round(float(x), 4) for x in tex_q.tolist()],
            [round(float(x), 4) for x in morph_q.tolist()],
            [round(float(x), 4) for x in phys_q.tolist()],
        )

        def _log_top(label: str, sim_map: Dict[str, float], n: int = 5):
            if not sim_map:
                logger.info("[similarity] %s top=[]", label)
                return
            items = [(pid, float(sim_map.get(pid, 0.0))) for pid in sim_map.keys()]
            if restrict_set:
                items = [(pid, s) for pid, s in items if pid in restrict_set]
            items.sort(key=lambda x: x[1], reverse=True)
            logger.info("[similarity] %s top=%s", label, [(pid, round(s, 4)) for pid, s in items[:n]])

        _log_top("vector", vec_sim)
        _log_top("semantic", sem_sim)
        _log_top("texture", tex_sim)
        _log_top("morphology", morph_sim)
        _log_top("physical", phys_sim)

        scored: List[dict] = []
        for pid in candidate_ids:
            v = vec_sim.get(pid, 0.0)
            s = sem_sim.get(pid, 0.0)
            t = tex_sim.get(pid, 0.0)
            m = morph_sim.get(pid, 0.0)
            p = phys_sim.get(pid, 0.0)
            score = (
                weights.get("vector", 0.0) * v
                + weights.get("semantic", 0.0) * s
                + weights.get("texture", 0.0) * t
                + weights.get("morphology", 0.0) * m
                + weights.get("physical", 0.0) * p
            )
            base = vec_meta.get(pid)
            if base is not None:
                meta = base.get("metadata", {}) or {}
                doc = base.get("ultrasound_report", "") or ""
            else:
                meta = (fetched.get(pid, {}) or {}).get("metadata", {}) or {}
                doc = (fetched.get(pid, {}) or {}).get("ultrasound_report", "") or ""
            scored.append(
                {
                    "patient_id": pid,
                    "similarity": float(round(float(score), 4)),
                    "metadata": meta,
                    "ultrasound_report": doc,
                    "similarity_breakdown": {
                        "vector": float(round(float(v), 4)),
                        "semantic": float(round(float(s), 4)),
                        "texture": float(round(float(t), 4)),
                        "morphology": float(round(float(m), 4)),
                        "physical": float(round(float(p), 4)),
                        "final": float(round(float(score), 4)),
                    },
                }
            )

        scored.sort(key=lambda x: x.get("similarity", 0.0), reverse=True)
        topk = scored[: int(k)]
        
        if topk:
            logger.info(
                "[similarity] final_top=%s",
                [
                    (
                        x["patient_id"],
                        x.get("similarity", 0.0),
                        (x.get("similarity_breakdown") or {}),
                    )
                    for x in topk[: min(10, len(topk))]
                ],
            )
        else:
            # 如果没有找到相似病例，尝试从数据库中获取一些患者作为默认结果
            logger.warning("[similarity] No similar cases found, trying to get default patients")
            # 尝试获取数据库中的前k个患者
            try:
                # 构建一个简单的查询向量
                default_query = {
                    "age": 50,
                    "sex": 0,
                    "tumor_length": 5.0,
                    "tumor_thickness": 1.0,
                    "location": 0,
                    "cea": 0,
                    "ca199": 0
                }
                default_vector = self.vector_db.vectorize_query(default_query)
                default_candidates = self.vector_db.search(
                    default_vector,
                    k=int(k),
                    distance_threshold=2.0
                )
                for c in default_candidates:
                    if c.get("patient_id") not in [x.get("patient_id") for x in topk]:
                        topk.append({
                            "patient_id": c.get("patient_id"),
                            "similarity": c.get("similarity", 0.0),
                            "metadata": c.get("metadata", {}),
                            "ultrasound_report": c.get("ultrasound_report", ""),
                            "similarity_breakdown": {
                                "vector": c.get("similarity", 0.0),
                                "semantic": 0.0,
                                "texture": 0.0,
                                "morphology": 0.0,
                                "physical": 0.0,
                                "final": c.get("similarity", 0.0)
                            }
                        })
                if topk:
                    logger.info(f"[similarity] Added {len(topk)} default patients")
            except Exception as e:
                logger.error(f"[similarity] Failed to get default patients: {e}")
        
        return topk

    def build_feature_dbs_from_json(self, json_path: str) -> Dict[str, Dict[str, int]]:
        """Build/refresh semantic + image feature DBs (vector DB is separate)."""
        with open(json_path, "r", encoding="utf-8") as f:
            patients = json.load(f)
        patient_ids = [str(pid) for pid in patients.keys()]

        sem_added, sem_failed = self.semantic_db.bulk_add_from_json(json_path)

        tex_added = tex_failed = 0
        morph_added = morph_failed = 0
        phys_added = phys_failed = 0

        for pid in patient_ids:
            raw = patients.get(pid, {}) or {}
            tumor_size = raw.get("tumorSize", {}) if isinstance(raw, dict) else {}
            tl = float((tumor_size or {}).get("length") or 0.0)
            tt = float((tumor_size or {}).get("thickness") or 0.0)

            tex_list: List[np.ndarray] = []
            morph_list: List[np.ndarray] = []
            phys_list: List[np.ndarray] = []

            try:
                for gray, mask, _name, _tl, _tt in self.image_extractor.iter_image_features(pid, tumor_length=tl, tumor_thickness=tt):
                    tex_list.append(_texture_vector(gray, mask))
                    morph_list.append(_morphology_vector(mask))
                    phys_list.append(_physical_vector(gray, mask, tumor_length=tl, tumor_thickness=tt))
            except Exception:
                # treat as missing image features
                tex_list, morph_list, phys_list = [], [], []

            try:
                vec = np.stack(tex_list, axis=0).mean(axis=0) if tex_list else np.zeros((6,), dtype=np.float32)
                self.texture_db.upsert_vector(pid, vec)
                tex_added += 1
            except Exception:
                tex_failed += 1

            try:
                vec = np.stack(morph_list, axis=0).mean(axis=0) if morph_list else np.zeros((5,), dtype=np.float32)
                self.morphology_db.upsert_vector(pid, vec)
                morph_added += 1
            except Exception:
                morph_failed += 1

            try:
                vec = np.stack(phys_list, axis=0).mean(axis=0) if phys_list else np.zeros((5,), dtype=np.float32)
                self.physical_db.upsert_vector(pid, vec)
                phys_added += 1
            except Exception:
                phys_failed += 1

        return {
            "semantic": {"added": int(sem_added), "failed": int(sem_failed)},
            "texture": {"added": int(tex_added), "failed": int(tex_failed)},
            "morphology": {"added": int(morph_added), "failed": int(morph_failed)},
            "physical": {"added": int(phys_added), "failed": int(phys_failed)},
        }

    def build_feature_dbs_2019(
        self,
        *,
        clinical_json_path: str,
        student_root: Optional[str] = None,
    ) -> Dict[str, Dict[str, int]]:
        """Build semantic + (texture/morphology/physical) DBs for 2019 only.

        This processes and persists per-patient image feature vectors so that
        online queries only need a `patient_id` (frontend does not upload images).
        """
        pkg_root = Path(student_root) if student_root else STUDENT_2019_ROOT
        images_root = pkg_root / "original_images"
        ann_root = pkg_root / "annotations"

        with open(clinical_json_path, "r", encoding="utf-8") as f:
            patients = json.load(f)
        patient_ids = [str(pid) for pid in patients.keys()]

        sem_added, sem_failed = self.semantic_db.bulk_add_from_json(clinical_json_path)

        # Build index once: pid -> [(img_path, ann_path)]
        pid_to_pairs: Dict[str, List[Tuple[Path, Path]]] = {pid: [] for pid in patient_ids}
        # Create a mapping from normalized pid (without leading zeros) to original pid
        normalized_to_original = {str(int(pid)): pid for pid in patient_ids if pid.isdigit()}
        
        if images_root.exists() and ann_root.exists():
            for img_path in images_root.rglob("*.jpg"):
                pid = _extract_student2019_patient_id(img_path.name)
                if not pid:
                    continue
                
                # Try to find the original pid in pid_to_pairs
                if pid in pid_to_pairs:
                    original_pid = pid
                elif pid.isdigit() and pid in normalized_to_original:
                    original_pid = normalized_to_original[pid]
                else:
                    continue
                
                stage = img_path.parent.name
                ann_path = ann_root / stage / f"{img_path.stem}.json"
                # logger.info(f"[similarity] found image for pid={pid} (original={original_pid}) img={img_path} ann={ann_path}")
                if ann_path.exists():
                    pid_to_pairs[original_pid].append((img_path, ann_path))

        tex_added = tex_failed = 0
        morph_added = morph_failed = 0
        phys_added = phys_failed = 0

        try:
            import cv2
            from scripts.explainable_features_v4 import ExplainableFeatureExtractorV4

            ann = ExplainableFeatureExtractorV4(
                tolerance_pixels=8,
                track_offset=5,
                window_size=11,
                pixel_spacing=0.1,
                multi_scale=True,
                scales=[3, 5, 7],
            )

            for pid in patient_ids:
                raw = patients.get(pid, {}) or {}
                tumor_size = raw.get("tumorSize", {}) if isinstance(raw, dict) else {}
                tl = float((tumor_size or {}).get("length") or 0.0)
                tt = float((tumor_size or {}).get("thickness") or 0.0)

                tex_list: List[np.ndarray] = []
                morph_list: List[np.ndarray] = []
                phys_list: List[np.ndarray] = []

                for img_path, ann_path in pid_to_pairs.get(pid, []):
                    img = cv2.imread(str(img_path))
                    if img is None:
                        continue
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    try:
                        # logger.info(f"[similarity] processing image for pid={pid} img={img_path.name} ann={ann_path.name}")
                        points, (h, w) = ann.load_annotation(str(ann_path))
                        mask = ann.create_mask_from_points(points, (h, w))
                    except Exception:
                        continue
                    if mask is None or mask.shape != gray.shape:
                        continue
                    tex_list.append(_texture_vector(gray, mask))
                    morph_list.append(_morphology_vector(mask))
                    phys_list.append(_physical_vector(gray, mask, tumor_length=tl, tumor_thickness=tt))

                try:
                    # logger.info(f"[similarity] build_feature_dbs_2019 pid={pid} tex={tex_list} morph={morph_list} phys={phys_list}")
                    if tex_list:
                        matrix = np.stack(tex_list, axis=0)
                        vec = np.max(matrix, axis=0)
                    else:
                        vec = np.zeros((6,), dtype=np.float32)
                    self.texture_db.upsert_vector(pid, vec)
                    tex_added += 1
                except Exception as e:
                    logger.exception(f"[similarity] build_feature_dbs_2019 failed for pid={pid} tex_list={tex_list}: {e}")
                    tex_failed += 1

                try:
                    if morph_list:
                        matrix = np.stack(morph_list, axis=0)
                        vec = np.max(matrix, axis=0)
                    else:
                        vec = np.zeros((5,), dtype=np.float32)
                    self.morphology_db.upsert_vector(pid, vec)
                    morph_added += 1
                except Exception as e:
                    logger.exception(f"[similarity] build_feature_dbs_2019 failed for pid={pid} morph_list={morph_list}: {e}")
                    morph_failed += 1

                try:
                    if phys_list:
                        matrix = np.stack(phys_list, axis=0)
                        vec = np.max(matrix, axis=0)
                    else:
                        vec = np.zeros((5,), dtype=np.float32)
                    self.physical_db.upsert_vector(pid, vec)
                    phys_added += 1
                except Exception as e:
                    logger.exception(f"[similarity] build_feature_dbs_2019 failed for pid={pid} phys_list={phys_list}: {e}")
                    phys_failed += 1
        except Exception as e:  # pragma: no cover
            logger.exception("[similarity] build_feature_dbs_2019 failed: %s", e)
            tex_failed = len(patient_ids)
            morph_failed = len(patient_ids)
            phys_failed = len(patient_ids)

        stats = {
            "semantic": {"added": int(sem_added), "failed": int(sem_failed)},
            "texture": {"added": int(tex_added), "failed": int(tex_failed)},
            "morphology": {"added": int(morph_added), "failed": int(morph_failed)},
            "physical": {"added": int(phys_added), "failed": int(phys_failed)},
        }
        logger.info("[similarity] build_feature_dbs_2019 done stats=%s student_root=%s clinical=%s", stats, str(pkg_root), str(clinical_json_path))
        return stats