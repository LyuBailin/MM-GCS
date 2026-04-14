# 多模态相似度特征计算方法

本文档详细说明 `similarity_retrieval.py` 中实现的五种相似度特征计算方法。这些方法用于胃癌超声图像的多模态检索系统，每种方法捕捉患者数据的不同维度。

---

## 概述

系统使用以下五种特征维度进行相似度计算：

| 特征类型 | 向量维度 | 距离空间 | 默认权重 |
|----------|----------|----------|----------|
| Vector (临床数值) | 6 | Cosine | 0.3 |
| Semantic (语义) | 5×384 | Cosine | 0.2 |
| Texture (纹理) | 6 | L2 | 0.2 |
| Morphology (形态) | 5 | L2 | 0.2 |
| Physical (物理) | 5 | L2 | 0.1 |

---

## 1. Vector 特征（临床数值向量）

**位置**: `PatientVectorDB` 类（导入自 `vector_db.py`）

**向量维度**: 6 维

### 编码内容

**6 个数值特征**（来自 `NUMERIC_FEATURES`）：
```python
NUMERIC_FEATURES = [
    'sex', 'age', 'tumor_length', 'tumor_thickness',
    'location', 'cea', 'ca199'
]
```

具体特征包括：
- `sex` - 性别（女：0, 男：1）
- `age` - 年龄（0-100 归一化）
- `tumor_length` - 肿瘤长度（0-20cm 归一化）
- `tumor_thickness` - 肿瘤厚度（0-5cm 归一化）
- `location` - 肿瘤位置（贲门/胃底：0, 胃体：1, 胃角/胃窦：2, 全胃：3）
- `cea` - 肿瘤标志物 CEA（阴性：0, 阳性：1）
- `ca199` - 肿瘤标志物 CA19-9（阴性：0, 阳性：1）

**注意**：分化程度（differentiation）、Lauren 分型（lauren）和病理描述（pathology）**不会被嵌入到向量中**，这些字段仅存储在 metadata 中用于展示，这是为了避免信息泄漏（information leakage）。

### 相似度计算
```python
# 使用余弦相似度
sim = 1.0 - (distance / 2.0)  # distance 为余弦距离 [0, 2]
```

---

## 2. Semantic 特征（超声报告语义向量）

**类**: `SemanticVectorDB`

**向量维度**: `384` 维

### 向量化过程

```python
def _semantic_vector_from_report(report_text: str) -> np.ndarray:
     """直接将整份报告嵌入为单个 384 维向量。"""
    text = str(report_text or "").strip()
    if not text:
        # 空报告返回零向量
        return np.zeros((get_embedding_dim(),), dtype=np.float32)
    embs = embed_texts([text])  # (1, 384)
    return embs[0].astype(np.float32)
```

### 相似度计算
```python
# 使用余弦相似度
sim = 1.0 - (distance / 2.0)
```

---

## 3. Texture 特征（纹理特征向量）

**类**: `TextureFeatureDB`

**向量维度**: 6 维

### 特征提取（`_texture_vector` 函数）

基于肿瘤 ROI 区域的灰度图像计算以下特征：

| 索引 | 特征名 | 描述 | 归一化范围 |
|------|--------|------|------------|
| 0 | `mean_n` | 灰度均值 | [0, 255] → [0, 1] |
| 1 | `var_n` | 灰度方差 | [0, 255²] → [0, 1] |
| 2 | `ent_n` | 直方图熵 | [0, 8] → [0, 1] |
| 3 | `contrast_n` | GLCM 对比度 | [0, (levels-1)²] → [0, 1] |
| 4 | `corr_n` | GLCM 相关性 | [-1, 1] → [0, 1] |
| 5 | `energy_n` | GLCM 能量 | [0, 1] → [0, 1] |

### GLCM 特征计算（`_glcm_features` 函数）

使用灰度共生矩阵（Gray-Level Co-occurrence Matrix）计算纹理特征：

```python
# 4 个方向的偏移量
offsets = [(0, 1), (1, 0), (1, 1), (-1, 1)]

# 构建 16 级灰度的 GLCM 矩阵
glcm = np.zeros((levels, levels), dtype=np.float64)

# 对比度：衡量局部灰度变化
contrast = (p * (i - j) ** 2).sum()

# 相关性：衡量灰度线性相关性
corr = (p * (i - mu_i) * (j - mu_j)).sum() / (si * sj)

# 能量：衡量纹理均匀性
energy = (p ** 2).sum()
```

### 相似度计算
```python
# 使用 L2 距离转换为相似度
sim = 1.0 / (1.0 + (distance / sqrt(dim)))
```

---

## 4. Morphology 特征（形态学特征向量）

**类**: `MorphologyFeatureDB`

**向量维度**: 5 维

### 特征提取（`_morphology_vector` 函数）

基于肿瘤轮廓（mask）计算形态学特征：

| 索引 | 特征名 | 描述 | 归一化范围 |
|------|--------|------|------------|
| 0 | `ar_n` | 纵横比 (aspect ratio) | [0, 5] → [0, 1] |
| 1 | `circ_n` | 圆形度 (circularity) | [0, 1] → [0, 1] |
| 2 | `irr_n` | 不规则度 (irregularity) | [1, 3] → [0, 1] |
| 3 | `sol_n` | 实度/凸性 (solidity) | [0, 1] → [0, 1] |
| 4 | `size_n` | 尺寸归一化 | [0, 1] → [0, 1] |

### 计算公式

```python
# 轮廓提取
cnt = _contour_from_mask(mask)  # OpenCV findContours

# 面积和周长
area = cv2.contourArea(cnt)
perim = cv2.arcLength(cnt, True)

# 圆形度：4πA/P²，越接近 1 越圆
circularity = 4.0 * np.pi * area / (perim * perim)

# 纵横比：边界框宽高比
x, y, w, h = cv2.boundingRect(cnt)
aspect_ratio = w / h

# 实度：轮廓面积与凸包面积之比
hull_area = cv2.contourArea(cv2.convexHull(cnt))
solidity = area / hull_area

# 不规则度：轮廓周长与凸包周长之比
hull_perim = cv2.arcLength(hull, True)
irregularity = perim / hull_perim

# 尺寸归一化
size_norm = sqrt(area) / max(H, W)
```

### 相似度计算
```python
# 使用 L2 距离转换为相似度
sim = 1.0 / (1.0 + (distance / sqrt(dim)))
```

---

## 5. Physical 特征（物理/超声成像特征向量）

**类**: `PhysicalFeatureDB`

**向量维度**: 5 维

### 特征提取（`_physical_vector` 函数）

基于超声图像的物理特性计算：

| 索引 | 特征名 | 描述 | 归一化范围 |
|------|--------|------|------------|
| 0 | `echo_n` | 回声类型 | [0, 2] → [0, 1] |
| 1 | `diff_n` | 内外灰度差异 | [0, 1] → [0, 1] |
| 2 | `inside_mean` | 内部平均灰度 | [0, 1] → [0, 1] |
| 3 | `length_n` | 肿瘤长度 | [0, 20cm] → [0, 1] |
| 4 | `thick_n` | 肿瘤厚度 | [0, 5cm] → [0, 1] |

### 回声分类

```python
# 计算肿瘤内外平均灰度
inside_mean = roi.mean() / 255.0
outside_mean = background_band.mean() / 255.0

# 回声分类
if inside_mean < outside_mean - 0.05:
    echo_cat = 0.0  # 低回声
elif inside_mean > outside_mean + 0.05:
    echo_cat = 2.0  # 高回声
else:
    echo_cat = 1.0  # 等回声

echo_n = echo_cat / 2.0
```

### 外部环带计算

```python
# 膨胀 mask 得到外部环带
kernel = np.ones((15, 15), dtype=np.uint8)
dil = cv2.dilate(mask, kernel, iterations=1)
band = (dil > 0) & ~(mask > 0)  # 外部环带
outside = gray[band]
```

### 相似度计算
```python
# 使用 L2 距离转换为相似度
sim = 1.0 / (1.0 + (distance / sqrt(dim)))
```

---

## 多模态融合评分

最终相似度分数通过加权融合计算：

```python
DEFAULT_WEIGHTS = {
    "vector": 0.3,      # 临床数值特征（6 维）
    "semantic": 0.2,    # 语义特征（1920 维）
    "texture": 0.2,     # 纹理特征（6 维）
    "morphology": 0.2,  # 形态特征（5 维）
    "physical": 0.1,    # 物理特征（5 维）
}

score = (
    weights["vector"] * vector_sim +
    weights["semantic"] * semantic_sim +
    weights["texture"] * texture_sim +
    weights["morphology"] * morphology_sim +
    weights["physical"] * physical_sim
)
```

权重可通过环境变量调整：
```bash
export SIM_WEIGHT_VECTOR=0.4
export SIM_WEIGHT_TEXTURE=0.25
```

---

## 图像特征聚合策略

当患者有多张图像时，使用**最大值聚合**（max pooling）：

```python
def agg(vs: List[np.ndarray], dim: int) -> np.ndarray:
    arr = np.stack(vs, axis=0).astype(np.float32)
    return np.max(arr, axis=0).astype(np.float32)
```

这确保最能代表患者特征的图像主导相似度计算。

---

## 总结

| 特征 | 捕捉内容 | 数据来源 |
|------|----------|----------|
| Vector | 临床数值特征（性别、年龄、肿瘤大小、位置、肿瘤标志物） | 结构化临床数据 |
| Semantic | 超声报告语义 | 自由文本 |
| Texture | 肿瘤内部纹理 | 超声图像 ROI |
| Morphology | 肿瘤形状特征 | Mask 轮廓 |
| Physical | 超声物理参数 | 图像 + 临床数据 |

五种特征相互补充，共同构成多模态检索系统的基础。
