# 胃癌 T 分期可解释性边界分析算法

## Explainable Boundary Analysis Algorithm for Gastric Cancer T-Staging

**版本**: V4  
**更新日期**: 2024

---

## 1. 算法概述

本算法旨在通过分析超声图像中肿瘤边界的完整性，为胃癌 T 分期提供可解释的辅助诊断。

### 1.1 核心思想

传统的图像分类方法将整个图像作为输入，输出一个分类结果，但无法解释决策依据。本算法采用**"边界验证"**策略：

- **T1-T2**: 肿瘤局限于黏膜/黏膜下层，边界清晰完整
- **T3**: 肿瘤侵犯浆膜下层，边界部分模糊
- **T4**: 肿瘤穿透浆膜，边界明显断裂

我们将这个问题转化为：**验证肿瘤边界是"完整的墙"还是"有漏洞的墙"**。

### 1.2 技术路线

```
输入图像 + 标注
      ↓
  轮廓提取与平滑
      ↓
  法向量计算
      ↓
┌─────────────────────────────────────┐
│         三路并行分析                 │
├─────────┬─────────┬─────────────────┤
│ 算法一   │ 算法二   │ 算法三          │
│ 多尺度   │ 双轨     │ 曲率-梯度       │
│ 梯度分析 │ 相关性   │ 联合检测        │
└────┬────┴────┬────┴────────┬────────┘
     ↓         ↓              ↓
  SII 指标   BCI 指标      CRI 指标
     └─────────┴──────────────┘
                ↓
         综合风险评分
                ↓
         T 分期预测
```

---

## 2. 预处理

### 2.1 轮廓提取

从 LabelMe 标注文件加载多边形点集，使用 OpenCV 填充生成二值 mask，然后提取外轮廓。

### 2.2 轮廓平滑

使用 **Savitzky-Golay 滤波器**进行平滑，相比简单移动平均，能更好地保持边缘特征：

```python
from scipy.signal import savgol_filter

smooth_x = savgol_filter(points[:, 0], window_length=11, polyorder=3, mode='wrap')
smooth_y = savgol_filter(points[:, 1], window_length=11, polyorder=3, mode='wrap')
```

### 2.3 均匀重采样

将轮廓重采样为 360 个点（对应 1° 分辨率），便于后续角度分析：

```python
def resample_contour(contour, num_points=360):
    # 计算累积弧长
    diffs = np.diff(contour, axis=0)
    segment_lengths = np.sqrt((diffs ** 2).sum(axis=1))
    cumulative = np.concatenate([[0], np.cumsum(segment_lengths)])
    total_length = cumulative[-1]
    
    # 均匀采样
    target_lengths = np.linspace(0, total_length, num_points, endpoint=False)
    # ... 线性插值
```

### 2.4 法向量计算

对于每个轮廓点，计算其**外法线方向**：

```python
def compute_normals(contour):
    n = len(contour)
    normals = np.zeros_like(contour)
    centroid = np.mean(contour, axis=0)
    
    for i in range(n):
        # 使用相邻点计算切向量
        tangent = contour[(i+1) % n] - contour[(i-1) % n]
        # 法向量垂直于切向量
        normal = np.array([-tangent[1], tangent[0]])
        normal = normal / np.linalg.norm(normal)
        # 确保法向量指向外部
        if np.dot(normal, centroid - contour[i]) > 0:
            normal = -normal
        normals[i] = normal
    
    return normals
```

---

## 3. 算法一：多尺度法向梯度分析

### 3.1 原理

沿法线方向采样，检测边界处的梯度强度。边界清晰的区域梯度值高，边界模糊或断裂的区域梯度值低。

### 3.2 多尺度梯度融合

使用多个尺度的 Sobel 算子计算梯度，然后取最大响应：

```python
scales = [3, 5, 7]  # Sobel 核大小
gradient_maps = []

for ksize in scales:
    gX = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=ksize)
    gY = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=ksize)
    grad_mag = cv2.magnitude(gX, gY)
    gradient_maps.append(grad_mag)

# 融合：取每个像素位置的最大响应
gradient_fused = np.maximum.reduce(gradient_maps)
```

### 3.3 高斯加权采样

沿法线方向采样时，使用高斯权重，中心位置权重高，边缘位置权重低：

$$
w_j = \frac{1}{\sqrt{2\pi}\sigma} \exp\left(-\frac{j^2}{2\sigma^2}\right)
$$

其中 $j \in [-T, T]$ 是偏移量，$T$ 是容差范围（默认 8 像素），$\sigma = T/2.5$。

```python
sigma = tolerance_pixels / 2.5
offsets = np.arange(-tolerance_pixels, tolerance_pixels + 1)
gaussian_weights = np.exp(-offsets**2 / (2 * sigma**2))
gaussian_weights /= gaussian_weights.sum()
```

### 3.4 边界强度指标 (SII)

**Serosal Integrity Index (SII)** = 边界梯度强度的第 10 百分位数

$$
\text{SII} = P_{10}(\{s_i\}_{i=1}^{N})
$$

其中 $s_i$ 是第 $i$ 个轮廓点的边界强度。

**解释**：
- SII > 0.35: 边界清晰，倾向早期
- SII 0.2-0.35: 边界一般
- SII < 0.2: 边界模糊，倾向晚期

### 3.5 弱边界区域检测

检测连续的低梯度区域（潜在突破点）：

```python
adaptive_threshold = max(0.15, mean_strength - 1.5 * std_strength)
weak_mask = boundary_strengths < adaptive_threshold
weak_regions = find_continuous_regions(weak_mask, min_length=5)
```

### 3.6 边界连续性指标

$$
\text{Continuity} = 1 - \frac{\sigma_s}{\mu_s + \epsilon}
$$

其中 $\mu_s$ 和 $\sigma_s$ 分别是边界强度的均值和标准差。

---

## 4. 算法二：双轨相关性分析

### 4.1 原理

在边界两侧建立"内轨"（肿瘤侧）和"外轨"（正常组织侧），分析两轨的相似性：

- **正常边界**: 内外差异大（肿瘤组织 vs 正常组织）
- **突破区域**: 内外相似（肿瘤已侵入正常组织）

### 4.2 多轨采样

使用多个偏移距离采样，然后取平均：

```python
track_offsets = [3, 5, 7]  # 像素

for offset in track_offsets:
    for point, normal in zip(contour, normals):
        inner_pos = point - normal * offset  # 向内
        outer_pos = point + normal * offset  # 向外
        # 在窗口内采样平均值
        inner_val = sample_with_window(image, inner_pos, window=3)
        outer_val = sample_with_window(image, outer_pos, window=3)
```

### 4.3 局部相关性计算

在滑动窗口内计算内外轨的 Pearson 相关系数：

$$
\rho_i = \frac{\sum_{j \in W_i}(I_j^{in} - \bar{I}^{in})(I_j^{out} - \bar{I}^{out})}{\sigma_{in} \cdot \sigma_{out}}
$$

### 4.4 边界相关性指标 (BCI)

**Boundary Correlation Index (BCI)** = 内外相关性的反向映射

$$
\text{BCI} = \frac{1 - \bar{\rho}}{2}
$$

其中 $\bar{\rho} \in [-1, 1]$，所以 BCI $\in [0, 1]$。

**解释**：
- BCI > 0.6: 内外差异大，边界完整
- BCI 0.5-0.6: 中等
- BCI < 0.5: 内外相似，可能有突破

### 4.5 突破区域检测

高相关性区域（$\rho > 0.5$）被标记为潜在突破区域。

---

## 5. 算法三：曲率-梯度联合检测

### 5.1 原理

高曲率区域（尖角、凹陷）是肿瘤侵犯的高风险区域。如果这些区域同时梯度较弱，则风险更高。

### 5.2 曲率计算

使用**五点多项式拟合**计算曲率，比三点公式更稳定：

```python
def compute_curvature(contour):
    n = len(contour)
    curvatures = np.zeros(n)
    
    for i in range(n):
        # 取五个点
        indices = [(i + k) % n for k in [-2, -1, 0, 1, 2]]
        pts = contour[indices]
        
        # 参数化拟合
        t = np.array([0, 1, 2, 3, 4])
        px = np.polyfit(t, pts[:, 0], 2)
        py = np.polyfit(t, pts[:, 1], 2)
        
        # 曲率公式: κ = (x'y'' - y'x'') / (x'^2 + y'^2)^(3/2)
        # 在 t=2 处计算
        xp = 2*px[0]*2 + px[1]
        yp = 2*py[0]*2 + py[1]
        xpp = 2*px[0]
        ypp = 2*py[0]
        
        denom = (xp**2 + yp**2)**1.5
        if denom > 1e-6:
            curvatures[i] = (xp*ypp - yp*xpp) / denom
    
    return curvatures
```

### 5.3 曲率归一化

使用软归一化避免极端值影响：

$$
\kappa_{norm} = \text{clip}\left(\frac{\kappa - P_{50}(\kappa)}{P_{95}(\kappa) - P_{50}(\kappa)}, 0, 2\right)
$$

### 5.4 联合风险分数

$$
R_i = \kappa_{norm,i} \times (1 - s_i)^{1.5}
$$

其中 $s_i$ 是边界强度。指数 1.5 增强低梯度区域的影响。

### 5.5 空间连续性约束

使用形态学操作确保高风险区域的空间连续性：

```python
risk_binary = (risk_scores > P_80(risk_scores))
risk_opened = binary_opening(risk_binary, kernel=5)
risk_closed = binary_closing(risk_opened, kernel=5)

constrained_risk = smoothed_risk * (0.5 + 0.5 * risk_closed)
```

### 5.6 曲率风险指标 (CRI)

**Curvature Risk Index (CRI)** = 1 - 平均风险分数

$$
\text{CRI} = 1 - \bar{R}
$$

---

## 6. 综合评分与分期预测

### 6.1 入侵风险评分

基于经验数据，我们计算一个综合的入侵风险评分：

```python
# 各因素贡献
weak_score = num_weak_regions * 8        # 弱边界区域（最重要）
breach_score = num_breach_regions * 4    # 突破区域
sii_score = (1 - sii) * 20               # 边界强度
continuity_score = (1 - continuity) * 15 # 连续性
size_score = min(tumor_size / 3, 10)     # 肿瘤大小

invasion_score = weak_score + breach_score + sii_score + continuity_score + size_score
```

### 6.2 分期决策逻辑

```
IF invasion_score >= 55 OR (weak_regions >= 5 AND SII < 0.2):
    → T4 (High confidence)
    
ELIF invasion_score >= 45 OR (weak_regions >= 3 AND continuity < 0.4):
    → T3-T4 or T4 (Medium confidence)
    
ELIF invasion_score >= 35:
    → T3 (Medium confidence)
    
ELIF invasion_score >= 25:
    → T2-T3 (Low-Medium confidence)
    
ELIF invasion_score >= 15:
    → T1-T2 (Medium confidence)
    
ELSE:
    → T1 (Medium confidence)
```

---

## 7. 可视化

### 7.1 风险热图

使用颜色编码显示边界风险：

- **绿色** (#00C853): 低风险，边界清晰
- **黄色** (#FFEB3B): 中等风险
- **橙色** (#FF9800): 较高风险
- **红色** (#F44336): 高风险，可能突破

### 7.2 曲线图

- **边界梯度曲线**: 显示 360° 的梯度强度分布
- **双轨对比曲线**: 显示内外轨强度差异
- **曲率-风险曲线**: 显示曲率和风险的关系

### 7.3 诊断报告

包含：
- 预测分期和置信度
- 三个核心指标 (SII, BCI, CRI)
- 危险区域数量
- 简要解释

---

## 8. API 接口

### 8.1 分析接口

```
POST /analyze
Content-Type: application/json

{
    "patient_id": "1444273",
    "image_name": "Chemo_4MC_1444273 (1).jpg"  // 可选
}
```

### 8.2 响应格式

```json
{
    "success": true,
    "patient_id": "1444273",
    "predicted_stage": "T4",
    "confidence": "High",
    "sii": 0.093,
    "bci": 0.533,
    "cri": 0.928,
    "composite_score": 0.45,
    "morphology": {
        "diameter_mm": 30.1,
        "area_mm2": 709.6,
        "circularity": 0.41,
        "irregularity": 1.35
    },
    "algorithm_details": {
        "num_weak_regions": 7,
        "num_breach_regions": 6,
        "num_high_risk_regions": 9,
        "continuity": 0.214,
        "mean_correlation": -0.067
    },
    "explanation": "High invasion risk (score: 72), 7 weak zones, SII: 0.09",
    "total_danger_regions": 22,
    "visualization_base64": "..."
}
```

---

## 9. 局限性与改进方向

### 9.1 当前局限性

1. **数据集规模**: 测试样本有限，阈值可能需要针对不同数据集调整
2. **T1/T2 区分困难**: 早期肿瘤边界本身可能不清晰（信号弱），导致误判
3. **病理-影像差异**: 术后病理分期（pT）与术前影像学分期（cT）可能存在差异
4. **标注质量依赖**: 算法依赖准确的肿瘤边界标注

### 9.2 改进方向

1. **深度学习融合**: 使用 CNN 提取高级特征，与手工特征融合
2. **多视图分析**: 结合多个切面的信息
3. **临床数据整合**: 结合肿瘤标志物、患者病史等信息
4. **不确定性量化**: 提供概率分布而不是单一预测

---

## 10. 参考文献

1. Sobel, I. (1990). An isotropic 3x3 image gradient operator. *Machine Vision for Three-Dimensional Scenes*.
2. Savitzky, A., & Golay, M. J. (1964). Smoothing and differentiation of data by simplified least squares procedures. *Analytical Chemistry*.
3. Menger, K. (1930). Untersuchungen über allgemeine Metrik. *Mathematische Annalen*.

---

## 附录 A: 参数配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| tolerance_pixels | 8 | 法向采样范围 |
| track_offset | 5 | 双轨偏移距离 |
| window_size | 11 | 局部相关性窗口 |
| pixel_spacing | 0.1 | 像素间距 (mm) |
| scales | [3, 5, 7] | 多尺度 Sobel 核 |
| num_points | 360 | 轮廓采样点数 |

## 附录 B: 指标参考范围

| 指标 | 范围 | T1-T2 典型值 | T3 典型值 | T4 典型值 |
|------|------|-------------|----------|----------|
| SII | 0-1 | > 0.35 | 0.2-0.35 | < 0.2 |
| BCI | 0-1 | > 0.6 | 0.5-0.6 | < 0.5 |
| CRI | 0-1 | > 0.95 | 0.93-0.95 | < 0.93 |
| Danger Zones | 0-30+ | < 8 | 8-15 | > 15 |

**注意**: 以上为参考范围，实际阈值需根据具体数据集校准。
