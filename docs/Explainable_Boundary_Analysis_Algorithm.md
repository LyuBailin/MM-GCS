# Explainable Boundary Analysis Algorithm

## 边界完整性分析算法技术文档

### 1. 概述

本系统基于**法向采样分析**的思路，通过验证肿瘤边界线是"实墙(T3)"还是"漏风的墙(T4)"来辅助胃癌T分期。核心思想是：精细的标注已经勾勒出肿瘤边界，算法只需验证这条边界线两侧2-3mm的狭长地带是否存在突破。

### 2. 系统架构

```
┌─────────────────────────────────────────────────────────────────┐
│                    输入层 (Input Layer)                          │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │  超声图像     │  │  标注JSON    │  │  参数配置     │          │
│  │  (Grayscale) │  │  (Contour)   │  │  (Config)    │          │
│  └──────────────┘  └──────────────┘  └──────────────┘          │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                   预处理层 (Preprocessing)                       │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │  轮廓平滑     │  │  法向量计算   │  │  曲率计算     │          │
│  │  (Smoothing) │  │  (Normals)   │  │  (Curvature) │          │
│  └──────────────┘  └──────────────┘  └──────────────┘          │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                   算法层 (Algorithm Layer)                       │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  Algorithm 1: Normal-Weighted Gradient Analysis (SII)    │  │
│  │  法向高斯加权梯度法 - 检测边界强度                          │  │
│  └──────────────────────────────────────────────────────────┘  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  Algorithm 2: Bilinear Boundary Correlation (BCI)        │  │
│  │  双线性边界相关性分析 - 检测内外同质化                       │  │
│  └──────────────────────────────────────────────────────────┘  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  Algorithm 3: Curvature-Intensity Joint Detection (CRI)  │  │
│  │  曲率-亮度联合检测 - 检测突破点形态                         │  │
│  └──────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                   融合层 (Fusion Layer)                          │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  Composite Score = 0.5×SII + 0.3×BCI + 0.2×CRI           │  │
│  │  + 形态学特征修正 (Morphology Correction)                  │  │
│  └──────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                   输出层 (Output Layer)                          │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │  T分期预测    │  │  置信度      │  │  可视化图    │          │
│  │  (T-Stage)   │  │  (Confidence)│  │  (Heatmap)   │          │
│  └──────────────┘  └──────────────┘  └──────────────┘          │
└─────────────────────────────────────────────────────────────────┘
```

---

### 3. 预处理阶段

#### 3.1 轮廓平滑 (Contour Smoothing)

从JSON标注提取轮廓点后，使用移动平均进行轻微平滑，消除手抖造成的锯齿，但保持整体形状。

**移动平均公式：**

$$
\bar{x}_i = \frac{1}{w} \sum_{j=-\lfloor w/2 \rfloor}^{\lfloor w/2 \rfloor} x_{i+j}
$$

其中：
- $w = 5$ 为窗口大小
- $x_i$ 为原始坐标
- $\bar{x}_i$ 为平滑后坐标

#### 3.2 均匀重采样 (Uniform Resampling)

将轮廓均匀重采样为360个点，确保每个采样点间距一致。

**累积弧长计算：**

$$
L_i = \sum_{j=1}^{i} \sqrt{(x_j - x_{j-1})^2 + (y_j - y_{j-1})^2}
$$

**重采样插值：**

$$
P_{target} = P_{idx} \cdot (1 - t) + P_{idx+1} \cdot t
$$

其中 $t = \frac{L_{target} - L_{idx}}{L_{idx+1} - L_{idx}}$

#### 3.3 法向量计算 (Normal Vector Computation)

对每个轮廓点计算外法线方向：

**切线方向：**

$$
\vec{T}_i = P_{i+1} - P_{i-1}
$$

**法线方向（切线旋转90°）：**

$$
\vec{N}_i = \frac{(-T_{i,y}, T_{i,x})}{|\vec{T}_i|}
$$

**方向校正（确保指向外侧）：**

$$
\vec{N}_i = \begin{cases}
-\vec{N}_i & \text{if } \vec{N}_i \cdot (\text{centroid} - P_i) > 0 \\
\vec{N}_i & \text{otherwise}
\end{cases}
$$

#### 3.4 曲率计算 (Curvature Computation)

使用三点法计算局部曲率：

$$
\kappa_i = \frac{2 \cdot (\vec{v}_1 \times \vec{v}_2)}{|\vec{v}_1| \cdot |\vec{v}_2| \cdot (|\vec{v}_1| + |\vec{v}_2|)}
$$

其中：
- $\vec{v}_1 = P_i - P_{i-1}$
- $\vec{v}_2 = P_{i+1} - P_i$
- $\times$ 表示二维叉积（标量）

**曲率含义：**
- $\kappa > 0$：凸向外（可能是突破点）
- $\kappa < 0$：凹向内

---

### 4. 核心算法

#### 4.1 算法一：法向高斯加权梯度法 (Normal-Weighted Gradient Analysis)

**目的：** 检测边界线的梯度强度，梯度强 = 边界清晰（T3），梯度弱 = 边界模糊（T4）

**步骤：**

1. **计算梯度图** (Sobel算子)：

$$
G_x = \text{Sobel}(I, x), \quad G_y = \text{Sobel}(I, y)
$$

$$
G_{mag} = \sqrt{G_x^2 + G_y^2}
$$

2. **归一化梯度：**

$$
G_{norm} = \frac{G_{mag}}{\text{percentile}_{99}(G_{mag})}
$$

3. **法向采样：** 对每个轮廓点 $P_i$，沿法线方向采样 $\pm \tau$ 像素范围（$\tau = 8$ 像素）

$$
S_{i,k} = G_{norm}(P_i + k \cdot \vec{N}_i), \quad k \in [-\tau, \tau]
$$

4. **最大梯度值：**

$$
\text{BoundaryStrength}_i = \max_{k \in [-\tau, \tau]} S_{i,k}
$$

5. **SII (Serosal Integrity Index) 计算：**

$$
\text{SII} = \text{percentile}_{10}(\text{BoundaryStrength})
$$

**SII 解释：**
- SII > 0.35：边界清晰，倾向T2
- 0.25 < SII ≤ 0.35：边界一般，倾向T3
- 0.15 < SII ≤ 0.25：边界较弱，可能浆膜侵犯
- SII ≤ 0.15：边界模糊，高度怀疑T4

**弱边界区域检测：**

$$
\text{WeakMask}_i = \begin{cases}
1 & \text{if BoundaryStrength}_i < 0.15 \\
0 & \text{otherwise}
\end{cases}
$$

---

#### 4.2 算法二：双线性边界相关性分析 (Bilinear Boundary Correlation)

**目的：** 检测边界内外的相似性。T3时内外组织差异大（肿瘤 vs 脂肪），T4时内外相似（肿瘤突破）

**步骤：**

1. **建立双轨：** 对每个轮廓点建立内轨（肿瘤侧）和外轨（脂肪侧）

$$
P_{inner,i} = P_i - \delta \cdot \vec{N}_i, \quad P_{outer,i} = P_i + \delta \cdot \vec{N}_i
$$

其中 $\delta = 5$ 像素为轨道偏移距离

2. **窗口采样：** 使用 $3 \times 3$ 窗口采样平均值

$$
I_{inner,i} = \text{mean}(I[P_{inner,i} \pm 1])
$$

$$
I_{outer,i} = \text{mean}(I[P_{outer,i} \pm 1])
$$

3. **差异计算：**

$$
\text{Diff}_i = |I_{outer,i} - I_{inner,i}|
$$

4. **局部相关性：** 使用滑动窗口（$w = 11$）计算Pearson相关系数

$$
\rho_i = \frac{\text{Cov}(I_{inner}^{local}, I_{outer}^{local})}{\sigma_{inner}^{local} \cdot \sigma_{outer}^{local}}
$$

5. **BCI (Boundary Correlation Index) 计算：**

$$
\text{BCI} = 1 - \text{clip}(\bar{\rho}, 0, 1)
$$

**BCI 解释：**
- BCI 高（接近1）：内外差异大，边界完整
- BCI 低（接近0）：内外相似，可能突破

**突破区域检测：**

$$
\text{BreachMask}_i = \begin{cases}
1 & \text{if } \rho_i > 0.5 \\
0 & \text{otherwise}
\end{cases}
$$

---

#### 4.3 算法三：曲率-梯度联合检测 (Curvature-Intensity Joint Detection)

**目的：** 检测形态学特征。高曲率（尖锐突起）+ 低梯度（无边界墙）= T4突破

**步骤：**

1. **归一化正曲率：**

$$
\kappa_{norm,i} = \frac{\max(\kappa_i, 0)}{\text{percentile}_{95}(\max(\kappa, 0))}
$$

2. **梯度反转：**

$$
G_{inv,i} = 1 - \text{clip}(\text{BoundaryStrength}_i, 0, 1)
$$

3. **联合风险分数：**

$$
\text{Risk}_i = \kappa_{norm,i} \times G_{inv,i}
$$

4. **平滑处理：**

$$
\text{Risk}_{smooth} = \text{MovingAverage}(\text{Risk}, w=5)
$$

5. **CRI (Curvature Risk Index) 计算：**

$$
\text{CRI} = 1 - \bar{\text{Risk}}_{smooth}
$$

**CRI 解释：**
- CRI 高（接近1）：形态正常，无突破特征
- CRI 低（接近0）：存在尖锐突起伴低梯度，可能突破

---

### 5. 形态学特征

#### 5.1 基本几何特征

| 特征 | 公式 | 含义 |
|------|------|------|
| **面积** | $A = \text{ContourArea}$ | 肿瘤大小 |
| **周长** | $P = \text{ArcLength}$ | 边界长度 |
| **等效直径** | $D_{eq} = \sqrt{\frac{4A}{\pi}}$ | 假设圆形时的直径 |
| **圆度** | $C = \frac{4\pi A}{P^2}$ | 形状规则度 (1=圆形) |
| **长短轴比** | $R = \frac{a_{major}}{a_{minor}}$ | 椭圆拟合后的长短轴比 |

#### 5.2 边界不规则度

$$
\text{Irregularity} = \frac{P_{actual}}{P_{convex hull}}
$$

- 接近1：边界规则
- 远大于1：边界不规则

#### 5.3 实心度

$$
\text{Solidity} = \frac{A_{actual}}{A_{convex hull}}
$$

---

### 6. 综合评分与分期

#### 6.1 综合分数

$$
\text{CompositeScore} = 0.5 \times \text{SII} + 0.3 \times \text{BCI} + 0.2 \times \text{CRI}
$$

#### 6.2 分期决策树

```
                    ┌─────────────────┐
                    │  肿瘤大小判断   │
                    └────────┬────────┘
                             │
        ┌────────────────────┼────────────────────┐
        │                    │                    │
        ▼                    ▼                    ▼
   Ø < 15mm            15-30mm             30-50mm            > 50mm
   (小肿瘤)            (中等)              (较大)              (巨大)
        │                    │                    │                │
        ▼                    ▼                    ▼                ▼
   ┌─────────┐        ┌─────────┐        ┌─────────┐        ┌─────────┐
   │形状规则?│        │SII判断  │        │SII判断  │        │SII判断  │
   └────┬────┘        └────┬────┘        └────┬────┘        └────┬────┘
        │                  │                  │                  │
   ┌────┴────┐       ┌─────┴─────┐      ┌─────┴─────┐      ┌─────┴─────┐
   │         │       │           │      │           │      │           │
  Yes       No    >0.35    0.25-0.35  >0.3      ≤0.2     >0.25      ≤0.25
   │         │       │           │      │           │      │           │
   ▼         ▼       ▼           ▼      ▼           ▼      ▼           ▼
 T1/T2    T2-T3     T2          T3     T3          T4    T3-T4        T4
```

#### 6.3 危险区域修正

$$
\text{TotalDangerRegions} = N_{weak} + N_{breach} + N_{highRisk}
$$

如果 $\text{TotalDangerRegions} \geq 5$ 且当前预测非T4，则提高分期。

---

### 7. 参数配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `tolerance_pixels` | 8 | 法向采样容错范围（像素） |
| `track_offset` | 5 | 双轨偏移距离（像素） |
| `window_size` | 11 | 局部分析窗口大小 |
| `pixel_spacing` | 0.1 | mm/pixel 转换系数 |
| `weak_threshold` | 0.15 | 弱边界梯度阈值 |
| `high_corr_threshold` | 0.5 | 高相关性阈值 |

---

### 8. API 接口

#### 8.1 分析请求

```http
POST /analyze
Content-Type: application/json

{
  "patient_id": "Surgery_3M_1091664",
  "image_name": "Surgery_3M_1091664 (1).jpg"
}
```

#### 8.2 响应结构

```json
{
  "success": true,
  "patient_id": "Surgery_3M_1091664",
  "predicted_stage": "T4",
  "confidence": "Medium",
  "sii": 0.17,
  "bci": 1.0,
  "cri": 0.85,
  "composite_score": 0.554,
  "morphology": {
    "diameter_mm": 25.3,
    "area_mm2": 503.2,
    "circularity": 0.72,
    "irregularity": 1.15
  },
  "explanation": "中等肿瘤(Ø25.3mm)，边界较弱(SII:0.17)，可能浆膜侵犯",
  "total_danger_regions": 14,
  "visualization_base64": "..."
}
```

---

### 9. 可视化输出

系统生成的可视化图包含：

1. **Risk Map (T-Stage)**: 边界强度热图，绿色=强边界，红色=弱边界
2. **Gradient (SII)**: 梯度强度分布
3. **Inner-Outer Diff**: 内外轨差异图
4. **Boundary Gradient**: 沿边界的梯度曲线
5. **Bilinear Tracks**: 内外轨亮度曲线对比
6. **Diagnosis Summary**: 诊断摘要框

---

### 10. 局限性

1. **依赖标注质量**：算法假设标注准确勾勒肿瘤边界
2. **超声图像质量**：低质量图像可能导致梯度计算不准确
3. **像素间距假设**：默认 0.1 mm/pixel，不同设备可能不同
4. **早期肿瘤**：小肿瘤可能在暗区，梯度天然较低

---

### 11. 参考文献

1. Sobel, I. (1968). A 3x3 isotropic gradient operator for image processing.
2. Canny, J. (1986). A computational approach to edge detection. IEEE TPAMI.
3. AJCC Cancer Staging Manual, 8th Edition (2017). Gastric Cancer T-staging criteria.

---

*Document Version: 1.0*
*Last Updated: 2024*

