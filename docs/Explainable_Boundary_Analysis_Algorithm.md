# Explainable Boundary Analysis for Gastric Cancer T-Staging

## A Normal-Sampling Based Serosal Integrity Assessment Algorithm

---

## Abstract

This document presents a novel explainable AI algorithm for assessing gastric cancer T-staging through boundary integrity analysis. The algorithm employs three complementary approaches: (1) Normal-Weighted Gradient Sampling for boundary strength quantification, (2) Bilinear Track Correlation Analysis for tissue homogeneity detection, and (3) Curvature-Gradient Joint Risk Assessment for morphological breach identification. The composite scoring system integrates these metrics with tumor morphology to provide interpretable T-stage predictions.

**Keywords:** Gastric Cancer, T-staging, Explainable AI, Boundary Analysis, Ultrasound Imaging

---

## 1. Introduction

### 1.1 Clinical Background

Gastric cancer T-staging is primarily determined by the depth of tumor invasion:
- **T1**: Tumor invades lamina propria or submucosa
- **T2**: Tumor invades muscularis propria
- **T3**: Tumor penetrates subserosal connective tissue without invasion of visceral peritoneum
- **T4**: Tumor invades serosa (visceral peritoneum) or adjacent structures

The critical distinction between T3 and T4 lies in **serosal integrity** — whether the tumor has breached the outermost boundary.

### 1.2 Problem Formulation

Given:
- A grayscale ultrasound image $I \in \mathbb{R}^{H \times W}$
- A manually annotated tumor contour $\mathcal{C} = \{P_i\}_{i=1}^{N}$

Objective: Assess the probability of serosal breach by analyzing the boundary region.

### 1.3 Core Hypothesis

> **"A well-preserved serosa manifests as a high-gradient boundary separating heterogeneous tissue regions; serosal breach results in gradient attenuation and tissue homogenization across the boundary."**

---

## 2. Mathematical Framework

### 2.1 Notation

| Symbol | Definition |
|--------|------------|
| $I(x,y)$ | Image intensity at pixel $(x,y)$ |
| $\mathcal{C}$ | Tumor contour (closed curve) |
| $P_i = (x_i, y_i)$ | $i$-th contour point |
| $\vec{N}_i$ | Outward normal vector at $P_i$ |
| $\kappa_i$ | Local curvature at $P_i$ |
| $\nabla I$ | Image gradient field |
| $\tau$ | Normal sampling tolerance (pixels) |
| $\delta$ | Track offset distance (pixels) |

### 2.2 Coordinate System

We adopt a **boundary-centric coordinate system** where each contour point $P_i$ defines a local frame:
- **Tangent axis**: $\vec{T}_i$ (along the boundary)
- **Normal axis**: $\vec{N}_i$ (perpendicular, pointing outward)

---

## 3. Preprocessing Pipeline

### 3.1 Contour Extraction and Smoothing

**Input:** JSON annotation with polygon vertices

**Step 1: Polygon to Binary Mask**

$$
M(x,y) = \begin{cases}
1 & \text{if } (x,y) \in \text{Interior}(\mathcal{C}) \\
0 & \text{otherwise}
\end{cases}
$$

**Step 2: Contour Smoothing via Moving Average**

To mitigate annotation jitter while preserving boundary morphology:

$$
\tilde{P}_i = \frac{1}{2k+1} \sum_{j=-k}^{k} P_{(i+j) \mod N}
$$

where $k = 2$ (window half-width), resulting in a 5-point moving average.

**Step 3: Arc-Length Parameterization**

Compute cumulative arc length:

$$
s_i = \sum_{j=1}^{i} \|P_j - P_{j-1}\|_2, \quad s_0 = 0
$$

Total perimeter: $L = s_N$

**Step 4: Uniform Resampling**

Resample to $M = 360$ equidistant points (1° angular resolution):

$$
s^*_m = \frac{m \cdot L}{M}, \quad m = 0, 1, \ldots, M-1
$$

For each target arc length $s^*_m$, find index $j$ such that $s_j \leq s^*_m < s_{j+1}$, then interpolate:

$$
P^*_m = P_j + \frac{s^*_m - s_j}{s_{j+1} - s_j}(P_{j+1} - P_j)
$$

### 3.2 Normal Vector Computation

**Finite Difference Tangent:**

$$
\vec{T}_i = \frac{P_{i+1} - P_{i-1}}{\|P_{i+1} - P_{i-1}\|_2}
$$

**Normal via 90° Rotation:**

$$
\vec{N}_i^{raw} = \begin{pmatrix} 0 & -1 \\ 1 & 0 \end{pmatrix} \vec{T}_i = \begin{pmatrix} -T_{i,y} \\ T_{i,x} \end{pmatrix}
$$

**Outward Orientation Correction:**

Let $\bar{P} = \frac{1}{N}\sum_i P_i$ be the centroid. Ensure normal points outward:

$$
\vec{N}_i = \begin{cases}
-\vec{N}_i^{raw} & \text{if } \vec{N}_i^{raw} \cdot (P_i - \bar{P}) < 0 \\
\vec{N}_i^{raw} & \text{otherwise}
\end{cases}
$$

### 3.3 Curvature Estimation

Using the **Menger curvature** formula for three consecutive points:

$$
\kappa_i = \frac{2 \cdot \det\begin{pmatrix} P_{i+1} - P_i & P_i - P_{i-1} \end{pmatrix}}{\|P_{i+1} - P_i\| \cdot \|P_i - P_{i-1}\| \cdot \|P_{i+1} - P_{i-1}\|}
$$

Equivalently, using the 2D cross product:

$$
\kappa_i = \frac{2 \cdot [(P_i - P_{i-1}) \times (P_{i+1} - P_i)]}{\|P_i - P_{i-1}\| \cdot \|P_{i+1} - P_i\| \cdot (\|P_i - P_{i-1}\| + \|P_{i+1} - P_i\|)}
$$

**Sign Convention:**
- $\kappa_i > 0$: Locally convex (bulging outward) — potential breach site
- $\kappa_i < 0$: Locally concave (indenting inward)

---

## 4. Algorithm 1: Serosal Integrity Index (SII)

### 4.1 Motivation

A intact serosa appears as a **high-gradient boundary** in ultrasound images due to acoustic impedance mismatch between tumor tissue and surrounding fat/peritoneum. Serosal breach causes gradient attenuation.

### 4.2 Gradient Field Computation

**Sobel Operators:**

$$
G_x = \begin{pmatrix} -1 & 0 & 1 \\ -2 & 0 & 2 \\ -1 & 0 & 1 \end{pmatrix} * I, \quad
G_y = \begin{pmatrix} -1 & -2 & -1 \\ 0 & 0 & 0 \\ 1 & 2 & 1 \end{pmatrix} * I
$$

**Gradient Magnitude:**

$$
|\nabla I|(x,y) = \sqrt{G_x(x,y)^2 + G_y(x,y)^2}
$$

**Robust Normalization:**

$$
\hat{G}(x,y) = \frac{|\nabla I|(x,y)}{Q_{99}(|\nabla I|)}
$$

where $Q_{99}$ denotes the 99th percentile (robust to outliers).

### 4.3 Normal-Direction Sampling

For each contour point $P_i$, sample gradient values along the normal direction within tolerance $\tau$:

$$
\mathcal{S}_i = \left\{ \hat{G}(P_i + k \cdot \vec{N}_i) : k \in \{-\tau, \ldots, \tau\} \right\}
$$

**Boundary Strength:** Maximum gradient within the sampling band:

$$
B_i = \max_{k \in [-\tau, \tau]} \hat{G}(P_i + k \cdot \vec{N}_i)
$$

**Rationale:** The tolerance band $\tau = 8$ pixels (~0.8mm at 0.1mm/pixel) accounts for:
1. Annotation imprecision
2. Partial volume effects
3. Boundary irregularities

### 4.4 SII Computation

**Definition:** The Serosal Integrity Index is the **10th percentile** of boundary strengths:

$$
\text{SII} = Q_{10}(\{B_i\}_{i=1}^{N})
$$

**Rationale:** Using the 10th percentile (rather than minimum or mean) provides:
- Robustness to local artifacts
- Sensitivity to systematic boundary weakness
- Focus on the "weakest link" in the boundary chain

### 4.5 Interpretation

| SII Range | Interpretation | Likely T-Stage |
|-----------|----------------|----------------|
| $> 0.35$ | Strong, well-defined boundary | T2 |
| $0.25 - 0.35$ | Moderate boundary definition | T3 |
| $0.15 - 0.25$ | Weak boundary, possible breach | T3-T4 |
| $\leq 0.15$ | Very weak/absent boundary | T4 |

### 4.6 Weak Region Detection

Identify contiguous weak boundary segments:

$$
W_i = \mathbb{1}[B_i < \theta_{weak}], \quad \theta_{weak} = 0.15
$$

Connected components of $\{i : W_i = 1\}$ with length $\geq 5$ points are flagged as **danger zones**.

---

## 5. Algorithm 2: Boundary Correlation Index (BCI)

### 5.1 Motivation

Beyond gradient strength, serosal breach manifests as **tissue homogenization** across the boundary. An intact boundary separates distinct tissue types (tumor vs. fat); breach causes mixing.

### 5.2 Dual-Track Sampling

Construct **inner track** (tumor side) and **outer track** (peritoneal side):

$$
P_i^{in} = P_i - \delta \cdot \vec{N}_i, \quad P_i^{out} = P_i + \delta \cdot \vec{N}_i
$$

where $\delta = 5$ pixels (~0.5mm).

**Windowed Intensity Sampling:**

$$
I_i^{in} = \frac{1}{|W|} \sum_{(dx,dy) \in W} I(P_i^{in} + (dx, dy))
$$

$$
I_i^{out} = \frac{1}{|W|} \sum_{(dx,dy) \in W} I(P_i^{out} + (dx, dy))
$$

where $W = \{-1, 0, 1\}^2$ is a $3 \times 3$ window.

### 5.3 Local Correlation Analysis

For each point $i$, compute Pearson correlation in a sliding window of size $w = 11$:

$$
\rho_i = \frac{\sum_{j \in W_i} (I_j^{in} - \bar{I}^{in})(I_j^{out} - \bar{I}^{out})}{\sqrt{\sum_{j \in W_i} (I_j^{in} - \bar{I}^{in})^2} \cdot \sqrt{\sum_{j \in W_i} (I_j^{out} - \bar{I}^{out})^2}}
$$

where $W_i = \{(i + k) \mod N : k \in \{-5, \ldots, 5\}\}$.

### 5.4 BCI Computation

**Definition:**

$$
\text{BCI} = 1 - \text{clip}\left(\frac{1}{N}\sum_{i=1}^{N} \rho_i, 0, 1\right)
$$

**Interpretation:**
- High correlation ($\rho \to 1$) → Similar tissues on both sides → Possible breach → Low BCI
- Low/negative correlation ($\rho \to 0$ or $< 0$) → Distinct tissues → Intact boundary → High BCI

### 5.5 Breach Region Detection

$$
R_i = \mathbb{1}[\rho_i > 0.5]
$$

Connected high-correlation regions indicate potential breach sites.

---

## 6. Algorithm 3: Curvature Risk Index (CRI)

### 6.1 Motivation

Serosal breach often manifests morphologically as **sharp protrusions** with weak gradients — the tumor "punches through" the serosa creating a convex bulge without a clear boundary.

### 6.2 Normalized Positive Curvature

Focus on convex (outward-bulging) regions:

$$
\kappa_i^+ = \max(\kappa_i, 0)
$$

**Normalization:**

$$
\hat{\kappa}_i = \frac{\kappa_i^+}{Q_{95}(\{\kappa_j^+\}_{j=1}^{N})}
$$

### 6.3 Inverse Gradient (Weakness)

$$
G_i^{inv} = 1 - \text{clip}(B_i, 0, 1)
$$

### 6.4 Joint Risk Score

**Multiplicative Model:**

$$
R_i = \hat{\kappa}_i \cdot G_i^{inv}
$$

**Rationale:** High risk requires BOTH:
1. High curvature (morphological protrusion)
2. Low gradient (absent boundary)

Either alone is insufficient — high curvature with strong gradient is normal anatomy; low gradient in flat regions may be imaging artifact.

### 6.5 Smoothed Risk

Apply moving average to reduce noise:

$$
\tilde{R}_i = \frac{1}{5} \sum_{k=-2}^{2} R_{(i+k) \mod N}
$$

### 6.6 CRI Computation

$$
\text{CRI} = 1 - \frac{1}{N}\sum_{i=1}^{N} \tilde{R}_i
$$

**Interpretation:**
- CRI $\to 1$: No high-risk protrusions
- CRI $\to 0$: Multiple sharp protrusions with weak boundaries

---

## 7. Morphological Features

### 7.1 Size Metrics

| Feature | Formula | Unit |
|---------|---------|------|
| Area | $A = \iint_{\text{Interior}(\mathcal{C})} dx\,dy$ | mm² |
| Perimeter | $L = \oint_{\mathcal{C}} ds$ | mm |
| Equivalent Diameter | $D_{eq} = 2\sqrt{A/\pi}$ | mm |

### 7.2 Shape Metrics

**Circularity (Isoperimetric Quotient):**

$$
C = \frac{4\pi A}{L^2} \in (0, 1]
$$

- $C = 1$: Perfect circle
- $C \to 0$: Highly irregular

**Aspect Ratio:**

Fit minimum enclosing ellipse with semi-axes $a \geq b$:

$$
AR = \frac{a}{b} \geq 1
$$

**Irregularity Index:**

$$
\text{Irreg} = \frac{L}{L_{hull}}
$$

where $L_{hull}$ is the convex hull perimeter.
- $\text{Irreg} = 1$: Convex shape
- $\text{Irreg} > 1$: Non-convex, irregular boundary

**Solidity:**

$$
\text{Sol} = \frac{A}{A_{hull}} \in (0, 1]
$$

---

## 8. Composite Scoring and T-Stage Prediction

### 8.1 Weighted Composite Score

$$
S_{composite} = w_1 \cdot \text{SII} + w_2 \cdot \text{BCI} + w_3 \cdot \text{CRI}
$$

**Default Weights:** $w_1 = 0.5, w_2 = 0.3, w_3 = 0.2$

**Rationale:**
- SII (gradient strength) is the most direct indicator of boundary integrity
- BCI (tissue correlation) provides complementary information
- CRI (morphological risk) captures shape-based features

### 8.2 Size-Stratified Decision Rules

Tumor behavior varies with size; smaller tumors may have inherently lower gradients due to imaging limitations.

**Small Tumors ($D_{eq} < 15$ mm):**
```
IF Circularity > 0.7 AND Irregularity < 1.3:
    IF SII > 0.2: T1-T2 (Medium confidence)
    ELSE: T2-T3 (Low confidence)
ELSE:
    T2-T3 (Low confidence)
```

**Medium Tumors ($15 \leq D_{eq} < 30$ mm):**
```
IF SII > 0.35: T2 (Medium confidence)
ELIF SII > 0.25: T3 (Medium confidence)
ELIF SII > 0.15: T3-T4 (Medium confidence)
ELSE: T4 (High confidence)
```

**Large Tumors ($30 \leq D_{eq} < 50$ mm):**
```
IF SII > 0.30: T3 (Medium confidence)
ELIF SII > 0.20: T3-T4 (Medium confidence)
ELSE: T4 (High confidence)
```

**Very Large Tumors ($D_{eq} \geq 50$ mm):**
```
IF SII > 0.25: T3-T4 (Medium confidence)
ELSE: T4 (High confidence)
```

### 8.3 Danger Zone Modifier

$$
N_{danger} = N_{weak} + N_{breach} + N_{highRisk}
$$

If $N_{danger} \geq 5$ and current prediction is not T4, upgrade by one level.

---

## 9. Validation Considerations

### 9.1 Ground Truth

The gold standard for T-staging is **postoperative pathological examination** (pT stage).

### 9.2 Performance Metrics

- **Accuracy**: Overall correct classification rate
- **Sensitivity/Specificity**: Per-stage detection rates
- **Cohen's Kappa**: Agreement accounting for chance
- **Weighted Kappa**: Penalizing distant misclassifications more heavily

### 9.3 Known Limitations

1. **Annotation Dependency**: Algorithm assumes accurate tumor delineation
2. **Imaging Quality**: Low-resolution or noisy images degrade gradient estimation
3. **Pixel Spacing Assumption**: Default 0.1 mm/pixel may not match all devices
4. **Early-Stage Tumors**: Small T1 tumors may lack sufficient contrast
5. **Validation Gap**: Thresholds derived empirically, require prospective validation

---

## 10. Implementation Details

### 10.1 Computational Complexity

| Component | Time Complexity | Space Complexity |
|-----------|-----------------|------------------|
| Contour Smoothing | $O(N)$ | $O(N)$ |
| Normal Computation | $O(N)$ | $O(N)$ |
| Gradient Field | $O(HW)$ | $O(HW)$ |
| SII Sampling | $O(N \cdot \tau)$ | $O(N)$ |
| BCI Correlation | $O(N \cdot w)$ | $O(N)$ |
| CRI Computation | $O(N)$ | $O(N)$ |

**Total:** $O(HW + N \cdot \max(\tau, w))$ where typically $N = 360, \tau = 8, w = 11$.

### 10.2 Parameter Sensitivity

| Parameter | Default | Sensitivity | Notes |
|-----------|---------|-------------|-------|
| $\tau$ (tolerance) | 8 px | Medium | Larger values more robust but less precise |
| $\delta$ (track offset) | 5 px | High | Must be < typical boundary width |
| $w$ (window size) | 11 | Low | Odd values only; affects smoothness |
| $\theta_{weak}$ | 0.15 | High | Critical threshold for breach detection |

---

## 11. API Specification

### 11.1 Request

```http
POST /api/analyze
Content-Type: application/json

{
  "patient_id": "string",
  "image_name": "string (optional)"
}
```

### 11.2 Response Schema

```json
{
  "success": "boolean",
  "patient_id": "string",
  "predicted_stage": "T1-T2 | T2 | T2-T3 | T3 | T3-T4 | T4",
  "confidence": "Low | Medium | High",
  "metrics": {
    "sii": "float [0,1]",
    "bci": "float [0,1]",
    "cri": "float [0,1]",
    "composite_score": "float [0,1]"
  },
  "morphology": {
    "diameter_mm": "float",
    "area_mm2": "float",
    "circularity": "float [0,1]",
    "irregularity": "float [1,∞)"
  },
  "danger_zones": {
    "weak_regions": "int",
    "breach_regions": "int",
    "high_risk_regions": "int",
    "total": "int"
  },
  "explanation": "string (natural language)",
  "visualization_base64": "string (PNG image)"
}
```

---

## 12. Future Directions

1. **Deep Learning Integration**: Use CNN features to augment handcrafted metrics
2. **Multi-Scale Analysis**: Analyze boundary at multiple resolutions
3. **Uncertainty Quantification**: Provide confidence intervals, not point estimates
4. **Longitudinal Tracking**: Monitor boundary changes over time
5. **Multi-Modal Fusion**: Integrate CT/MRI findings

---

## References

1. Sobel, I. & Feldman, G. (1968). A 3x3 isotropic gradient operator for image processing. *Stanford Artificial Intelligence Project*.
2. Canny, J. (1986). A computational approach to edge detection. *IEEE TPAMI*, 8(6), 679-698.
3. Menger, K. (1930). Untersuchungen über allgemeine Metrik. *Mathematische Annalen*, 103(1), 466-501.
4. AJCC Cancer Staging Manual, 8th Edition (2017). *American Joint Committee on Cancer*.
5. Japanese Gastric Cancer Association (2021). Japanese Classification of Gastric Carcinoma, 15th Edition.

---

## Appendix A: Derivation of Menger Curvature

For three points $P_{i-1}, P_i, P_{i+1}$, the circumradius $R$ of the triangle they form satisfies:

$$
R = \frac{|P_{i+1} - P_i| \cdot |P_i - P_{i-1}| \cdot |P_{i+1} - P_{i-1}|}{4 \cdot \text{Area}(\triangle)}
$$

The signed area is:

$$
\text{Area} = \frac{1}{2} [(P_i - P_{i-1}) \times (P_{i+1} - P_i)]
$$

Curvature $\kappa = 1/R$, yielding the formula in Section 3.3.

---

## Appendix B: Visualization Legend

| Color | Meaning |
|-------|---------|
| Green | Strong boundary ($B_i > 0.3$) |
| Yellow | Moderate boundary ($0.15 < B_i \leq 0.3$) |
| Red | Weak boundary ($B_i \leq 0.15$) |
| Blue (inner track) | Tumor-side intensity |
| Orange (outer track) | Peritoneal-side intensity |

---

*Document Version: 2.0*  
*Last Updated: December 2024*  
*Authors: Research Team, Fujian Union Hospital*
