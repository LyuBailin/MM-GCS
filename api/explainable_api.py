"""
可解释性分析 API 服务 V2
Explainable Analysis API Service V2

基于 V4 版本的边界分析算法，提供更专业的可视化

启动方式:
    uvicorn explainable_api:app --reload --port 8001

或者:
    python explainable_api.py
"""

import os
import sys
import json
import base64
from pathlib import Path
from typing import Optional
from io import BytesIO

import numpy as np
import cv2
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# 添加父目录到路径，以便导入 scripts 模块
sys.path.insert(0, str(Path(__file__).parent.parent))
from scripts.explainable_features_v4 import ExplainableFeatureExtractorV4

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patches as mpatches


app = FastAPI(
    title="Gastric Cancer Explainable AI API V2",
    description="可解释性 AI 分析接口 - 基于多尺度法向梯度的边界验证算法 V4",
    version="2.0.0"
)

# CORS 配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境应该限制
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 初始化特征提取器 V4
extractor = ExplainableFeatureExtractorV4(
    tolerance_pixels=8,
    track_offset=5,
    window_size=11,
    pixel_spacing=0.1,
    multi_scale=True,
    scales=[3, 5, 7]
)

# 数据目录
BASE_DIR = Path(__file__).parent.parent / "Gastric_Cancer_Dataset"
IMAGES_DIR = BASE_DIR / "images"
ANNOTATIONS_DIR = BASE_DIR / "annotations"


class AnalysisRequest(BaseModel):
    """分析请求"""
    patient_id: str
    image_name: Optional[str] = None


class MorphologyData(BaseModel):
    """形态学数据"""
    diameter_mm: Optional[float] = None
    area_mm2: Optional[float] = None
    circularity: Optional[float] = None
    irregularity: Optional[float] = None
    aspect_ratio: Optional[float] = None


class AlgorithmDetails(BaseModel):
    """算法详细结果"""
    num_weak_regions: int = 0
    num_breach_regions: int = 0
    num_high_risk_regions: int = 0
    continuity: float = 0.0
    mean_correlation: float = 0.0


class AnalysisResponse(BaseModel):
    """分析响应"""
    success: bool
    patient_id: str
    predicted_stage: Optional[str] = None
    confidence: Optional[str] = None
    sii: Optional[float] = None
    bci: Optional[float] = None
    cri: Optional[float] = None
    composite_score: Optional[float] = None
    invasion_score: Optional[float] = None
    morphology: Optional[MorphologyData] = None
    algorithm_details: Optional[AlgorithmDetails] = None
    explanation: Optional[str] = None
    total_danger_regions: Optional[int] = None
    visualization_base64: Optional[str] = None
    error: Optional[str] = None


def generate_visualization_base64(
    image: np.ndarray,
    gray: np.ndarray,
    contour: np.ndarray,
    result1: dict,
    result2: dict,
    result3: dict,
    results: dict
) -> str:
    """生成专业的可视化图像并返回 base64 编码"""
    
    # 设置专业配色
    plt.style.use('dark_background')
    
    # 自定义颜色映射
    risk_colors = ['#00C853', '#FFEB3B', '#FF9800', '#F44336']  # 绿-黄-橙-红
    risk_cmap = LinearSegmentedColormap.from_list('risk', risk_colors, N=256)
    
    fig = plt.figure(figsize=(16, 10), facecolor='#0a0a0a')
    
    # 主标题颜色
    stage = results['predicted_t_stage']
    stage_color = '#F44336' if 'T4' in stage else '#FF9800' if 'T3' in stage else '#4CAF50'
    
    fig.suptitle(
        f"Boundary Integrity Analysis: {stage} ({results['confidence']})",
        fontsize=14, fontweight='bold', color=stage_color, y=0.98
    )
    
    # ============ 第一行：三个主要可视化 ============
    
    strengths = result1['boundary_strengths']
    diffs = result2['diff_values']
    risks = result3['constrained_risk']
    diff_max = np.percentile(diffs, 95) if len(diffs) > 0 else 1
    
    # 1. 综合风险热图
    ax1 = fig.add_subplot(2, 3, 1)
    ax1.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    
    combined_risk = (1 - strengths) * 0.6 + risks * 0.4
    
    for i in range(len(contour) - 1):
        risk = combined_risk[i]
        color = risk_cmap(risk)
        ax1.plot([contour[i, 0], contour[i+1, 0]], 
                [contour[i, 1], contour[i+1, 1]], 
                color=color, linewidth=3, solid_capstyle='round')
    
    # 标注危险区域
    for region in result1['weak_regions']:
        mid = (region['start'] + region['end']) // 2
        if mid < len(contour):
            ax1.scatter(contour[mid, 0], contour[mid, 1], 
                       c='red', s=80, marker='x', linewidths=2, zorder=10)
    
    ax1.set_title(f'Risk Map - {stage}', fontsize=11, color='white', pad=10)
    ax1.axis('off')
    
    # 图例
    legend_elements = [
        mpatches.Patch(facecolor='#00C853', label='Low Risk'),
        mpatches.Patch(facecolor='#FFEB3B', label='Medium'),
        mpatches.Patch(facecolor='#F44336', label='High Risk'),
    ]
    ax1.legend(handles=legend_elements, loc='upper right', fontsize=8, 
              facecolor='#1a1a1a', edgecolor='#333')
    
    # 2. 梯度强度图
    ax2 = fig.add_subplot(2, 3, 2)
    ax2.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    
    for i in range(len(contour) - 1):
        strength = strengths[i]
        color = risk_cmap(1 - strength)
        ax2.plot([contour[i, 0], contour[i+1, 0]], 
                [contour[i, 1], contour[i+1, 1]], 
                color=color, linewidth=2.5)
    
    ax2.set_title(f'Gradient (SII: {results["sii"]:.2f})', fontsize=11, color='white', pad=10)
    ax2.axis('off')
    
    # 3. 曲率风险图
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    
    for i in range(len(contour) - 1):
        risk = risks[i]
        color = risk_cmap(np.clip(risk * 2, 0, 1))
        ax3.plot([contour[i, 0], contour[i+1, 0]], 
                [contour[i, 1], contour[i+1, 1]], 
                color=color, linewidth=2.5)
    
    ax3.set_title(f'Curvature Risk (CRI: {results["cri"]:.2f})', fontsize=11, color='white', pad=10)
    ax3.axis('off')
    
    # ============ 第二行：曲线图和报告 ============
    
    angles = np.linspace(0, 360, len(strengths), endpoint=False)
    
    # 4. 边界强度曲线
    ax4 = fig.add_subplot(2, 3, 4)
    ax4.fill_between(angles, strengths, alpha=0.3, color='#2196F3')
    ax4.plot(angles, strengths, color='#2196F3', linewidth=1.5, label='Boundary Strength')
    ax4.axhline(y=result1['adaptive_threshold'], color='#F44336', linestyle='--', 
               alpha=0.8, linewidth=1.5, label=f'Threshold ({result1["adaptive_threshold"]:.2f})')
    ax4.axhline(y=results['sii'], color='#4CAF50', linestyle=':', 
               alpha=0.8, linewidth=1.5, label=f'SII ({results["sii"]:.2f})')
    
    # 标记弱区域
    for region in result1['weak_regions']:
        ax4.axvspan(region['start'], region['end'], alpha=0.3, color='#F44336')
    
    ax4.set_xlabel('Angle (degrees)', fontsize=10, color='#888')
    ax4.set_ylabel('Gradient Strength', fontsize=10, color='#888')
    ax4.set_title('Boundary Gradient', fontsize=11, color='white', pad=10)
    ax4.legend(fontsize=8, loc='upper right', facecolor='#1a1a1a', edgecolor='#333')
    ax4.set_xlim(0, 360)
    ax4.set_ylim(0, 1)
    ax4.grid(True, alpha=0.2, color='#444')
    ax4.tick_params(colors='#888')
    ax4.set_facecolor('#0d0d0d')
    
    # 5. 双轨曲线
    ax5 = fig.add_subplot(2, 3, 5)
    ax5.plot(angles, result2['inner_values'], color='#2196F3', alpha=0.8, 
            linewidth=1.5, label='Inner')
    ax5.plot(angles, result2['outer_values'], color='#FF9800', alpha=0.8, 
            linewidth=1.5, label='Outer')
    ax5.fill_between(angles, result2['inner_values'], result2['outer_values'], 
                    alpha=0.2, color='#4CAF50')
    
    ax5.set_xlabel('Angle (degrees)', fontsize=10, color='#888')
    ax5.set_ylabel('Intensity', fontsize=10, color='#888')
    ax5.set_title('Bilinear Tracks', fontsize=11, color='white', pad=10)
    ax5.legend(fontsize=8, loc='upper right', facecolor='#1a1a1a', edgecolor='#333')
    ax5.set_xlim(0, 360)
    ax5.grid(True, alpha=0.2, color='#444')
    ax5.tick_params(colors='#888')
    ax5.set_facecolor('#0d0d0d')
    
    # 6. 诊断报告
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis('off')
    ax6.set_facecolor('#0d0d0d')
    
    morph = results.get('morphology', {})
    
    # 构建报告
    report_lines = [
        ('DIAGNOSIS SUMMARY', 'title'),
        ('-' * 32, 'line'),
        (f'Predicted: {stage}', 'result'),
        (f'Confidence: {results["confidence"]}', 'normal'),
        ('', 'space'),
        ('METRICS:', 'header'),
        ('-' * 32, 'line'),
        (f'  SII (Gradient):   {results["sii"]:.3f}', 'metric'),
        (f'  BCI (Boundary):   {results["bci"]:.3f}', 'metric'),
        (f'  CRI (Curvature):  {results["cri"]:.3f}', 'metric'),
        ('', 'space'),
        (f'Danger Zones: {results["total_danger_regions"]}', 'warning' if results["total_danger_regions"] > 10 else 'normal'),
        ('', 'space'),
        ('-' * 32, 'line'),
        (results['explanation'][:60] + '...', 'explanation'),
    ]
    
    y_pos = 0.95
    for text, style in report_lines:
        if style == 'title':
            ax6.text(0.05, y_pos, text, transform=ax6.transAxes, fontsize=12, 
                    fontweight='bold', color='white', fontfamily='monospace')
        elif style == 'line':
            ax6.text(0.05, y_pos, text, transform=ax6.transAxes, fontsize=9, 
                    color='#444', fontfamily='monospace')
        elif style == 'result':
            ax6.text(0.05, y_pos, text, transform=ax6.transAxes, fontsize=14, 
                    fontweight='bold', color=stage_color, fontfamily='monospace')
        elif style == 'header':
            ax6.text(0.05, y_pos, text, transform=ax6.transAxes, fontsize=10, 
                    fontweight='bold', color='#888', fontfamily='monospace')
        elif style == 'metric':
            ax6.text(0.05, y_pos, text, transform=ax6.transAxes, fontsize=10, 
                    color='#aaa', fontfamily='monospace')
        elif style == 'warning':
            ax6.text(0.05, y_pos, text, transform=ax6.transAxes, fontsize=10, 
                    color='#F44336', fontfamily='monospace')
        elif style == 'explanation':
            ax6.text(0.05, y_pos, text, transform=ax6.transAxes, fontsize=9, 
                    color='#888', fontfamily='monospace', wrap=True)
        elif style == 'space':
            pass
        else:
            ax6.text(0.05, y_pos, text, transform=ax6.transAxes, fontsize=10, 
                    color='#888', fontfamily='monospace')
        y_pos -= 0.06
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    # 保存到内存
    buf = BytesIO()
    plt.savefig(buf, format='png', dpi=120, bbox_inches='tight', 
               facecolor='#0a0a0a', edgecolor='none')
    plt.close(fig)
    buf.seek(0)
    
    # 转换为 base64
    return base64.b64encode(buf.read()).decode('utf-8')


@app.get("/")
async def root():
    """API 根路径"""
    return {
        "message": "Gastric Cancer Explainable AI API V2",
        "version": "2.0.0",
        "algorithm": "Multi-scale Normal Gradient Analysis V4",
        "endpoints": {
            "/analyze": "POST - 执行可解释性分析",
            "/patients": "GET - 获取可用患者列表",
            "/health": "GET - 健康检查"
        }
    }


@app.get("/health")
async def health_check():
    """健康检查"""
    return {"status": "healthy", "version": "2.0.0"}


@app.get("/patients")
async def list_patients():
    """获取可用患者列表"""
    if not IMAGES_DIR.exists():
        raise HTTPException(status_code=500, detail="Images directory not found")
    
    # 获取所有 jpg 文件
    images = list(IMAGES_DIR.glob("*.jpg"))
    
    # 按患者 ID 分组
    patients = {}
    for img in images:
        name = img.stem
        parts = name.split('_')
        if len(parts) >= 3:
            patient_id = parts[2].split(' ')[0]
            t_stage = parts[1][0] if parts[1][0].isdigit() else '?'
            
            if patient_id not in patients:
                patients[patient_id] = {
                    'id': patient_id,
                    't_stage': f'T{t_stage}',
                    'type': parts[0],
                    'images': []
                }
            patients[patient_id]['images'].append(name + '.jpg')
    
    return list(patients.values())


@app.post("/analyze", response_model=AnalysisResponse)
async def analyze_patient(request: AnalysisRequest):
    """
    执行可解释性分析 (V4 算法)
    
    Args:
        request: 包含 patient_id 和可选的 image_name
        
    Returns:
        分析结果，包括预测分期、各项指标和可视化图像
    """
    try:
        # 查找图像文件
        if request.image_name:
            image_path = IMAGES_DIR / request.image_name
            json_name = request.image_name.replace('.jpg', '.json')
        else:
            pattern = f"*_{request.patient_id}*.jpg"
            matches = list(IMAGES_DIR.glob(pattern))
            if not matches:
                return AnalysisResponse(
                    success=False,
                    patient_id=request.patient_id,
                    error=f"No images found for patient {request.patient_id}"
                )
            image_path = matches[0]
            json_name = image_path.stem + '.json'
        
        json_path = ANNOTATIONS_DIR / json_name
        
        # 检查文件存在
        if not image_path.exists():
            return AnalysisResponse(
                success=False,
                patient_id=request.patient_id,
                error=f"Image not found: {image_path.name}"
            )
        
        if not json_path.exists():
            return AnalysisResponse(
                success=False,
                patient_id=request.patient_id,
                error=f"Annotation not found: {json_path.name}"
            )
        
        # 使用 V4 提取器进行分析
        results = extractor.analyze_image(
            str(image_path),
            str(json_path),
            visualize=False  # 我们自己生成可视化
        )
        
        # 加载图像用于可视化
        image = cv2.imread(str(image_path))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # 重新获取轮廓用于可视化
        points, image_size = extractor.load_annotation(str(json_path))
        mask = extractor.create_mask_from_points(points, image_size)
        contour = extractor.get_smooth_contour(mask, num_points=360)
        
        # 提取结果
        morphology = results['morphology']
        result1 = results['algorithm1']
        result2 = results['algorithm2']
        result3 = results['algorithm3']
        
        morphology_data = MorphologyData(
            diameter_mm=morphology['equivalent_diameter_mm'],
            area_mm2=morphology['area_mm2'],
            circularity=morphology['circularity'],
            irregularity=morphology['irregularity'],
            aspect_ratio=morphology['aspect_ratio']
        )
        
        algorithm_details = AlgorithmDetails(
            num_weak_regions=result1['num_weak_regions'],
            num_breach_regions=result2['num_breach_regions'],
            num_high_risk_regions=result3['num_high_risk_regions'],
            continuity=result1['continuity'],
            mean_correlation=result2['mean_correlation']
        )
        
        # 生成可视化
        viz_base64 = generate_visualization_base64(
            image, gray, contour, result1, result2, result3, results
        )
        
        return AnalysisResponse(
            success=True,
            patient_id=request.patient_id,
            predicted_stage=results['predicted_t_stage'],
            confidence=results['confidence'],
            sii=results['sii'],
            bci=results['bci'],
            cri=results['cri'],
            composite_score=results['composite_score'],
            morphology=morphology_data,
            algorithm_details=algorithm_details,
            explanation=results['explanation'],
            total_danger_regions=results['total_danger_regions'],
            visualization_base64=viz_base64
        )
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return AnalysisResponse(
            success=False,
            patient_id=request.patient_id,
            error=str(e)
        )


if __name__ == "__main__":
    import uvicorn
    print("Starting Explainable AI API V2 server...")
    print(f"Images directory: {IMAGES_DIR}")
    print(f"Annotations directory: {ANNOTATIONS_DIR}")
    uvicorn.run(app, host="0.0.0.0", port=8001)
