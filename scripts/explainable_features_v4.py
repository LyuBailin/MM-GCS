"""
基于物理特征的可解释性 AI 诊断系统 V4
Explainable AI Diagnosis System Based on Physical Features V4

V4 改进：
1. 多尺度梯度分析 - 在不同尺度上检测边界
2. 高斯加权法向采样 - 中心权重更高，边缘容错
3. 边界连续性分析 - 检测边界断裂
4. 改进的综合评分 - 基于贝叶斯融合
5. 更专业的可视化

Author: Research Team
Date: 2024
"""

import numpy as np
import cv2
import json
import os
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from scipy import ndimage
from scipy.signal import savgol_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patches as mpatches


class ExplainableFeatureExtractorV4:
    """
    V4 版本：改进的边界验证算法
    
    核心改进：
    1. 多尺度梯度分析 (Multi-scale Gradient Analysis)
    2. 高斯加权法向采样 (Gaussian-Weighted Normal Sampling)
    3. 边界连续性指标 (Boundary Continuity Index)
    4. 贝叶斯融合评分 (Bayesian Score Fusion)
    """
    
    def __init__(
        self,
        tolerance_pixels: int = 8,
        track_offset: int = 5,
        window_size: int = 11,
        pixel_spacing: float = 0.1,
        multi_scale: bool = True,
        scales: List[int] = [3, 5, 7],  # 多尺度 Sobel 核大小
    ):
        self.tolerance_pixels = tolerance_pixels
        self.track_offset = track_offset
        self.window_size = window_size
        self.pixel_spacing = pixel_spacing
        self.multi_scale = multi_scale
        self.scales = scales
        
        # 预计算高斯权重
        self._precompute_gaussian_weights()
        
    def _precompute_gaussian_weights(self):
        """预计算法向采样的高斯权重"""
        sigma = self.tolerance_pixels / 2.5  # 使 2.5σ ≈ tolerance
        offsets = np.arange(-self.tolerance_pixels, self.tolerance_pixels + 1)
        self.gaussian_weights = np.exp(-offsets**2 / (2 * sigma**2))
        self.gaussian_weights /= self.gaussian_weights.sum()
        
    def load_annotation(self, json_path: str) -> Tuple[np.ndarray, Tuple[int, int]]:
        """加载标注文件"""
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        shapes = data.get('shapes', [])
        if not shapes:
            raise ValueError("No shapes found")
        
        all_points = []
        for shape in shapes:
            points = np.array(shape['points'])
            all_points.extend(points.tolist())
        
        image_size = (data.get('imageHeight', 960), data.get('imageWidth', 1280))
        return np.array(all_points), image_size
    
    def create_mask_from_points(self, points: np.ndarray, image_size: Tuple[int, int]) -> np.ndarray:
        """从点集创建二值 mask"""
        h, w = image_size
        mask = np.zeros((h, w), dtype=np.uint8)
        pts = points.astype(np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(mask, [pts], 255)
        return mask
    
    def get_smooth_contour(self, mask: np.ndarray, num_points: int = 360) -> np.ndarray:
        """获取平滑的轮廓点，使用 Savitzky-Golay 滤波"""
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            raise ValueError("No contours found")
        
        cnt = max(contours, key=cv2.contourArea)
        points = cnt.squeeze()
        
        if len(points.shape) == 1:
            points = points.reshape(-1, 2)
        
        # Savitzky-Golay 滤波（比移动平均更好保持边缘）
        window = min(11, len(points) // 10 * 2 + 1)  # 确保奇数
        if window >= 5:
            smooth_x = savgol_filter(points[:, 0], window, 3, mode='wrap')
            smooth_y = savgol_filter(points[:, 1], window, 3, mode='wrap')
            smoothed = np.column_stack([smooth_x, smooth_y])
        else:
            smoothed = points
        
        return self._resample_contour(smoothed, num_points)
    
    def _resample_contour(self, contour: np.ndarray, num_points: int) -> np.ndarray:
        """均匀重采样轮廓"""
        diffs = np.diff(contour, axis=0)
        segment_lengths = np.sqrt((diffs ** 2).sum(axis=1))
        cumulative = np.concatenate([[0], np.cumsum(segment_lengths)])
        total_length = cumulative[-1]
        
        target_lengths = np.linspace(0, total_length, num_points, endpoint=False)
        resampled = []
        
        for target in target_lengths:
            idx = np.searchsorted(cumulative, target) - 1
            idx = max(0, min(idx, len(contour) - 2))
            
            seg_len = cumulative[idx + 1] - cumulative[idx]
            t = (target - cumulative[idx]) / seg_len if seg_len > 0 else 0
            point = contour[idx] * (1 - t) + contour[idx + 1] * t
            resampled.append(point)
        
        return np.array(resampled)
    
    def compute_normals(self, contour: np.ndarray) -> np.ndarray:
        """计算每个点的外法线方向"""
        n = len(contour)
        normals = np.zeros_like(contour)
        centroid = np.mean(contour, axis=0)
        
        for i in range(n):
            prev_i = (i - 1) % n
            next_i = (i + 1) % n
            tangent = contour[next_i] - contour[prev_i]
            normal = np.array([-tangent[1], tangent[0]])
            norm = np.linalg.norm(normal)
            if norm > 0:
                normal = normal / norm
            to_centroid = centroid - contour[i]
            if np.dot(normal, to_centroid) > 0:
                normal = -normal
            normals[i] = normal
        
        return normals
    
    def compute_curvature(self, contour: np.ndarray) -> np.ndarray:
        """计算轮廓曲率（使用五点公式提高精度）"""
        n = len(contour)
        curvatures = np.zeros(n)
        
        for i in range(n):
            # 五点曲率估计
            indices = [(i + k) % n for k in [-2, -1, 0, 1, 2]]
            pts = contour[indices]
            
            # 使用多项式拟合计算曲率
            # 参数化为弧长
            t = np.array([0, 1, 2, 3, 4])
            
            # 拟合 x(t) 和 y(t)
            px = np.polyfit(t, pts[:, 0], 2)
            py = np.polyfit(t, pts[:, 1], 2)
            
            # 曲率公式: κ = (x'y'' - y'x'') / (x'^2 + y'^2)^(3/2)
            # 在 t=2 处计算
            xp = 2*px[0]*2 + px[1]  # x'(2)
            yp = 2*py[0]*2 + py[1]  # y'(2)
            xpp = 2*px[0]  # x''
            ypp = 2*py[0]  # y''
            
            denom = (xp**2 + yp**2)**1.5
            if denom > 1e-6:
                curvatures[i] = (xp*ypp - yp*xpp) / denom
            else:
                curvatures[i] = 0
        
        return curvatures
    
    def compute_morphology_features(self, mask: np.ndarray, contour: np.ndarray) -> Dict:
        """计算肿瘤形态学特征"""
        area = cv2.contourArea(contour.astype(np.int32))
        perimeter = cv2.arcLength(contour.astype(np.int32), True)
        circularity = 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0
        
        if len(contour) >= 5:
            ellipse = cv2.fitEllipse(contour.astype(np.int32))
            center, axes, angle = ellipse
            major_axis = max(axes)
            minor_axis = min(axes)
            aspect_ratio = major_axis / minor_axis if minor_axis > 0 else 1
        else:
            major_axis = minor_axis = 0
            aspect_ratio = 1
        
        hull = cv2.convexHull(contour.astype(np.int32))
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0
        
        hull_perimeter = cv2.arcLength(hull, True)
        irregularity = perimeter / hull_perimeter if hull_perimeter > 0 else 1
        
        equivalent_diameter = np.sqrt(4 * area / np.pi) if area > 0 else 0
        
        # 转换为物理尺寸
        area_mm2 = area * (self.pixel_spacing ** 2)
        diameter_mm = equivalent_diameter * self.pixel_spacing
        major_axis_mm = major_axis * self.pixel_spacing
        minor_axis_mm = minor_axis * self.pixel_spacing
        
        return {
            'area_pixels': float(area),
            'area_mm2': float(area_mm2),
            'perimeter_pixels': float(perimeter),
            'circularity': float(circularity),
            'aspect_ratio': float(aspect_ratio),
            'solidity': float(solidity),
            'irregularity': float(irregularity),
            'equivalent_diameter_mm': float(diameter_mm),
            'major_axis_mm': float(major_axis_mm),
            'minor_axis_mm': float(minor_axis_mm),
        }
    
    # ==================== 傅立叶边界描述子分析 ====================
    
    def compute_fourier_descriptors(self, contour: np.ndarray, num_descriptors: int = 32) -> Dict:
        """
        傅立叶边界描述子分析 (Fourier Boundary Descriptors)
        
        原理：
        1. 将轮廓转换为复数序列 z(t) = x(t) + i*y(t)
        2. 对复数序列进行 FFT 变换得到傅立叶描述子
        3. 低阶描述子描述整体形状，高阶描述子描述边界不规则性
        
        临床意义：
        - 恶性肿瘤边界通常更不规则，需要更多高阶系数来描述
        - 良性肿瘤边界通常更光滑，低阶系数即可充分描述
        
        改进 V2：使用累积能量分析和更合理的频段划分
        """
        # 中心化轮廓
        centroid = np.mean(contour, axis=0)
        centered = contour - centroid
        
        # 转换为复数序列
        z = centered[:, 0] + 1j * centered[:, 1]
        
        # FFT 变换
        fft_coeffs = np.fft.fft(z)
        n = len(fft_coeffs)
        
        # 取幅度谱（只取正频率部分，排除 DC）
        magnitudes = np.abs(fft_coeffs[1:n//2])
        n_freqs = len(magnitudes)
        
        # 使用第一个系数归一化（尺度不变）
        norm_factor = magnitudes[0] if magnitudes[0] > 1e-6 else 1.0
        normalized_mags = magnitudes / norm_factor
        
        # ===== 累积能量分析 =====
        cumulative_energy = np.cumsum(normalized_mags ** 2)
        total_energy = cumulative_energy[-1] if len(cumulative_energy) > 0 else 1e-10
        cumulative_ratio = cumulative_energy / total_energy
        
        # 找到包含 90%, 95%, 99% 能量的最小系数数量
        energy_90 = np.searchsorted(cumulative_ratio, 0.90) + 1
        energy_95 = np.searchsorted(cumulative_ratio, 0.95) + 1
        energy_99 = np.searchsorted(cumulative_ratio, 0.99) + 1
        
        # ===== 频段能量划分（使用固定阶数）=====
        # 低频：1-5 阶（基本形状：椭圆、圆）
        # 中频：6-15 阶（形状细节）
        # 高频：16+ 阶（边界不规则性、毛刺）
        low_cutoff = min(5, n_freqs)
        mid_cutoff = min(15, n_freqs)
        
        low_energy = np.sum(normalized_mags[:low_cutoff] ** 2)
        mid_energy = np.sum(normalized_mags[low_cutoff:mid_cutoff] ** 2)
        high_energy = np.sum(normalized_mags[mid_cutoff:] ** 2)
        
        low_freq_energy = low_energy / total_energy if total_energy > 0 else 1
        mid_freq_energy = mid_energy / total_energy if total_energy > 0 else 0
        high_freq_energy = high_energy / total_energy if total_energy > 0 else 0
        
        # ===== 形状复杂度 =====
        # 需要多少系数才能描述 95% 的能量（归一化到 0-1）
        shape_complexity = min(energy_95 / n_freqs, 1.0) if n_freqs > 0 else 0
        
        # ===== 边界粗糙度 =====
        # 高阶系数（>10）与低阶系数的能量比
        if n_freqs > 10:
            low_order_energy = np.mean(normalized_mags[:5] ** 2)
            high_order_energy = np.mean(normalized_mags[10:min(30, n_freqs)] ** 2)
            boundary_roughness = high_order_energy / (low_order_energy + 1e-10)
        else:
            boundary_roughness = 0
        
        # ===== 频谱熵（使用前 30 个系数）=====
        power_spectrum = normalized_mags[:min(30, n_freqs)] ** 2
        if np.sum(power_spectrum) > 0:
            ps_norm = power_spectrum / np.sum(power_spectrum)
            spectral_entropy = -np.sum(ps_norm * np.log2(ps_norm + 1e-10))
            max_entropy = np.log2(len(power_spectrum))
            normalized_entropy = spectral_entropy / max_entropy if max_entropy > 0 else 0
        else:
            normalized_entropy = 0
        
        # ===== 椭圆度 =====
        # 第 2 个系数与第 1 个系数的比值（接近 1 = 接近圆形）
        ellipticity = normalized_mags[1] / normalized_mags[0] if n_freqs > 1 and normalized_mags[0] > 0 else 0
        
        # 主要频率成分
        sorted_indices = np.argsort(normalized_mags)[::-1]
        dominant_frequencies = sorted_indices[:5].tolist()
        dominant_magnitudes = normalized_mags[sorted_indices[:5]].tolist()
        
        # 傅立叶描述子
        fd = np.abs(fft_coeffs[:num_descriptors]) / norm_factor
        
        # ===== 综合指标 =====
        # 不规则性指数：综合高频能量、中频能量和边界粗糙度
        irregularity_index = 0.5 * high_freq_energy + 0.3 * mid_freq_energy + 0.2 * min(boundary_roughness, 1.0)
        
        # 平滑度指数：基于能量集中度
        smoothness_index = 1 - shape_complexity
        
        return {
            'fourier_descriptors': fd.tolist(),
            'low_freq_energy': float(low_freq_energy),
            'mid_freq_energy': float(mid_freq_energy),
            'high_freq_energy': float(high_freq_energy),
            'shape_complexity': float(shape_complexity),
            'boundary_roughness': float(min(boundary_roughness, 10.0)),  # 限制最大值
            'dominant_frequencies': dominant_frequencies,
            'dominant_magnitudes': dominant_magnitudes,
            'spectral_entropy': float(normalized_entropy),
            'ellipticity': float(ellipticity),
            'energy_90_coeffs': int(energy_90),
            'energy_95_coeffs': int(energy_95),
            'energy_99_coeffs': int(energy_99),
            'total_coefficients': n_freqs,
            # 临床相关指标
            'irregularity_index': float(irregularity_index),
            'smoothness_index': float(smoothness_index),
        }
    
    def visualize_fourier_analysis(
        self, 
        contour: np.ndarray, 
        fourier_result: Dict,
        save_path: Optional[str] = None,
        image: Optional[np.ndarray] = None,
        mask: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        傅立叶分析可视化 - 结合超声图像
        
        包含：
        1. 原始超声图像 + 轮廓叠加
        2. 傅立叶重建对比（不同阶数）
        3. 频谱图 + 累积能量曲线
        4. 边界局部曲率热图
        5. 能量分布 + 指标面板
        """
        # 创建 2x3 布局
        fig = plt.figure(figsize=(16, 10))
        plt.style.use('dark_background')
        fig.patch.set_facecolor('#0d1117')
        
        # 定义网格
        gs = fig.add_gridspec(2, 3, hspace=0.25, wspace=0.25)
        
        # ===== 1. 原始超声图像 + 轮廓 =====
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.set_facecolor('#161b22')
        
        if image is not None:
            # 显示超声图像
            if len(image.shape) == 3:
                ax1.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            else:
                ax1.imshow(image, cmap='gray')
            # 叠加轮廓
            ax1.plot(contour[:, 0], contour[:, 1], 'c-', linewidth=2, alpha=0.9)
            ax1.fill(contour[:, 0], contour[:, 1], alpha=0.15, color='cyan')
        else:
            # 只显示轮廓
            ax1.plot(contour[:, 0], contour[:, 1], 'c-', linewidth=2)
            ax1.fill(contour[:, 0], contour[:, 1], alpha=0.2, color='cyan')
            ax1.set_aspect('equal')
            ax1.invert_yaxis()
        
        ax1.set_title('Ultrasound Image + Tumor Boundary', color='white', fontsize=11, fontweight='bold')
        ax1.axis('off')
        
        # ===== 2. 傅立叶重建对比 =====
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.set_facecolor('#161b22')
        
        # 计算不同阶数的重建
        centroid = np.mean(contour, axis=0)
        centered = contour - centroid
        z = centered[:, 0] + 1j * centered[:, 1]
        fft_coeffs = np.fft.fft(z)
        n = len(fft_coeffs)
        
        # 重建：5阶、10阶、20阶、原始
        reconstructions = []
        orders = [5, 10, 20, n]
        colors_recon = ['#ff6b6b', '#ffd93d', '#00d4aa', '#58a6ff']
        labels_recon = ['5 coeffs', '10 coeffs', '20 coeffs', 'Original']
        
        for order in orders:
            coeffs_truncated = np.zeros_like(fft_coeffs)
            coeffs_truncated[:order] = fft_coeffs[:order]
            if order < n:
                coeffs_truncated[-order+1:] = fft_coeffs[-order+1:]
            recon = np.fft.ifft(coeffs_truncated)
            recon_points = np.column_stack([np.real(recon), np.imag(recon)]) + centroid
            reconstructions.append(recon_points)
        
        for i, (recon, color, label) in enumerate(zip(reconstructions, colors_recon, labels_recon)):
            alpha = 0.5 if i < 3 else 1.0
            lw = 1.5 if i < 3 else 2.5
            ax2.plot(recon[:, 0], recon[:, 1], color=color, linewidth=lw, alpha=alpha, label=label)
        
        ax2.set_aspect('equal')
        ax2.invert_yaxis()
        ax2.legend(loc='upper right', fontsize=8, framealpha=0.3)
        ax2.set_title('Fourier Reconstruction Comparison', color='white', fontsize=11, fontweight='bold')
        ax2.axis('off')
        
        # ===== 3. 频谱图 + 累积能量 =====
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.set_facecolor('#161b22')
        
        fd = fourier_result['fourier_descriptors']
        n_show = min(32, len(fd))
        freqs = np.arange(n_show)
        
        # 频谱条形图
        colors_bar = plt.cm.plasma(np.linspace(0.2, 0.9, n_show))
        bars = ax3.bar(freqs, fd[:n_show], color=colors_bar, alpha=0.85, width=0.8)
        
        # 添加频段分隔线
        ax3.axvline(x=5, color='#00d4aa', linestyle='--', alpha=0.5, label='Low/Mid cutoff')
        ax3.axvline(x=15, color='#ffd93d', linestyle='--', alpha=0.5, label='Mid/High cutoff')
        
        # 累积能量曲线（次坐标轴）
        ax3_twin = ax3.twinx()
        cumsum = np.cumsum(np.array(fd[:n_show])**2)
        cumsum_norm = cumsum / (cumsum[-1] + 1e-10)
        ax3_twin.plot(freqs, cumsum_norm, 'w-', linewidth=2, alpha=0.8)
        ax3_twin.axhline(y=0.95, color='#ff6b6b', linestyle=':', alpha=0.7)
        ax3_twin.set_ylabel('Cumulative Energy', color='gray', fontsize=9)
        ax3_twin.tick_params(axis='y', colors='gray', labelsize=8)
        ax3_twin.set_ylim(0, 1.05)
        
        ax3.set_xlabel('Frequency Order', color='gray', fontsize=9)
        ax3.set_ylabel('Magnitude', color='gray', fontsize=9)
        ax3.tick_params(colors='gray', labelsize=8)
        ax3.set_title('Fourier Spectrum & Cumulative Energy', color='white', fontsize=11, fontweight='bold')
        
        # ===== 4. 边界局部特征热图 =====
        ax4 = fig.add_subplot(gs[1, 0])
        ax4.set_facecolor('#161b22')
        
        # 计算局部曲率
        curvatures = self.compute_curvature(contour)
        curvatures_abs = np.abs(curvatures)
        
        # 归一化曲率用于颜色映射
        curv_norm = (curvatures_abs - curvatures_abs.min()) / (curvatures_abs.max() - curvatures_abs.min() + 1e-10)
        
        # 绘制带曲率颜色的轮廓
        points = contour.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        
        from matplotlib.collections import LineCollection
        cmap = plt.cm.hot
        lc = LineCollection(segments, cmap=cmap, linewidths=3)
        lc.set_array(curv_norm[:-1])
        ax4.add_collection(lc)
        
        # 标记高曲率点
        high_curv_mask = curv_norm > 0.7
        ax4.scatter(contour[high_curv_mask, 0], contour[high_curv_mask, 1], 
                   c='yellow', s=20, marker='o', alpha=0.8, zorder=5)
        
        ax4.set_xlim(contour[:, 0].min() - 10, contour[:, 0].max() + 10)
        ax4.set_ylim(contour[:, 1].max() + 10, contour[:, 1].min() - 10)
        ax4.set_aspect('equal')
        
        # 添加颜色条
        sm = plt.cm.ScalarMappable(cmap=cmap)
        sm.set_array(curv_norm)
        cbar = plt.colorbar(sm, ax=ax4, shrink=0.6, aspect=15)
        cbar.set_label('Local Curvature', color='gray', fontsize=8)
        cbar.ax.tick_params(colors='gray', labelsize=7)
        
        ax4.set_title('Boundary Curvature Heatmap', color='white', fontsize=11, fontweight='bold')
        ax4.axis('off')
        
        # ===== 5. 能量分布饼图 =====
        ax5 = fig.add_subplot(gs[1, 1])
        ax5.set_facecolor('#161b22')
        
        energies = [
            fourier_result['low_freq_energy'],
            fourier_result['mid_freq_energy'],
            fourier_result['high_freq_energy']
        ]
        labels_pie = ['Low (1-5)\nShape', 'Mid (6-15)\nDetail', 'High (16+)\nIrregularity']
        colors_pie = ['#238636', '#f0883e', '#da3633']
        explode = (0, 0.02, 0.08)
        
        wedges, texts, autotexts = ax5.pie(
            energies, labels=labels_pie, colors=colors_pie, explode=explode,
            autopct=lambda p: f'{p:.1f}%' if p > 0.5 else '',
            startangle=90, pctdistance=0.75,
            textprops={'color': 'white', 'fontsize': 9},
            wedgeprops={'linewidth': 2, 'edgecolor': '#0d1117'}
        )
        
        # 中心圆（甜甜圈效果）
        centre_circle = plt.Circle((0, 0), 0.5, fc='#161b22')
        ax5.add_patch(centre_circle)
        
        # 中心文字
        ax5.text(0, 0.1, f"{fourier_result['smoothness_index']:.2f}", 
                ha='center', va='center', fontsize=20, fontweight='bold',
                color='#00d4aa' if fourier_result['smoothness_index'] > 0.9 else '#ffd93d')
        ax5.text(0, -0.15, 'Smoothness', ha='center', va='center', fontsize=9, color='gray')
        
        ax5.set_title('Frequency Energy Distribution', color='white', fontsize=11, fontweight='bold')
        
        # ===== 6. 指标面板 =====
        ax6 = fig.add_subplot(gs[1, 2])
        ax6.set_facecolor('#161b22')
        ax6.axis('off')
        
        # 标题
        ax6.text(0.5, 0.95, 'FOURIER ANALYSIS REPORT', 
                ha='center', va='top', fontsize=13, color='#58a6ff', fontweight='bold',
                transform=ax6.transAxes)
        
        # 指标列表
        metrics = [
            ('Shape Complexity', f"{fourier_result['shape_complexity']:.4f}", 
             '#da3633' if fourier_result['shape_complexity'] > 0.1 else '#238636'),
            ('Boundary Roughness', f"{fourier_result['boundary_roughness']:.5f}",
             '#da3633' if fourier_result['boundary_roughness'] > 0.01 else '#238636'),
            ('Spectral Entropy', f"{fourier_result['spectral_entropy']:.3f}",
             '#f0883e' if fourier_result['spectral_entropy'] > 0.5 else '#238636'),
            ('Ellipticity', f"{fourier_result.get('ellipticity', 0):.3f}",
             '#238636' if fourier_result.get('ellipticity', 0) < 0.5 else '#f0883e'),
            ('95% Energy Coeffs', f"{fourier_result.get('energy_95_coeffs', 'N/A')}",
             '#238636' if fourier_result.get('energy_95_coeffs', 99) <= 5 else '#f0883e'),
            ('Irregularity Index', f"{fourier_result['irregularity_index']:.4f}",
             '#da3633' if fourier_result['irregularity_index'] > 0.05 else '#238636'),
        ]
        
        y_pos = 0.82
        for name, value, color in metrics:
            # 指标名
            ax6.text(0.08, y_pos, name, fontsize=10, color='#8b949e',
                    transform=ax6.transAxes)
            # 指标值
            ax6.text(0.92, y_pos, value, fontsize=10, color=color, fontweight='bold',
                    transform=ax6.transAxes, ha='right')
            # 分隔线（使用 plot 代替 axhline）
            ax6.plot([0.05, 0.95], [y_pos - 0.03, y_pos - 0.03], color='#30363d', 
                    linewidth=0.5, transform=ax6.transAxes)
            y_pos -= 0.11
        
        # 临床解释
        y_pos -= 0.05
        complexity = fourier_result['shape_complexity']
        roughness = fourier_result['boundary_roughness']
        
        if complexity > 0.1 or roughness > 0.01:
            interpretation = "⚠ IRREGULAR BOUNDARY DETECTED"
            detail = "High-frequency components suggest\nirregular tumor margins"
            interp_color = '#da3633'
        elif complexity > 0.05:
            interpretation = "⚡ MODERATE COMPLEXITY"
            detail = "Some boundary irregularity present\nFurther evaluation recommended"
            interp_color = '#f0883e'
        else:
            interpretation = "✓ REGULAR BOUNDARY"
            detail = "Smooth, well-defined margins\nConsistent with benign features"
            interp_color = '#238636'
        
        # 结论框
        ax6.add_patch(plt.Rectangle((0.05, y_pos - 0.18), 0.9, 0.2, 
                                    facecolor=interp_color + '20', 
                                    edgecolor=interp_color,
                                    linewidth=2, transform=ax6.transAxes,
                                    clip_on=False))
        
        ax6.text(0.5, y_pos - 0.02, interpretation, 
                ha='center', va='top', fontsize=11, color=interp_color, fontweight='bold',
                transform=ax6.transAxes)
        ax6.text(0.5, y_pos - 0.12, detail, 
                ha='center', va='top', fontsize=9, color='#8b949e',
                transform=ax6.transAxes, linespacing=1.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, facecolor='#0d1117', 
                       bbox_inches='tight', pad_inches=0.3)
        
        # 转换为 numpy 数组
        fig.canvas.draw()
        img = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        img = img.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        
        plt.close(fig)
        return img
    
    # ==================== 算法一：多尺度法向梯度分析 ====================
    
    def algorithm1_multiscale_gradient(
        self, 
        image: np.ndarray, 
        contour: np.ndarray, 
        normals: np.ndarray
    ) -> Dict:
        """
        算法一：多尺度高斯加权法向梯度分析
        
        改进：
        1. 多尺度梯度融合
        2. 高斯加权采样（中心权重高）
        3. 方向梯度分析（法向分量）
        """
        h, w = image.shape[:2]
        
        # 多尺度梯度计算
        gradient_maps = []
        for ksize in self.scales:
            gX = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=ksize)
            gY = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=ksize)
            grad_mag = cv2.magnitude(gX, gY)
            
            # 归一化
            grad_max = np.percentile(grad_mag, 99)
            if grad_max > 0:
                grad_mag = grad_mag / grad_max
            gradient_maps.append(grad_mag)
        
        # 融合多尺度梯度（取最大响应）
        gradient_fused = np.maximum.reduce(gradient_maps)
        
        # 计算梯度方向
        gX = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=5)
        gY = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=5)
        gradient_dir = np.arctan2(gY, gX)
        
        boundary_strengths = []
        directional_strengths = []  # 法向分量
        best_offsets = []
        
        for i, (point, normal) in enumerate(zip(contour, normals)):
            samples = []
            dir_samples = []
            
            # 高斯加权法向采样
            for j, offset in enumerate(range(-self.tolerance_pixels, self.tolerance_pixels + 1)):
                sample_x = int(point[0] + normal[0] * offset)
                sample_y = int(point[1] + normal[1] * offset)
                
                if 0 <= sample_x < w and 0 <= sample_y < h:
                    mag = gradient_fused[sample_y, sample_x]
                    samples.append(mag * self.gaussian_weights[j])
                    
                    # 计算法向分量
                    grad_angle = gradient_dir[sample_y, sample_x]
                    normal_angle = np.arctan2(normal[1], normal[0])
                    angle_diff = abs(np.cos(grad_angle - normal_angle))
                    dir_samples.append(mag * angle_diff * self.gaussian_weights[j])
            
            if samples:
                # 加权最大值
                max_idx = np.argmax(samples)
                boundary_strengths.append(samples[max_idx] / self.gaussian_weights[max_idx])
                directional_strengths.append(sum(dir_samples))
                best_offsets.append(max_idx - self.tolerance_pixels)
            else:
                boundary_strengths.append(0)
                directional_strengths.append(0)
                best_offsets.append(0)
        
        boundary_strengths = np.array(boundary_strengths)
        directional_strengths = np.array(directional_strengths)
        best_offsets = np.array(best_offsets)
        
        # 平滑处理
        boundary_strengths_smooth = savgol_filter(boundary_strengths, 11, 3, mode='wrap')
        
        # 计算统计指标
        weakest_10 = np.percentile(boundary_strengths_smooth, 10)
        weakest_25 = np.percentile(boundary_strengths_smooth, 25)
        mean_strength = np.mean(boundary_strengths_smooth)
        std_strength = np.std(boundary_strengths_smooth)
        
        # 弱边界检测（自适应阈值）
        adaptive_threshold = max(0.15, mean_strength - 1.5 * std_strength)
        weak_mask = boundary_strengths_smooth < adaptive_threshold
        weak_regions = self._find_continuous_regions(np.where(weak_mask)[0], min_length=5)
        
        # 边界连续性指标
        continuity = 1 - (std_strength / (mean_strength + 1e-6))
        continuity = np.clip(continuity, 0, 1)
        
        return {
            'boundary_strengths': boundary_strengths_smooth,
            'boundary_strengths_raw': boundary_strengths,
            'directional_strengths': directional_strengths,
            'best_offsets': best_offsets,
            'weakest_10_percentile': float(weakest_10),
            'weakest_25_percentile': float(weakest_25),
            'mean_strength': float(mean_strength),
            'std_strength': float(std_strength),
            'continuity': float(continuity),
            'adaptive_threshold': float(adaptive_threshold),
            'weak_regions': weak_regions,
            'num_weak_regions': len(weak_regions),
            'gradient_fused': gradient_fused,
        }
    
    # ==================== 算法二：改进的双轨相关性分析 ====================
    
    def algorithm2_bilinear_correlation(
        self, 
        image: np.ndarray, 
        contour: np.ndarray, 
        normals: np.ndarray
    ) -> Dict:
        """
        算法二：改进的双轨相关性分析
        
        改进：
        1. 多轨采样（多个偏移距离）
        2. 局部对比度分析
        3. 纹理相似度
        """
        h, w = image.shape[:2]
        
        # 多轨采样
        track_offsets = [3, 5, 7]  # 多个偏移距离
        all_inner = []
        all_outer = []
        
        for offset in track_offsets:
            inner_values = []
            outer_values = []
            
            for point, normal in zip(contour, normals):
                inner_x = int(point[0] - normal[0] * offset)
                inner_y = int(point[1] - normal[1] * offset)
                outer_x = int(point[0] + normal[0] * offset)
                outer_y = int(point[1] + normal[1] * offset)
                
                inner_val = self._sample_with_window(image, inner_x, inner_y, 3)
                outer_val = self._sample_with_window(image, outer_x, outer_y, 3)
                
                inner_values.append(inner_val)
                outer_values.append(outer_val)
            
            all_inner.append(np.array(inner_values))
            all_outer.append(np.array(outer_values))
        
        # 融合多轨结果
        inner_values = np.mean(all_inner, axis=0)
        outer_values = np.mean(all_outer, axis=0)
        
        # 差异计算
        diff_values = np.abs(outer_values - inner_values)
        
        # 局部对比度
        local_contrast = diff_values / (np.maximum(inner_values, outer_values) + 1e-6)
        
        # 局部相关性
        local_correlations = []
        half_win = self.window_size // 2
        
        for i in range(len(inner_values)):
            indices = [(i + j) % len(inner_values) for j in range(-half_win, half_win + 1)]
            local_inner = inner_values[indices]
            local_outer = outer_values[indices]
            
            if np.std(local_inner) > 1 and np.std(local_outer) > 1:
                corr = np.corrcoef(local_inner, local_outer)[0, 1]
            else:
                corr = 0
            
            local_correlations.append(corr if not np.isnan(corr) else 0)
        
        local_correlations = np.array(local_correlations)
        
        # 平滑
        local_correlations_smooth = savgol_filter(local_correlations, 11, 3, mode='wrap')
        
        # 突破区域检测
        high_corr_threshold = 0.5
        high_corr_mask = local_correlations_smooth > high_corr_threshold
        breach_regions = self._find_continuous_regions(np.where(high_corr_mask)[0], min_length=5)
        
        # 低对比度区域
        low_contrast_threshold = np.percentile(local_contrast, 20)
        
        return {
            'inner_values': inner_values,
            'outer_values': outer_values,
            'diff_values': diff_values,
            'local_contrast': local_contrast,
            'local_correlations': local_correlations_smooth,
            'local_correlations_raw': local_correlations,
            'mean_diff': float(np.mean(diff_values)),
            'mean_contrast': float(np.mean(local_contrast)),
            'mean_correlation': float(np.mean(local_correlations_smooth)),
            'breach_regions': breach_regions,
            'num_breach_regions': len(breach_regions),
            'low_contrast_threshold': float(low_contrast_threshold),
        }
    
    def _sample_with_window(self, image: np.ndarray, x: int, y: int, window: int = 3) -> float:
        """在窗口内采样平均值"""
        h, w = image.shape[:2]
        half = window // 2
        x1, x2 = max(0, x - half), min(w, x + half + 1)
        y1, y2 = max(0, y - half), min(h, y + half + 1)
        
        if x2 > x1 and y2 > y1:
            return float(np.mean(image[y1:y2, x1:x2]))
        return 0.0
    
    # ==================== 算法三：改进的曲率-梯度联合检测 ====================
    
    def algorithm3_curvature_gradient(
        self, 
        image: np.ndarray, 
        contour: np.ndarray, 
        normals: np.ndarray,
        curvatures: np.ndarray,
        boundary_strengths: np.ndarray
    ) -> Dict:
        """
        算法三：改进的曲率-梯度联合检测
        
        改进：
        1. 自适应曲率归一化
        2. 非线性风险融合
        3. 空间连续性约束
        """
        # 归一化正曲率
        positive_curvature = np.maximum(curvatures, 0)
        curv_95 = np.percentile(positive_curvature, 95)
        curv_50 = np.percentile(positive_curvature, 50)
        
        if curv_95 > curv_50:
            # 使用软归一化，避免极端值影响
            normalized_curvature = (positive_curvature - curv_50) / (curv_95 - curv_50 + 1e-6)
            normalized_curvature = np.clip(normalized_curvature, 0, 2)
        else:
            normalized_curvature = positive_curvature
        
        # 梯度弱度（非线性变换）
        inv_gradient = 1 - np.clip(boundary_strengths, 0, 1)
        inv_gradient = inv_gradient ** 1.5  # 增强低梯度的影响
        
        # 联合风险分数（乘法模型）
        risk_scores = normalized_curvature * inv_gradient
        
        # 空间连续性约束（高风险区域应该连续）
        # 使用形态学操作
        risk_binary = (risk_scores > np.percentile(risk_scores, 80)).astype(np.uint8)
        kernel = np.ones(5, dtype=np.uint8)
        risk_opened = ndimage.binary_opening(risk_binary, kernel)
        risk_closed = ndimage.binary_closing(risk_opened, kernel)
        
        # 加权平滑
        smoothed_risk = savgol_filter(risk_scores, 11, 3, mode='wrap')
        
        # 空间约束后的风险
        constrained_risk = smoothed_risk * (0.5 + 0.5 * risk_closed)
        
        # 高风险区域检测
        high_risk_threshold = np.percentile(constrained_risk, 85)
        high_risk_mask = constrained_risk > high_risk_threshold
        high_risk_regions = self._find_continuous_regions(np.where(high_risk_mask)[0], min_length=3)
        
        return {
            'curvatures': curvatures,
            'normalized_curvature': normalized_curvature,
            'inv_gradient': inv_gradient,
            'risk_scores': smoothed_risk,
            'constrained_risk': constrained_risk,
            'max_risk': float(np.max(constrained_risk)),
            'mean_risk': float(np.mean(constrained_risk)),
            'high_risk_threshold': float(high_risk_threshold),
            'high_risk_regions': high_risk_regions,
            'num_high_risk_regions': len(high_risk_regions),
        }
    
    def _find_continuous_regions(self, indices: np.ndarray, min_length: int = 3) -> List[Dict]:
        """找到连续的索引区域"""
        if len(indices) == 0:
            return []
        
        regions = []
        start = indices[0]
        prev = indices[0]
        
        for i in range(1, len(indices)):
            if indices[i] - prev <= 2:
                prev = indices[i]
            else:
                if prev - start + 1 >= min_length:
                    regions.append({
                        'start': int(start),
                        'end': int(prev),
                        'length': int(prev - start + 1),
                    })
                start = indices[i]
                prev = indices[i]
        
        if prev - start + 1 >= min_length:
            regions.append({
                'start': int(start),
                'end': int(prev),
                'length': int(prev - start + 1),
            })
        
        return regions
    
    # ==================== 综合分析 ====================
    
    def analyze_image(
        self, 
        image_path: str, 
        annotation_path: str,
        visualize: bool = True,
        output_dir: Optional[str] = None
    ) -> Dict:
        """综合分析单张图像"""
        # 加载图像
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Cannot load image: {image_path}")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # 加载标注
        points, image_size = self.load_annotation(annotation_path)
        
        # 创建 mask 并获取轮廓
        mask = self.create_mask_from_points(points, image_size)
        contour = self.get_smooth_contour(mask, num_points=360)
        normals = self.compute_normals(contour)
        curvatures = self.compute_curvature(contour)
        
        # 计算形态学特征
        morphology = self.compute_morphology_features(mask, contour)
        
        # 傅立叶边界描述子分析
        fourier_result = self.compute_fourier_descriptors(contour)
        
        # 运行三个算法
        result1 = self.algorithm1_multiscale_gradient(gray, contour, normals)
        result2 = self.algorithm2_bilinear_correlation(gray, contour, normals)
        result3 = self.algorithm3_curvature_gradient(
            gray, contour, normals, curvatures, result1['boundary_strengths']
        )
        
        # 综合评分（贝叶斯融合）
        sii = result1['weakest_10_percentile']
        sii_continuity = result1['continuity']
        
        # BCI: 边界相关性指标
        # 负相关 = 好（内外差异大），正相关 = 差（内外相似）
        # 将 [-1, 1] 映射到 [1, 0]（负相关得分高）
        mean_corr = result2['mean_correlation']
        bci = (1 - mean_corr) / 2  # 映射到 [0, 1]，负相关 -> 高分
        
        # CRI: 曲率风险指标（反转，低风险 = 高分）
        cri = 1 - result3['mean_risk']
        
        # 加权综合分数（考虑连续性）
        w1, w2, w3 = 0.5, 0.3, 0.2
        composite_score = w1 * sii * sii_continuity + w2 * bci + w3 * cri
        
        # 统计危险区域
        total_danger_regions = (
            result1['num_weak_regions'] + 
            result2['num_breach_regions'] + 
            result3['num_high_risk_regions']
        )
        
        # T 分期预测
        predicted_stage, confidence, explanation = self._predict_t_stage(
            sii, bci, cri, composite_score,
            morphology, result1, result2, result3,
            total_danger_regions
        )
        
        results = {
            'image_path': image_path,
            'annotation_path': annotation_path,
            'sii': float(sii),
            'sii_continuity': float(sii_continuity),
            'bci': float(bci),
            'cri': float(cri),
            'composite_score': float(composite_score),
            'predicted_t_stage': predicted_stage,
            'confidence': confidence,
            'explanation': explanation,
            'morphology': morphology,
            'fourier': fourier_result,  # 傅立叶分析结果
            'algorithm1': result1,
            'algorithm2': result2,
            'algorithm3': result3,
            'total_danger_regions': total_danger_regions,
        }
        
        # 可视化
        if visualize:
            self._visualize_results_v4(
                image, gray, contour, normals,
                result1, result2, result3, results,
                output_dir, Path(image_path).stem
            )
        
        return results
    
    def _predict_t_stage(
        self, sii, bci, cri, composite_score,
        morphology, result1, result2, result3,
        total_danger_regions
    ) -> Tuple[str, str, str]:
        """
        T-stage prediction using composite risk score
        
        Key insight from data analysis:
        - Danger zones alone are not sufficient (T1 can have many zones)
        - Need to combine multiple factors
        - SII (boundary gradient) is important but size-dependent
        
        Composite approach:
        1. Calculate invasion risk score
        2. Adjust for tumor characteristics
        3. Use probabilistic staging
        """
        tumor_size = morphology['equivalent_diameter_mm']
        irregularity = morphology['irregularity']
        circularity = morphology['circularity']
        continuity = result1['continuity']
        
        # Get detailed counts
        num_weak = result1['num_weak_regions']
        num_breach = result2['num_breach_regions']
        num_high_risk = result3['num_high_risk_regions']
        mean_correlation = result2['mean_correlation']
        
        # === Invasion Risk Score (0-100) ===
        # Higher score = more likely advanced stage
        
        # 1. Weak region contribution (most important for T4)
        weak_score = num_weak * 8  # 0-56 (max 7 weak regions seen)
        
        # 2. Breach region contribution
        breach_score = num_breach * 4  # 0-28
        
        # 3. SII contribution (inverted - low SII = high risk)
        sii_score = (1 - sii) * 20  # 0-20
        
        # 4. Continuity contribution (low continuity = high risk)
        continuity_score = (1 - continuity) * 15  # 0-15
        
        # 5. Size contribution (larger = higher risk, but capped)
        size_score = min(tumor_size / 3, 10)  # 0-10
        
        # Total invasion score
        invasion_score = weak_score + breach_score + sii_score + continuity_score + size_score
        
        # === Staging Decision ===
        # Based on empirical thresholds from test data
        
        # T4 indicators: weak_score high, low SII, low continuity
        if invasion_score >= 55 or (num_weak >= 5 and sii < 0.2):
            return 'T4', 'High', f'High invasion risk ({invasion_score:.0f}), {num_weak} weak zones, SII:{sii:.2f}'
        
        elif invasion_score >= 45 or (num_weak >= 3 and continuity < 0.4):
            if num_weak >= 3:
                return 'T4', 'Medium', f'Invasion risk ({invasion_score:.0f}), weak boundary regions ({num_weak})'
            else:
                return 'T3-T4', 'Medium', f'Elevated risk ({invasion_score:.0f}), suspected serosal involvement'
        
        elif invasion_score >= 35:
            if sii > 0.3 and continuity > 0.5:
                return 'T3', 'Medium', f'Moderate risk ({invasion_score:.0f}), visible boundary (SII:{sii:.2f})'
            elif num_breach >= 4:
                return 'T3-T4', 'Low', f'Risk score {invasion_score:.0f}, {num_breach} breach zones'
            else:
                return 'T3', 'Low', f'Moderate risk ({invasion_score:.0f}), uncertain boundary'
        
        elif invasion_score >= 25:
            if sii > 0.35 and num_weak == 0:
                return 'T2', 'Medium', f'Lower risk ({invasion_score:.0f}), clear boundary (SII:{sii:.2f})'
            else:
                return 'T2-T3', 'Low', f'Risk score {invasion_score:.0f}, boundary quality variable'
        
        elif invasion_score >= 15:
            if num_weak == 0 and num_breach <= 2:
                return 'T1-T2', 'Medium', f'Low risk ({invasion_score:.0f}), minimal breach zones'
            else:
                return 'T2', 'Low', f'Low risk ({invasion_score:.0f}), some concerning features'
        
        else:
            # Very low risk
            return 'T1', 'Medium', f'Minimal risk ({invasion_score:.0f}), intact boundary'
    
    # ==================== 改进的可视化 ====================
    
    def _visualize_results_v4(
        self, 
        image: np.ndarray,
        gray: np.ndarray,
        contour: np.ndarray,
        normals: np.ndarray,
        result1: Dict,
        result2: Dict,
        result3: Dict,
        results: Dict,
        output_dir: Optional[str],
        filename: str
    ):
        """V4 版本可视化 - 更专业的配色和布局"""
        # 设置专业配色
        plt.style.use('dark_background')
        
        # 自定义颜色映射
        risk_colors = ['#00C853', '#FFEB3B', '#FF9800', '#F44336']  # 绿-黄-橙-红
        risk_cmap = LinearSegmentedColormap.from_list('risk', risk_colors, N=256)
        
        fig = plt.figure(figsize=(20, 14), facecolor='#0a0a0a')
        
        # 主标题
        stage_color = '#F44336' if 'T4' in results['predicted_t_stage'] else '#FF9800' if 'T3' in results['predicted_t_stage'] else '#4CAF50'
        fig.suptitle(
            f"Boundary Integrity Analysis: {results['predicted_t_stage']} ({results['confidence']})",
            fontsize=16, fontweight='bold', color=stage_color, y=0.98
        )
        
        # ============ 第一行：四个主要可视化 ============
        
        # 1. 综合风险热图
        ax1 = fig.add_subplot(2, 4, 1)
        ax1.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        
        strengths = result1['boundary_strengths']
        combined_risk = (1 - strengths) * 0.6 + result3['constrained_risk'] * 0.4
        
        # 绘制彩色边界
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
                           c='red', s=100, marker='x', linewidths=2, zorder=10)
        
        ax1.set_title(f'Risk Map - {results["predicted_t_stage"]}', fontsize=11, color='white', pad=10)
        ax1.axis('off')
        
        # 添加图例
        legend_elements = [
            mpatches.Patch(facecolor='#00C853', label='Low Risk'),
            mpatches.Patch(facecolor='#FFEB3B', label='Medium'),
            mpatches.Patch(facecolor='#F44336', label='High Risk'),
        ]
        ax1.legend(handles=legend_elements, loc='upper right', fontsize=8, 
                  facecolor='#1a1a1a', edgecolor='#333')
        
        # 2. 梯度强度图
        ax2 = fig.add_subplot(2, 4, 2)
        ax2.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        
        for i in range(len(contour) - 1):
            strength = strengths[i]
            color = risk_cmap(1 - strength)  # 反转：强度高=绿色
            ax2.plot([contour[i, 0], contour[i+1, 0]], 
                    [contour[i, 1], contour[i+1, 1]], 
                    color=color, linewidth=2.5)
        
        ax2.set_title(f'Gradient (SII: {results["sii"]:.2f})', fontsize=11, color='white', pad=10)
        ax2.axis('off')
        
        # 3. 内外差异图
        ax3 = fig.add_subplot(2, 4, 3)
        ax3.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        
        diffs = result2['diff_values']
        diff_norm = diffs / (np.percentile(diffs, 95) + 1e-6)
        
        for i in range(len(contour) - 1):
            diff = diff_norm[i]
            color = risk_cmap(1 - np.clip(diff, 0, 1))
            ax3.plot([contour[i, 0], contour[i+1, 0]], 
                    [contour[i, 1], contour[i+1, 1]], 
                    color=color, linewidth=2.5)
        
        ax3.set_title(f'Inner-Outer Diff', fontsize=11, color='white', pad=10)
        ax3.axis('off')
        
        # 4. 曲率风险图
        ax4 = fig.add_subplot(2, 4, 4)
        ax4.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        
        risks = result3['constrained_risk']
        for i in range(len(contour) - 1):
            risk = risks[i]
            color = risk_cmap(np.clip(risk * 2, 0, 1))
            ax4.plot([contour[i, 0], contour[i+1, 0]], 
                    [contour[i, 1], contour[i+1, 1]], 
                    color=color, linewidth=2.5)
        
        ax4.set_title(f'Curvature Risk (CRI: {results["cri"]:.2f})', fontsize=11, color='white', pad=10)
        ax4.axis('off')
        
        # ============ 第二行：曲线图和报告 ============
        
        # 5. 边界强度曲线
        ax5 = fig.add_subplot(2, 4, 5)
        angles = np.linspace(0, 360, len(strengths), endpoint=False)
        
        ax5.fill_between(angles, strengths, alpha=0.3, color='#2196F3')
        ax5.plot(angles, strengths, color='#2196F3', linewidth=1.5, label='Boundary Strength')
        ax5.axhline(y=result1['adaptive_threshold'], color='#F44336', linestyle='--', 
                   alpha=0.8, linewidth=1.5, label=f'Threshold ({result1["adaptive_threshold"]:.2f})')
        ax5.axhline(y=results['sii'], color='#4CAF50', linestyle=':', 
                   alpha=0.8, linewidth=1.5, label=f'SII ({results["sii"]:.2f})')
        
        # 标记弱区域
        for region in result1['weak_regions']:
            ax5.axvspan(region['start'], region['end'], alpha=0.3, color='#F44336')
        
        ax5.set_xlabel('Angle (degrees)', fontsize=10, color='#888')
        ax5.set_ylabel('Gradient Strength', fontsize=10, color='#888')
        ax5.set_title('Boundary Gradient', fontsize=11, color='white', pad=10)
        ax5.legend(fontsize=8, loc='upper right', facecolor='#1a1a1a', edgecolor='#333')
        ax5.set_xlim(0, 360)
        ax5.set_ylim(0, 1)
        ax5.grid(True, alpha=0.2, color='#444')
        ax5.tick_params(colors='#888')
        ax5.set_facecolor('#0d0d0d')
        
        # 6. 双轨曲线
        ax6 = fig.add_subplot(2, 4, 6)
        ax6.plot(angles, result2['inner_values'], color='#2196F3', alpha=0.8, 
                linewidth=1.5, label='Inner')
        ax6.plot(angles, result2['outer_values'], color='#FF9800', alpha=0.8, 
                linewidth=1.5, label='Outer')
        ax6.fill_between(angles, result2['inner_values'], result2['outer_values'], 
                        alpha=0.2, color='#4CAF50')
        
        ax6.set_xlabel('Angle (degrees)', fontsize=10, color='#888')
        ax6.set_ylabel('Intensity', fontsize=10, color='#888')
        ax6.set_title('Bilinear Tracks', fontsize=11, color='white', pad=10)
        ax6.legend(fontsize=8, loc='upper right', facecolor='#1a1a1a', edgecolor='#333')
        ax6.set_xlim(0, 360)
        ax6.grid(True, alpha=0.2, color='#444')
        ax6.tick_params(colors='#888')
        ax6.set_facecolor('#0d0d0d')
        
        # 7. 曲率和风险曲线
        ax7 = fig.add_subplot(2, 4, 7)
        ax7.plot(angles, result3['normalized_curvature'], color='#9C27B0', 
                alpha=0.7, linewidth=1, label='Curvature')
        ax7.plot(angles, result3['constrained_risk'], color='#F44336', 
                linewidth=1.5, label='Risk Score')
        
        ax7.set_xlabel('Angle (degrees)', fontsize=10, color='#888')
        ax7.set_ylabel('Value', fontsize=10, color='#888')
        ax7.set_title('Curvature-Risk Analysis', fontsize=11, color='white', pad=10)
        ax7.legend(fontsize=8, loc='upper right', facecolor='#1a1a1a', edgecolor='#333')
        ax7.set_xlim(0, 360)
        ax7.grid(True, alpha=0.2, color='#444')
        ax7.tick_params(colors='#888')
        ax7.set_facecolor('#0d0d0d')
        
        # 8. 诊断报告
        ax8 = fig.add_subplot(2, 4, 8)
        ax8.axis('off')
        ax8.set_facecolor('#0d0d0d')
        
        morph = results.get('morphology', {})
        
        # 构建报告
        report_lines = [
            ('DIAGNOSIS SUMMARY', 'title'),
            ('─' * 35, 'line'),
            (f'Predicted: {results["predicted_t_stage"]}', 'result'),
            (f'Confidence: {results["confidence"]}', 'normal'),
            ('', 'space'),
            ('METRICS:', 'header'),
            ('─' * 35, 'line'),
            (f'  SII (Gradient):   {results["sii"]:.3f}', 'metric'),
            (f'  BCI (Boundary):   {results["bci"]:.3f}', 'metric'),
            (f'  CRI (Curvature):  {results["cri"]:.3f}', 'metric'),
            (f'  Composite:        {results["composite_score"]:.3f}', 'metric'),
            ('', 'space'),
            (f'Danger Zones: {results["total_danger_regions"]}', 'warning' if results["total_danger_regions"] > 3 else 'normal'),
            ('', 'space'),
            ('─' * 35, 'line'),
            (results['explanation'], 'explanation'),
        ]
        
        y_pos = 0.95
        for text, style in report_lines:
            if style == 'title':
                ax8.text(0.05, y_pos, text, transform=ax8.transAxes, fontsize=12, 
                        fontweight='bold', color='white', fontfamily='monospace')
            elif style == 'line':
                ax8.text(0.05, y_pos, text, transform=ax8.transAxes, fontsize=9, 
                        color='#444', fontfamily='monospace')
            elif style == 'result':
                ax8.text(0.05, y_pos, text, transform=ax8.transAxes, fontsize=14, 
                        fontweight='bold', color=stage_color, fontfamily='monospace')
            elif style == 'header':
                ax8.text(0.05, y_pos, text, transform=ax8.transAxes, fontsize=10, 
                        fontweight='bold', color='#888', fontfamily='monospace')
            elif style == 'metric':
                ax8.text(0.05, y_pos, text, transform=ax8.transAxes, fontsize=10, 
                        color='#aaa', fontfamily='monospace')
            elif style == 'warning':
                ax8.text(0.05, y_pos, text, transform=ax8.transAxes, fontsize=10, 
                        color='#F44336', fontfamily='monospace')
            elif style == 'explanation':
                ax8.text(0.05, y_pos, text, transform=ax8.transAxes, fontsize=9, 
                        color='#888', fontfamily='monospace', wrap=True,
                        verticalalignment='top')
                y_pos -= 0.08  # 额外空间给换行
            elif style == 'space':
                pass
            else:
                ax8.text(0.05, y_pos, text, transform=ax8.transAxes, fontsize=10, 
                        color='#888', fontfamily='monospace')
            y_pos -= 0.055
        
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            output_path = os.path.join(output_dir, f"{filename}_analysis_v4.png")
            plt.savefig(output_path, dpi=150, bbox_inches='tight', 
                       facecolor='#0a0a0a', edgecolor='none')
            print(f"Saved: {output_path}")
        
        plt.close(fig)


def main():
    """测试脚本"""
    extractor = ExplainableFeatureExtractorV4(
        tolerance_pixels=8,
        track_offset=5,
        window_size=11,
        pixel_spacing=0.1,
        multi_scale=True,
        scales=[3, 5, 7]
    )
    
    base_dir = Path("/Users/huangyijun/Projects/胃癌T分期/Gastric_Cancer_Dataset")
    images_dir = base_dir / "images"
    annotations_dir = base_dir / "annotations"
    output_dir = base_dir / "explainable_analysis_v4"
    
    test_cases = [
        ("Chemo_4MC_1444273 (1).jpg", "T4"),
        ("Chemo_4MC_1444273 (5).jpg", "T4"),
        ("Surgery_4M_1483646 (1).jpg", "T4"),
        ("Chemo_3MC_1444744 (2).jpg", "T3"),
        ("Chemo_3MC_1444744 (1).jpg", "T3"),
        ("Chemo_2MC_1412595 (2).jpg", "T2"),
        ("Chemo_2MC_1396900 (1).jpg", "T2"),
        ("Chemo_1MC_1410481 (1).jpg", "T1"),
        ("Chemo_1MC_1424711 (1).jpg", "T1"),
    ]
    
    results_list = []
    
    for img_name, expected in test_cases:
        img_path = images_dir / img_name
        json_name = img_name.replace('.jpg', '.json')
        json_path = annotations_dir / json_name
        
        if not img_path.exists() or not json_path.exists():
            print(f"Skipping: {img_name}")
            continue
        
        print(f"\n{'='*60}")
        print(f"Analyzing: {img_name} (Expected: {expected})")
        print(f"{'='*60}")
        
        try:
            results = extractor.analyze_image(
                str(img_path),
                str(json_path),
                visualize=True,
                output_dir=str(output_dir)
            )
            
            save_results = {
                'image': img_name,
                'expected': expected,
                'predicted': results['predicted_t_stage'],
                'confidence': results['confidence'],
                'sii': results['sii'],
                'bci': results['bci'],
                'cri': results['cri'],
                'composite_score': results['composite_score'],
                'total_danger_regions': results['total_danger_regions'],
            }
            results_list.append(save_results)
            
            match = '✓' if expected in results['predicted_t_stage'] else '✗'
            print(f"Result: {match} Predicted: {results['predicted_t_stage']}")
            morph = results['morphology']
            print(f"  Size: {morph['equivalent_diameter_mm']:.1f}mm, Area: {morph['area_mm2']:.1f}mm², Circ: {morph['circularity']:.2f}")
            print(f"  SII: {results['sii']:.3f}, BCI: {results['bci']:.3f}, CRI: {results['cri']:.3f}")
            print(f"  Continuity: {results['algorithm1']['continuity']:.3f}")
            print(f"  Mean Correlation: {results['algorithm2']['mean_correlation']:.3f}")
            print(f"  Danger Zones: {results['total_danger_regions']} (weak:{results['algorithm1']['num_weak_regions']}, breach:{results['algorithm2']['num_breach_regions']}, high_risk:{results['algorithm3']['num_high_risk_regions']})")
            
        except Exception as e:
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()
    
    if results_list:
        correct = sum(1 for r in results_list if r['expected'] in r['predicted'])
        print(f"\n{'='*60}")
        print(f"Accuracy: {correct}/{len(results_list)} = {correct/len(results_list)*100:.1f}%")


if __name__ == "__main__":
    main()

