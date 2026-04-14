"""
End-to-End RAG Pipeline Evaluator (LLM Integration Only).

This script evaluates the complete RAG pipeline including:
1. Staging accuracy (LLM TNM prediction)
2. Reasoning quality (LLM reasoning text)

Usage:
    # Full mode with LLM
    python scripts/evaluate_rag_pipeline.py

    # Limit queries for testing
    EVAL_MAX_QUERIES=10 python scripts/evaluate_rag_pipeline.py

    # Generate visualization report
    GENERATE_REPORT=true python scripts/evaluate_rag_pipeline.py
"""
import json
import statistics
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional
import sys
import os
import logging
from logging.handlers import RotatingFileHandler
from dataclasses import dataclass
from collections import Counter, defaultdict

# Add project root to path
root = Path(__file__).parent.parent
sys.path.insert(0, str(root))

# Configure logging FIRST to avoid initialization issues
handler = RotatingFileHandler('eval_rag_pipeline.log', maxBytes=10*1024*1024, backupCount=5)
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.handlers:
    logger.addHandler(handler)

# LLM and RAG related imports
try:
    from api.llm_integration import LLMProvider
    from api.rag_reasoning import extract_recommendation, RAGReasoningEngine
    LLM_AVAILABLE = True
except ImportError:
    LLM_AVAILABLE = False
    logger.warning("LLM integration not available, using fallback mode")

# Reasoning Quality Evaluator
try:
    from api.reasoning_quality_evaluator import ReasoningQualityEvaluator
    RQE_AVAILABLE = True
except ImportError:
    RQE_AVAILABLE = False
    logger.warning("ReasoningQualityEvaluator not available, using fallback metrics")

# 默认生成报告和可视化
GENERATE_REPORT = os.getenv('GENERATE_REPORT', 'true').lower() not in ('false', '0', 'no')


@dataclass
class StagingMetrics:
    """分期准确度指标"""
    t_correct: bool = False
    n_correct: bool = False
    m_correct: bool = False
    tnm_correct: bool = False
    t_mae: int = 0
    n_mae: int = 0


@dataclass
class ConfusionMatrix:
    """混淆矩阵数据"""
    matrix: Dict[Tuple[int, int], int]
    labels: List[int]


def load_jsonl(path: Path) -> List[dict]:
    """Load JSONL file"""
    entries = []
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def normalize_stage(stage: Any, stage_type: str = 'T') -> int:
    """
    标准化分期为数值，兼容字符串输入

    Args:
        stage: 分期值 (可以是 "T3", 3, "N1", "0", etc.)
        stage_type: 'T', 'N', 或 'M'
    """
    if stage is None:
        return -1
    s = str(stage).upper().strip()

    # 移除前缀 (T/N/M)
    if s.startswith(('T', 'N', 'M')):
        s = s[1:]

    # 处理特殊情况
    if s == '4A':
        return 4
    if s == '4B':
        return 4
    if s == '3A':
        return 3
    if s == '3B':
        return 3

    try:
        return int(float(s))
    except (ValueError, TypeError):
        return -1


def compute_staging_metrics(prediction: dict, true_t_str: str, true_n_str: str, true_m_str: str) -> StagingMetrics:
    """计算分期准确度指标"""
    # 标准化 ground truth
    true_t = normalize_stage(true_t_str, 'T')
    true_n = normalize_stage(true_n_str, 'N')
    true_m = normalize_stage(true_m_str, 'M')

    if not prediction or isinstance(prediction, str):
        return StagingMetrics()

    # 提取预测分期
    pred_t_str = prediction.get('recommended_t_stage', '')
    pred_n_str = prediction.get('recommended_n_stage', '')
    pred_m_str = prediction.get('recommended_m_stage', '')

    pred_t = normalize_stage(pred_t_str, 'T')
    pred_n = normalize_stage(pred_n_str, 'N')
    pred_m = normalize_stage(pred_m_str, 'M')

    # 计算准确率
    t_correct = (pred_t == true_t) and (pred_t >= 0) and (true_t >= 0)
    n_correct = (pred_n == true_n) and (pred_n >= 0) and (true_n >= 0)
    m_correct = (pred_m == true_m) and (pred_m >= 0) and (true_m >= 0)
    tnm_correct = t_correct and n_correct and m_correct

    # 计算 MAE
    t_mae = abs(pred_t - true_t) if (pred_t >= 0 and true_t >= 0) else 0
    n_mae = abs(pred_n - true_n) if (pred_n >= 0 and true_n >= 0) else 0

    return StagingMetrics(
        t_correct=t_correct,
        n_correct=n_correct,
        m_correct=m_correct,
        tnm_correct=tnm_correct,
        t_mae=t_mae,
        n_mae=n_mae
    )


def fallback_staging_prediction(similar_cases: List[dict]) -> dict:
    """
    基于相似病例统计的 fallback 分期预测（不需要 LLM）
    """
    t_stages = []
    n_stages = []
    m_stages = []

    for c in similar_cases:
        meta = c.get('metadata', c)
        t = meta.get('t_stage')
        n = meta.get('n_stage')
        m = meta.get('m_stage')
        if t is not None:
            t_stages.append(t)
        if n is not None:
            n_stages.append(n)
        if m is not None:
            m_stages.append(m)

    # 统计投票
    t_stage = Counter(t_stages).most_common(1)[0][0] if t_stages else 'T3'
    n_stage = Counter(n_stages).most_common(1)[0][0] if n_stages else 'N0'
    m_stage = Counter(m_stages).most_common(1)[0][0] if m_stages else 'M0'

    # 标准化分期格式
    def format_stage(s, prefix):
        s_str = str(s)
        if s_str.startswith(prefix):
            return s_str
        return f"{prefix}{s_str}"

    return {
        'recommended_t_stage': format_stage(t_stage, 'T'),
        'recommended_n_stage': format_stage(n_stage, 'N'),
        'recommended_m_stage': format_stage(m_stage, 'M'),
        'confidence': 0.7,
        'reasoning': '基于相似病例统计投票（Fallback模式，无LLM）',
        'is_fallback': True
    }


def compute_confusion_matrices(results: List[dict]) -> Dict[str, ConfusionMatrix]:
    """
    计算 T/N/M 分期的混淆矩阵

    Returns:
        {'t': ConfusionMatrix, 'n': ConfusionMatrix, 'm': ConfusionMatrix}
    """
    matrices = {}

    for stage_type in ['t', 'n', 'm']:
        confusions: Dict[Tuple[int, int], int] = defaultdict(int)
        all_labels = set()

        for r in results:
            if not r.get('success', False):
                continue
            staging = r.get('staging', {})
            true_str = staging.get(f'true_{stage_type}', '')
            pred_dict = staging.get('prediction', {})
            if not pred_dict or isinstance(pred_dict, str):
                continue

            pred_str = pred_dict.get(f'recommended_{stage_type}_stage', '')
            true_val = normalize_stage(true_str, stage_type.upper())
            pred_val = normalize_stage(pred_str, stage_type.upper())

            if true_val >= 0 and pred_val >= 0:
                confusions[(true_val, pred_val)] += 1
                all_labels.add(true_val)
                all_labels.add(pred_val)

        labels = sorted(list(all_labels))
        matrices[stage_type] = ConfusionMatrix(
            matrix=dict(confusions),
            labels=labels
        )

    return matrices


def export_incorrect_cases(results: List[dict], output_path: Path):
    """导出分期不正确的案例到 JSONL 文件（注意：这些案例评估流程是成功的，只是分期预测不正确）"""
    incorrect_cases = []
    error_cases = []

    for r in results:
        if not r.get('success', False) or r.get('is_fallback_mode', False):
            error_cases.append(r)
        else:
            staging = r.get('staging', {})
            if not staging.get('tnm_correct', False):
                incorrect_cases.append(r)

    # 合并：错误案例在前，不正确案例在后
    all_cases = error_cases + incorrect_cases

    with output_path.open('w', encoding='utf-8') as f:
        for case in all_cases:
            f.write(json.dumps(case, ensure_ascii=False) + '\n')

    total = len(all_cases)
    logger.info(f"Exported {total} cases (errors: {len(error_cases)}, incorrect: {len(incorrect_cases)}) to {output_path}")
    return total, len(error_cases), len(incorrect_cases)


def evaluate_single_query(
    entry: dict,
    reasoning_engine=None,
    evaluator=None
) -> dict:
    """
    使用 RAGReasoningEngine 评估单个查询

    Args:
        entry: 评估数据条目
        reasoning_engine: RAGReasoningEngine 实例
        evaluator: ReasoningQualityEvaluator 实例
    """
    query_patient_id = str(entry.get('query_patient_id', ''))

    # Ground truth
    true_t = entry.get('t_stage', '')
    true_n = entry.get('n_stage', '')
    true_m = entry.get('m_stage', '')

    # 1. 使用 RAGReasoningEngine 进行检索和推理
    try:
        query_patient = entry.get('query_patient', {})
        # 设置 patient_id 以便 RAGReasoningEngine 保存相似病例
        query_patient['patient_id'] = query_patient_id

        # 预处理性别字段，将字符串转换为数值
        if 'sex' in query_patient and isinstance(query_patient['sex'], str):
            sex_map = {"Female": 0, "Male": 1, "女": 0, "男": 1}
            query_patient['sex'] = sex_map.get(query_patient['sex'], 0)

        # 预处理位置字段，将字符串转换为数值
        if 'location' in query_patient and isinstance(query_patient['location'], str):
            location_map = {
                "Cardia/Fundus": 0, "贲门、胃底": 0,
                "Body/Angle": 1, "Body": 1, "胃体": 1,
                "Antrum/Pylorus": 2, "Angle/Antrum": 2, "胃角、胃窦": 2,
                "Multiple Sites": 3, "Whole stomach": 3, "Whole Stomach": 3, "全胃": 3
            }
            query_patient['location'] = location_map.get(query_patient['location'], 0)
        # 预处理肿瘤大小字段
        if 'tumorSize' in query_patient:
            tumor_size = query_patient['tumorSize']
            query_patient['tumor_length'] = float(tumor_size.get('length', 0))
            query_patient['tumor_thickness'] = float(tumor_size.get('thickness', 0))
        else:
            query_patient['tumor_length'] = 0
            query_patient['tumor_thickness'] = 0

        # 预处理生物标志物字段
        if 'biomarkers' in query_patient:
            biomarkers = query_patient['biomarkers']
            # 注意：这里应该使用 cea_positive 和 ca199_positive 字段，而不是直接使用 cea 和 ca199
            query_patient['cea'] = 1 if biomarkers.get('cea_positive', False) else 0
            query_patient['ca199'] = 1 if biomarkers.get('ca199_positive', False) else 0
        else:
            query_patient['cea'] = 0
            query_patient['ca199'] = 0

        # 调用 retrieve_and_reason 方法（使用与 rag_reasoning.py 一致的策略）
        rag_report = reasoning_engine.retrieve_and_reason(
            query_patient=query_patient,
            k=5,
            log_metrics=True
        )

        # 提取相似病例的 patient_id
        retrieved_ids = [case['patient_id'] for case in rag_report.similar_cases[:5]]

        # 2. 从 RAG 报告中提取预测结果
        prediction = extract_recommendation(rag_report.rag_reasoning)

        # 3. 计算分期准确度指标
        staging_metrics = compute_staging_metrics(prediction, true_t, true_n, true_m)

        # 4. 计算推理质量指标（使用 ReasoningQualityEvaluator）
        if evaluator and RQE_AVAILABLE:
            reasoning_metrics = evaluator.evaluate_to_dict(
                rag_report.rag_reasoning,
                query_patient,
                rag_report.similar_cases
            )
        else:
            # Fallback 指标
            reasoning_metrics = {
                'concept_coverage': 0.5,
                'has_reasoning': bool(rag_report.rag_reasoning and len(rag_report.rag_reasoning) > 50),
                'citations_count': len(retrieved_ids),
                'text_length': len(rag_report.rag_reasoning) if rag_report.rag_reasoning else 0,
                'rule_based_score': 4,
                'medical_correctness': 1,
                'logical_coherence': 1,
                'evidence_sufficiency': 1,
                'clarity': 1,
                'is_fallback': True
            }

        return {
            'query_id': entry.get('query_id'),
            'query_patient_id': query_patient_id,
            'success': True,
            'is_fallback_mode': False,
            'staging': {
                't_correct': staging_metrics.t_correct,
                'n_correct': staging_metrics.n_correct,
                'm_correct': staging_metrics.m_correct,
                'tnm_correct': staging_metrics.tnm_correct,
                't_mae': staging_metrics.t_mae,
                'n_mae': staging_metrics.n_mae,
                'true_t': true_t,
                'true_n': true_n,
                'true_m': true_m,
                'prediction': prediction
            },
            'reasoning': reasoning_metrics,
            'raw_reasoning': rag_report.rag_reasoning
        }
    except Exception as e:
        logger.warning(f"Evaluation failed: {e}")
        # 使用 fallback 预测
        prediction = fallback_staging_prediction([])
        staging_metrics = compute_staging_metrics(prediction, true_t, true_n, true_m)
        reasoning_metrics = {
            'concept_coverage': 0.5,
            'has_reasoning': True,
            'citations_count': 0,
            'text_length': len(prediction.get('reasoning', '')),
            'rule_based_score': 3,
            'medical_correctness': 1,
            'logical_coherence': 1,
            'evidence_sufficiency': 1,
            'clarity': 0,
            'is_fallback': True
        }
        return {
            'query_id': entry.get('query_id'),
            'query_patient_id': query_patient_id,
            'success': False,
            'is_fallback_mode': True,
            'error': str(e),
            'staging': {
                't_correct': staging_metrics.t_correct,
                'n_correct': staging_metrics.n_correct,
                'm_correct': staging_metrics.m_correct,
                'tnm_correct': staging_metrics.tnm_correct,
                't_mae': staging_metrics.t_mae,
                'n_mae': staging_metrics.n_mae,
                'true_t': true_t,
                'true_n': true_n,
                'true_m': true_m,
                'prediction': prediction
            },
            'reasoning': reasoning_metrics,
            'raw_reasoning': prediction.get('reasoning', '')
        }


def aggregate_results(results: List[dict]) -> dict:
    """聚合评估结果"""
    successful = [r for r in results if r.get('success', False)]

    # 分期指标聚合
    if successful:
        staging = {
            't_accuracy': statistics.mean([1 if r['staging']['t_correct'] else 0 for r in successful]),
            'n_accuracy': statistics.mean([1 if r['staging']['n_correct'] else 0 for r in successful]),
            'm_accuracy': statistics.mean([1 if r['staging']['m_correct'] else 0 for r in successful]),
            'tnm_accuracy': statistics.mean([1 if r['staging']['tnm_correct'] else 0 for r in successful]),
            't_mae_mean': statistics.mean([r['staging']['t_mae'] for r in successful]),
            'n_mae_mean': statistics.mean([r['staging']['n_mae'] for r in successful]),
        }

        # 推理质量指标聚合
        reasoning = {
            'concept_coverage_mean': statistics.mean([r['reasoning']['concept_coverage'] for r in successful]),
            'has_reasoning_ratio': statistics.mean([1 if r['reasoning']['has_reasoning'] else 0 for r in successful]),
            'citations_count_mean': statistics.mean([r['reasoning']['citations_count'] for r in successful]),
            'text_length_mean': statistics.mean([r['reasoning']['text_length'] for r in successful]),
            'rule_based_score_mean': statistics.mean([r['reasoning']['rule_based_score'] for r in successful]),
            'medical_correctness_mean': statistics.mean([r['reasoning']['medical_correctness'] for r in successful]),
            'logical_coherence_mean': statistics.mean([r['reasoning']['logical_coherence'] for r in successful]),
            'evidence_sufficiency_mean': statistics.mean([r['reasoning']['evidence_sufficiency'] for r in successful]),
            'clarity_mean': statistics.mean([r['reasoning']['clarity'] for r in successful]),
        }

        fallback_count = sum(1 for r in successful if r.get('is_fallback_mode', False))
    else:
        staging = {
            't_accuracy': 0.0,
            'n_accuracy': 0.0,
            'm_accuracy': 0.0,
            'tnm_accuracy': 0.0,
            't_mae_mean': 0.0,
            'n_mae_mean': 0.0,
        }

        reasoning = {
            'concept_coverage_mean': 0.0,
            'has_reasoning_ratio': 0.0,
            'citations_count_mean': 0.0,
            'text_length_mean': 0.0,
            'rule_based_score_mean': 0.0,
            'medical_correctness_mean': 0.0,
            'logical_coherence_mean': 0.0,
            'evidence_sufficiency_mean': 0.0,
            'clarity_mean': 0.0,
        }

        fallback_count = 0

    return {
        'summary': {
            'total_queries': len(results),
            'successful_queries': len(successful),
            'success_rate': len(successful) / len(results) if results else 0.0,
            'is_fallback_mode': fallback_count == len(successful),
            'fallback_count': fallback_count
        },
        'staging': staging,
        'reasoning': reasoning,
        'per_query': results
    }


def print_results_summary(aggregated: dict):
    """打印评估结果摘要"""
    print("\n" + "="*80)
    print("RAG 全流程评估结果（LLM 模式）")
    print("="*80)

    summary = aggregated.get('summary', {})
    print(f"\n总查询数: {summary.get('total_queries', 0)}")
    print(f"成功数: {summary.get('successful_queries', 0)}")
    print(f"成功率: {summary.get('success_rate', 0):.2%}")
    if summary.get('is_fallback_mode'):
        print("模式: Fallback（无LLM，使用统计投票）")

    print("\n--- 分期准确度指标 ---")
    staging = aggregated.get('staging', {})
    print(f"T 分期准确率:   {staging.get('t_accuracy', 0):.2%}")
    print(f"N 分期准确率:   {staging.get('n_accuracy', 0):.2%}")
    print(f"M 分期准确率:   {staging.get('m_accuracy', 0):.2%}")
    print(f"TNM 联合准确率: {staging.get('tnm_accuracy', 0):.2%}")
    print(f"T 分期 MAE:    {staging.get('t_mae_mean', 0):.2f}")
    print(f"N 分期 MAE:    {staging.get('n_mae_mean', 0):.2f}")

    print("\n--- 推理质量指标 ---")
    reasoning = aggregated.get('reasoning', {})
    print(f"医学概念覆盖率:    {reasoning.get('concept_coverage_mean', 0):.2%}")
    print(f"包含推理过程比例:  {reasoning.get('has_reasoning_ratio', 0):.2%}")
    print(f"平均引用病例数:    {reasoning.get('citations_count_mean', 0):.2f}")
    print(f"平均推理文本长度:  {reasoning.get('text_length_mean', 0):.0f} 字符")
    print(f"规则质量评分:      {reasoning.get('rule_based_score_mean', 0):.2f} / 8.0")
    print(f"医学正确性:        {reasoning.get('medical_correctness_mean', 0):.2f} / 2.0")
    print(f"逻辑连贯性:        {reasoning.get('logical_coherence_mean', 0):.2f} / 2.0")
    print(f"证据充分性:        {reasoning.get('evidence_sufficiency_mean', 0):.2f} / 2.0")
    print(f"解释清晰度:        {reasoning.get('clarity_mean', 0):.2f} / 2.0")

    print("\n" + "="*80)


def print_confusion_matrices(confusion_matrices: Dict[str, ConfusionMatrix]):
    """打印混淆矩阵"""
    print("\n" + "="*80)
    print("混淆矩阵分析")
    print("="*80)

    for stage_type, cm in confusion_matrices.items():
        if not cm.labels:
            continue
        print(f"\n--- {stage_type.upper()} 分期混淆矩阵 ---")
        print("行: 真实值, 列: 预测值")
        print(f"{'':4}", end="")
        for label in cm.labels:
            print(f"{label:4}", end="")
        print()
        for true_label in cm.labels:
            print(f"{true_label:4}", end="")
            for pred_label in cm.labels:
                count = cm.matrix.get((true_label, pred_label), 0)
                print(f"{count:4}", end="")
            print()

    print("\n" + "="*80)


def generate_visualizations(aggregated: dict, confusion_matrices: Dict[str, ConfusionMatrix],
                             output_dir: Path):
    """
    生成 matplotlib 可视化图表

    Returns:
        生成的图表文件路径列表
    """
    try:
        import matplotlib.pyplot as plt
        import numpy as np
        MATPLOTLIB_AVAILABLE = True
    except ImportError:
        logger.warning("Matplotlib not available, skipping visualization")
        return []

    output_files = []

    # 设置中文字体支持
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS', 'sans-serif']
    plt.rcParams['axes.unicode_minus'] = False

    # 1. 分期准确率柱状图
    staging = aggregated.get('staging', {})
    accuracies = [
        staging.get('t_accuracy', 0),
        staging.get('n_accuracy', 0),
        staging.get('m_accuracy', 0),
        staging.get('tnm_accuracy', 0)
    ]
    labels = ['T', 'N', 'M', 'TNM']

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(labels, [a * 100 for a in accuracies], color=['#3498db', '#2ecc71', '#e74c3c', '#9b59b6'])
    ax.set_ylabel('Prediction Accuracy (%)')
    ax.set_title('TNM Staging Accuracy')
    ax.set_ylim(0, 100)

    # 添加数值标签
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{acc:.1%}',
                ha='center', va='bottom')

    acc_plot_path = output_dir / 'staging_accuracy.png'
    plt.tight_layout()
    plt.savefig(acc_plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    output_files.append(acc_plot_path)
    logger.info(f"Saved accuracy plot to {acc_plot_path}")

    # 2. 混淆矩阵热力图
    for stage_type, cm in confusion_matrices.items():
        if not cm.labels:
            continue

        labels = cm.labels
        n = len(labels)
        matrix = np.zeros((n, n), dtype=int)

        for i, true_label in enumerate(labels):
            for j, pred_label in enumerate(labels):
                matrix[i, j] = cm.matrix.get((true_label, pred_label), 0)

        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(matrix, cmap='Blues')

        # 设置标签
        ax.set_xticks(np.arange(n))
        ax.set_yticks(np.arange(n))
        ax.set_xticklabels([f'{stage_type.upper()}{l}' for l in labels])
        ax.set_yticklabels([f'{stage_type.upper()}{l}' for l in labels])
        ax.set_xlabel('Predicted Values')
        ax.set_ylabel('True Values')
        ax.set_title(f'{stage_type.upper()} Staging Confusion Matrix')

        # 在格子中添加数值
        for i in range(n):
            for j in range(n):
                text = ax.text(j, i, matrix[i, j],
                              ha="center", va="center",
                              color="white" if matrix[i, j] > matrix.max()/2 else "black")

        plt.colorbar(im, ax=ax)
        cm_plot_path = output_dir / f'confusion_matrix_{stage_type}.png'
        plt.tight_layout()
        plt.savefig(cm_plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        output_files.append(cm_plot_path)
        logger.info(f"Saved confusion matrix plot to {cm_plot_path}")

    return output_files


def extract_reasoning_from_raw(raw_reasoning: str) -> str:
    """
    从原始推理文本中提取reasoning部分
    
    Args:
        raw_reasoning: 原始推理文本
    
    Returns:
        提取的reasoning部分
    """
    import json
    import re
    
    if not raw_reasoning:
        return ""
    
    # 尝试从JSON中提取reasoning字段
    try:
        # 查找JSON对象
        json_candidates = list(re.finditer(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', raw_reasoning))
        for match in reversed(json_candidates):
            try:
                result = json.loads(match.group())
                if 'reasoning' in result:
                    return result['reasoning']
            except json.JSONDecodeError:
                continue
    except Exception:
        pass
    
    # 如果没有找到JSON或reasoning字段，返回原始文本
    return raw_reasoning


def format_reasoning_for_markdown(reasoning_text: str) -> str:
    """
    格式化推理文本，使其在Markdown中以分条形式显示
    
    Args:
        reasoning_text: 原始推理文本
    
    Returns:
        格式化后的Markdown文本
    """
    if not reasoning_text:
        return ""
    
    # 处理新的推理文本格式
    import re
    
    formatted = []
    
    # 提取相似病例分析部分
    similar_cases_pattern = r'【相似病例分析】\s*(.*?)\s*【综合推理】'
    similar_cases_match = re.search(similar_cases_pattern, reasoning_text, re.DOTALL)
    
    if similar_cases_match:
        similar_cases_content = similar_cases_match.group(1).strip()
        if similar_cases_content:
            formatted.append("**相似病例分析:**")
            # 按换行分割内容
            lines = similar_cases_content.split('\n')
            for line in lines:
                line = line.strip()
                if line:
                    formatted.append(f"- {line}")
    
    # 提取综合推理部分
    comprehensive_reasoning_pattern = r'【综合推理】\s*(.*?)\s*【最终结论】'
    reasoning_match = re.search(comprehensive_reasoning_pattern, reasoning_text, re.DOTALL)
    
    if reasoning_match:
        reasoning_content = reasoning_match.group(1).strip()
        if reasoning_content:
            formatted.append("\n**综合推理:**")
            # 按Step分割
            steps = re.split(r'Step \d+:', reasoning_content)
            if steps:
                for i, step in enumerate(steps[1:], 1):  # 跳过第一个空字符串
                    step_text = step.strip()
                    if step_text:
                        formatted.append(f"- **Step {i}:** {step_text}")
    
    # 处理最终结论
    conclusion_pattern = r'【最终结论】\s*(.*)'
    conclusion_match = re.search(conclusion_pattern, reasoning_text, re.DOTALL)
    
    if conclusion_match:
        conclusion_content = conclusion_match.group(1).strip()
        if conclusion_content:
            formatted.append("\n**最终结论:**")
            # 直接添加结论内容
            formatted.append(f"- {conclusion_content}")
    
    # 如果没有匹配到预期格式，返回原始文本
    if not formatted:
        return reasoning_text
    
    # 组合格式化后的文本
    return '\n'.join(formatted)


def generate_markdown_report(aggregated: dict, confusion_matrices: Dict[str, ConfusionMatrix],
                             output_path: Path, visualization_files: List[Path] = None):
    """生成易读的 Markdown 格式评估报告"""
    report = []
    report.append("# RAG 管道评估报告\n")
    report.append(f"> 生成时间: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    # 执行摘要
    report.append("\n## 📊 执行摘要\n")
    summary = aggregated.get('summary', {})

    report.append("\n### 整体统计\n")
    report.append("| 指标 | 数值 |\n")
    report.append("|------|------|\n")
    report.append(f"| 总查询数 | {summary.get('total_queries', 0)} |\n")
    report.append(f"| 评估成功数 | {summary.get('successful_queries', 0)} |\n")
    report.append(f"| 成功率 | {summary.get('success_rate', 0):.2%} |\n")

    staging = aggregated.get('staging', {})

    report.append("\n### 分期准确率\n")
    report.append("| 分期 | 准确率 |\n")
    report.append("|------|--------|\n")
    report.append(f"| T 分期 | {staging.get('t_accuracy', 0):.2%} |\n")
    report.append(f"| N 分期 | {staging.get('n_accuracy', 0):.2%} |\n")
    report.append(f"| M 分期 | {staging.get('m_accuracy', 0):.2%} |\n")
    report.append(f"| **TNM 联合** | **{staging.get('tnm_accuracy', 0):.2%}** |\n")

    report.append("\n### 分期误差 (MAE)\n")
    report.append("| 分期 | 平均绝对误差 |\n")
    report.append("|------|-------------|\n")
    report.append(f"| T 分期 | {staging.get('t_mae_mean', 0):.2f} |\n")
    report.append(f"| N 分期 | {staging.get('n_mae_mean', 0):.2f} |\n")

    # 推理质量
    report.append("\n## 💭 推理质量指标\n")
    reasoning = aggregated.get('reasoning', {})
    report.append("\n| 指标 | 数值 | 说明 |\n")
    report.append("|------|------|------|\n")
    report.append(f"| 医学概念覆盖率 | {reasoning.get('concept_coverage_mean', 0):.2%} | 推理中提到的相关医学概念比例 |\n")
    report.append(f"| 包含推理过程比例 | {reasoning.get('has_reasoning_ratio', 0):.2%} | 是否包含完整推理链条 |\n")
    report.append(f"| 平均引用病例数 | {reasoning.get('citations_count_mean', 0):.2f} | 推理中引用的相似病例数 |\n")
    report.append(f"| 平均推理文本长度 | {reasoning.get('text_length_mean', 0):.0f} 字符 | 推理的详细程度 |\n")
    report.append(f"| 规则质量评分 | {reasoning.get('rule_based_score_mean', 0):.2f} / 8.0 | 综合质量评分 |\n")
    report.append(f"| 医学正确性 | {reasoning.get('medical_correctness_mean', 0):.2f} / 2.0 | 医学术语使用正确性 |\n")
    report.append(f"| 逻辑连贯性 | {reasoning.get('logical_coherence_mean', 0):.2f} / 2.0 | 推理逻辑清晰度 |\n")
    report.append(f"| 证据充分性 | {reasoning.get('evidence_sufficiency_mean', 0):.2f} / 2.0 | 引用证据充分性 |\n")
    report.append(f"| 解释清晰度 | {reasoning.get('clarity_mean', 0):.2f} / 2.0 | 语言表达清晰度 |\n")

    # 混淆矩阵
    report.append("\n## 📈 混淆矩阵分析\n")
    report.append("> 行 = 真实值, 列 = 预测值\n")

    for stage_type, cm in confusion_matrices.items():
        if not cm.labels:
            continue
        report.append(f"\n### {stage_type.upper()} 分期\n")
        report.append("\n")

        # 表格形式
        report.append("| 真实\\预测 |")
        for label in cm.labels:
            report.append(f" {stage_type.upper()}{label} |")
        report.append("\n|-----|")
        for _ in cm.labels:
            report.append("-----|")
        report.append("\n")

        for true_label in cm.labels:
            report.append(f"| {stage_type.upper()}{true_label} |")
            for pred_label in cm.labels:
                count = cm.matrix.get((true_label, pred_label), 0)
                # 高亮对角线（正确预测）
                if true_label == pred_label:
                    report.append(f" **{count}** |")
                else:
                    report.append(f" {count} |")
            report.append("\n")

    # 推理文本表格
    report.append("\n## 📝 详细推理记录\n")
    report.append("> 每个查询的TNM预测、实际分期及推理文本\n")
    report.append("\n| 查询ID | 患者ID | T预测 | T实际 | N预测 | N实际 | M预测 | M实际 | TNM正确 | 推理文本 |\n")
    report.append("|--------|--------|-------|-------|-------|-------|-------|-------|---------|----------|\n")

    per_query = aggregated.get('per_query', [])
    for r in per_query:
        if not r.get('success', False):
            continue

        staging = r.get('staging', {})
        pred = staging.get('prediction', {})
        if not pred or isinstance(pred, str):
            continue

        pred_t = pred.get('recommended_t_stage', '')
        pred_n = pred.get('recommended_n_stage', '')
        pred_m = pred.get('recommended_m_stage', '')
        true_t = staging.get('true_t', '')
        true_n = staging.get('true_n', '')
        true_m = staging.get('true_m', '')
        tnm_correct = '✓' if staging.get('tnm_correct', False) else '✗'

        # 提取推理文本中的reasoning部分
        raw_reasoning = r.get('raw_reasoning', '')
        reasoning_text = extract_reasoning_from_raw(raw_reasoning)
        # 格式化推理文本，使其在Markdown中以分条形式显示
        reasoning_text = format_reasoning_for_markdown(reasoning_text)
        # 清理推理文本中的管道符，避免破坏表格
        reasoning_text = reasoning_text.replace('|', '\\|')
        # 将换行符替换为HTML换行标签，以在表格中正确显示
        reasoning_text = reasoning_text.replace('\n', '<br>')
        # 不再截断，保证完整记录

        report.append(f"| {r.get('query_id', '')} | {r.get('query_patient_id', '')} | {pred_t} | {true_t} | {pred_n} | {true_n} | {pred_m} | {true_m} | {tnm_correct} | {reasoning_text} |\n")

    # 可视化文件
    if visualization_files:
        report.append("\n## 🖼️ 可视化图表\n")
        for vf in visualization_files:
            report.append(f"- {vf.name}\n")

    report.append("\n---\n")
    report.append("\n*本报告由 `evaluate_rag_pipeline.py` 自动生成\n")

    with output_path.open('w', encoding='utf-8') as f:
        f.write(''.join(report))

    logger.info(f"Markdown report saved to {output_path}")


def main():
    """主函数"""
    eval_file = root / "data" / "retrieval_eval.jsonl"
    output_dir = root / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not eval_file.exists():
        print(f"Evaluation file not found: {eval_file}")
        print("Please run scripts/generate_retrieval_eval_dataset.py first")
        return

    print("="*80)
    print("RAG Pipeline Evaluator (LLM Integration Only)")
    print("="*80)

    print(f"\n生成报告: {GENERATE_REPORT}")

    print("\n加载评估数据...")
    entries = load_jsonl(eval_file)
    print(f"加载了 {len(entries)} 个评估查询")

    # 限制评估数量（用于测试）
    max_queries = os.getenv('EVAL_MAX_QUERIES', None)
    if max_queries:
        entries = entries[:int(max_queries)]
        print(f"限制评估数量为: {len(entries)}")

    # 初始化 RAGReasoningEngine
    reasoning_engine = None
    try:
        reasoning_engine = RAGReasoningEngine()
        print("\n✓ RAG Reasoning Engine 已加载")
    except Exception as e:
        print(f"\n⚠ RAG Reasoning Engine 加载失败: {e}")
        print("使用 fallback 模式")
        return

    # 初始化 ReasoningQualityEvaluator
    evaluator = None
    if RQE_AVAILABLE:
        try:
            evaluator = ReasoningQualityEvaluator()
            print("✓ ReasoningQualityEvaluator 已加载")
        except Exception as e:
            logger.warning(f"Failed to initialize ReasoningQualityEvaluator: {e}")

    # 单次评估
    results = []
    for i, entry in enumerate(entries):
        print(f"\r评估进度: {i+1}/{len(entries)}", end='')
        try:
            result = evaluate_single_query(entry, reasoning_engine, evaluator)
            results.append(result)
        except Exception as e:
            logger.exception(f"Error evaluating query {entry.get('query_id')}: {e}")
            results.append({
                'query_id': entry.get('query_id'),
                'query_patient_id': entry.get('query_patient_id'),
                'success': False,
                'error': str(e)
            })
    main_results = aggregate_results(results)

    print("\n\n聚合结果...")

    # 保存结果
    output_file = output_dir / "rag_pipeline_evaluation.json"
    full_output = {
        'main': main_results
    }
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(full_output, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存至: {output_file}")

    # 计算混淆矩阵
    confusion_matrices = compute_confusion_matrices(main_results.get('per_query', []))

    # 导出分期不正确和错误的案例
    incorrect_cases_path = output_dir / "incorrect_cases.jsonl"
    total, num_errors, num_incorrect = export_incorrect_cases(
        main_results.get('per_query', []), incorrect_cases_path
    )
    print(f"\n案例导出完成:")
    print(f"  - 评估流程错误案例: {num_errors} 个")
    print(f"  - 分期预测不正确案例: {num_incorrect} 个")
    print(f"  - 总计: {total} 个")
    print(f"  - 导出文件: {incorrect_cases_path}")

    # 打印摘要
    print_results_summary(main_results)
    print_confusion_matrices(confusion_matrices)

    # 生成可视化图表
    visualization_files = []
    if GENERATE_REPORT:
        print("\n📊 正在生成可视化图表...")
        try:
            visualization_files = generate_visualizations(
                main_results, confusion_matrices, output_dir
            )
            if visualization_files:
                print(f"✓ 生成了 {len(visualization_files)} 个可视化图表:")
                for vf in visualization_files:
                    print(f"  - {vf.name}")
        except Exception as e:
            print(f"⚠ 可视化生成失败: {e}")
            logger.warning(f"Visualization generation failed: {e}")

    # 生成 Markdown 报告
    if GENERATE_REPORT:
        report_path = output_dir / "rag_pipeline_report.md"
        print(f"\n📝 正在生成 Markdown 报告...")
        try:
            generate_markdown_report(main_results, confusion_matrices, report_path, visualization_files)
            print(f"✓ Markdown 报告已生成: {report_path}")
        except Exception as e:
            print(f"⚠ 报告生成失败: {e}")
            logger.warning(f"Report generation failed: {e}")

    print("\n" + "="*80)
    print("✅ 评估完成！")
    print("="*80)


if __name__ == "__main__":
    main()