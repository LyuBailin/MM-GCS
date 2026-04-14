"""
Generate Evaluation Reports in JSON and Markdown formats.

This script takes evaluation results and generates comprehensive reports.

Usage:
    python scripts/generate_evaluation_report.py --input outputs/evaluation_results.json --output-dir outputs/
"""
import json
import statistics
from pathlib import Path
from typing import Dict, List, Any
from datetime import datetime
import argparse


def load_json_file(path: Path) -> dict:
    """Load JSON file"""
    if path.exists():
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}


def generate_markdown_report(results: dict, title: str = "RAG 评估报告") -> str:
    """
    生成 Markdown 格式的评估报告

    Args:
        results: 评估结果字典
        title: 报告标题

    Returns:
        Markdown 格式的报告字符串
    """
    report = []
    report.append(f"# {title}")
    report.append(f"\n生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    # Section 1: Executive Summary
    report.append("## 1. 执行摘要\n")

    summary = results.get('summary', {})
    retrieval = results.get('retrieval', {})
    staging = results.get('staging', {})
    reasoning = results.get('reasoning', {})

    if retrieval and staging:
        report.append("### 1.1 关键指标\n")
        report.append("| 类别 | 指标 | 数值 |")
        report.append("|------|------|------|")
        report.append(f"| 检索 | Precision@5 | {retrieval.get('precision@5', 0):.4f} |")
        report.append(f"| 检索 | MAP | {retrieval.get('map', 0):.4f} |")
        report.append(f"| 分期 | T 分期准确率 | {staging.get('t_accuracy', 0):.2%} |")
        report.append(f"| 分期 | TNM 联合准确率 | {staging.get('tnm_accuracy', 0):.2%} |")
        if reasoning:
            report.append(f"| 推理 | 医学概念覆盖率 | {reasoning.get('concept_coverage_mean', 0):.2%} |")

    if summary:
        report.append("\n### 1.2 评估概览\n")
        report.append(f"- 总查询数: {summary.get('total_queries', 0)}")
        report.append(f"- 成功数: {summary.get('successful_queries', 0)}")
        report.append(f"- 成功率: {summary.get('success_rate', 0):.2%}")

    # Section 2: Retrieval Quality
    if retrieval:
        report.append("\n## 2. 检索质量指标\n")
        report.append("| 指标 | 数值 |")
        report.append("|------|------|")
        report.append(f"| Precision@1 | {retrieval.get('precision@1', 0):.4f} |")
        report.append(f"| Precision@3 | {retrieval.get('precision@3', 0):.4f} |")
        report.append(f"| Precision@5 | {retrieval.get('precision@5', 0):.4f} |")
        report.append(f"| Recall@5 | {retrieval.get('recall@5', 0):.4f} |")
        report.append(f"| MAP | {retrieval.get('map', 0):.4f} |")
        report.append(f"| MRR | {retrieval.get('mrr', 0):.4f} |")
        report.append(f"| nDCG@5 | {retrieval.get('ndcg@5', 0):.4f} |")

    # Section 3: Staging Accuracy
    if staging:
        report.append("\n## 3. 分期准确度指标\n")
        report.append("| 指标 | 数值 |")
        report.append("|------|------|")
        report.append(f"| T 分期准确率 | {staging.get('t_accuracy', 0):.2%} |")
        report.append(f"| N 分期准确率 | {staging.get('n_accuracy', 0):.2%} |")
        report.append(f"| M 分期准确率 | {staging.get('m_accuracy', 0):.2%} |")
        report.append(f"| TNM 联合准确率 | {staging.get('tnm_accuracy', 0):.2%} |")
        report.append(f"| T 分期 MAE | {staging.get('t_mae_mean', 0):.2f} |")
        report.append(f"| N 分期 MAE | {staging.get('n_mae_mean', 0):.2f} |")

    # Section 4: Reasoning Quality
    if reasoning:
        report.append("\n## 4. 推理质量指标\n")
        report.append("| 指标 | 数值 |")
        report.append("|------|------|")
        report.append(f"| 医学概念覆盖率 | {reasoning.get('concept_coverage_mean', 0):.2%} |")
        report.append(f"| 包含推理过程比例 | {reasoning.get('has_reasoning_ratio', 0):.2%} |")
        report.append(f"| 平均引用病例数 | {reasoning.get('citations_count_mean', 0):.2f} |")
        report.append(f"| 平均推理文本长度 | {reasoning.get('text_length_mean', 0):.0f} 字符 |")
        report.append(f"| 规则质量评分 | {reasoning.get('rule_based_score_mean', 0):.2f} / 8.0 |")
        report.append(f"| 医学正确性 | {reasoning.get('medical_correctness_mean', 0):.2f} / 2.0 |")
        report.append(f"| 逻辑连贯性 | {reasoning.get('logical_coherence_mean', 0):.2f} / 2.0 |")
        report.append(f"| 证据充分性 | {reasoning.get('evidence_sufficiency_mean', 0):.2f} / 2.0 |")
        report.append(f"| 解释清晰度 | {reasoning.get('clarity_mean', 0):.2f} / 2.0 |")

    # Section 5: Similarity Distribution
    sim_dist = results.get('similarity_distribution', {})
    if sim_dist:
        report.append("\n## 5. 相似度分布分析\n")
        report.append("| 维度 | 平均分 | 最小值 | 最大值 | 样本数 |")
        report.append("|------|--------|--------|--------|--------|")
        for dim, stats in sim_dist.items():
            if isinstance(stats, dict):
                report.append(
                    f"| {dim} | {stats.get('mean', 0):.4f} | "
                    f"{stats.get('min', 0):.4f} | "
                    f"{stats.get('max', 0):.4f} | "
                    f"{stats.get('count', 0)} |"
                )

    # Section 6: Recommendations
    report.append("\n## 6. 结论与建议\n")
    if staging and retrieval:
        t_acc = staging.get('t_accuracy', 0)
        p5 = retrieval.get('precision@5', 0)
        report.append(f"基于评估结果，我们观察到：\n")
        report.append(f"1. **检索性能**: Precision@5 = {p5:.1%}\n")
        report.append(f"2. **分期性能**: T 分期准确率 = {t_acc:.1%}\n")
        report.append("3. **后续工作**: 根据具体指标进行针对性优化\n")

    report.append("\n---\n")
    report.append("*本报告由评估报告生成器自动生成*\n")

    return "\n".join(report)


def generate_comparison_report(
    numeric_results: dict,
    multimodal_results: dict,
    title: str = "RAG 多模态对比评估报告"
) -> str:
    """
    生成对比报告（Markdown 格式）

    Args:
        numeric_results: 数值向量检索结果
        multimodal_results: 多模态检索结果
        title: 报告标题

    Returns:
        Markdown 格式的对比报告
    """
    report = []
    report.append(f"# {title}")
    report.append(f"\n生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    # Section 1: Executive Summary
    report.append("## 1. 执行摘要\n")

    num_ret = numeric_results.get('retrieval', {})
    mm_ret = multimodal_results.get('retrieval', {})
    num_stg = numeric_results.get('staging', {})
    mm_stg = multimodal_results.get('staging', {})

    if num_ret and mm_ret and num_stg and mm_stg:
        report.append("### 1.1 检索质量对比\n")
        report.append("| 指标 | 数值向量仅 | 五维度多模态 | 相对改进 |")
        report.append("|------|-----------|-------------|----------|")

        for metric in ['precision@1', 'precision@3', 'precision@5', 'map', 'mrr', 'ndcg@5']:
            num_val = num_ret.get(metric, 0)
            mm_val = mm_ret.get(metric, 0)
            if num_val > 0:
                improve_pct = ((mm_val - num_val) / num_val * 100)
                improve_str = f"{improve_pct:+.1f}%"
            else:
                improve_str = "N/A"
            report.append(f"| {metric} | {num_val:.4f} | {mm_val:.4f} | {improve_str} |")

        report.append("\n### 1.2 分期准确度对比\n")
        report.append("| 指标 | 数值向量仅 | 五维度多模态 | 绝对改进 |")
        report.append("|------|-----------|-------------|----------|")

        for metric in ['t_accuracy', 'n_accuracy', 'm_accuracy', 'tnm_accuracy']:
            num_val = num_stg.get(metric, 0)
            mm_val = mm_stg.get(metric, 0)
            improve_abs = (mm_val - num_val) * 100
            report.append(f"| {metric} | {num_val:.2%} | {mm_val:.2%} | {improve_abs:+.1f}% |")

        report.append("\n### 1.3 关键发现\n")
        p5_improve = ((mm_ret.get('precision@5', 0) - num_ret.get('precision@5', 0)) / max(num_ret.get('precision@5', 1e-6), 1e-6) * 100)
        t_acc_improve = (mm_stg.get('t_accuracy', 0) - num_stg.get('t_accuracy', 0)) * 100

        if p5_improve > 0:
            report.append(f"✅ **五维度多模态检索表现更优**：\n")
            report.append(f"- Precision@5 相对提升: {p5_improve:+.1f}%\n")
            report.append(f"- T 分期准确率绝对提升: {t_acc_improve:+.1f}%\n")
        elif p5_improve < 0:
            report.append(f"⚠️  **数值向量仅检索表现更优**，需要进一步分析原因。\n")
        else:
            report.append(f"⚖️  **两种检索方式表现相当**。\n")

    # Section 2: Detailed Results - Numeric Only
    report.append("\n## 2. 数值向量仅检索 (Numeric-Only) 详细结果\n")
    append_detailed_results_to_report(numeric_results, report)

    # Section 3: Detailed Results - Multimodal
    report.append("\n## 3. 五维度多模态检索 (Multimodal) 详细结果\n")
    append_detailed_results_to_report(multimodal_results, report)

    # Section 4: Similarity Distribution (Multimodal only)
    sim_dist = multimodal_results.get('similarity_distribution', {})
    if sim_dist:
        report.append("\n## 4. 五维度相似度分布分析\n")
        report.append("| 维度 | 平均分 | 最小值 | 最大值 | 样本数 |")
        report.append("|------|--------|--------|--------|--------|")
        for dim, stats in sim_dist.items():
            if isinstance(stats, dict):
                report.append(
                    f"| {dim} | {stats.get('mean', 0):.4f} | "
                    f"{stats.get('min', 0):.4f} | "
                    f"{stats.get('max', 0):.4f} | "
                    f"{stats.get('count', 0)} |"
                )

    # Section 5: Conclusions
    report.append("\n## 5. 结论与建议\n")

    if num_ret and mm_ret:
        report.append("### 5.1 检索质量分析\n")
        p5_num = num_ret.get('precision@5', 0)
        p5_mm = mm_ret.get('precision@5', 0)
        if p5_mm > p5_num:
            report.append("- 多模态检索在 Precision@5 上表现更优，说明图像特征和报告语义能够补充临床数值特征。\n")
        else:
            report.append("- 数值向量检索表现相当或更好，可能需要调整多模态融合权重。\n")

        report.append("\n### 5.2 分期准确度分析\n")
        t_num = num_stg.get('t_accuracy', 0)
        t_mm = mm_stg.get('t_accuracy', 0)
        if t_mm > t_num:
            report.append("- 多模态检索在 T 分期准确率上更优，说明多模态信息有助于 LLM 做出更准确的分期判断。\n")

        report.append("\n### 5.3 后续工作建议\n")
        report.append("1. **权重调优**: 可尝试调整五个维度的融合权重\n")
        report.append("2. **样本分析**: 分析多模态检索表现不佳的病例，寻找改进点\n")
        report.append("3. **消融研究**: 进一步分析每个维度的单独贡献\n")

    report.append("\n---\n")
    report.append("*本报告由多模态对比评估报告生成器自动生成*\n")

    return "\n".join(report)


def append_detailed_results_to_report(results: dict, report: list):
    """将详细结果添加到报告中"""
    summary = results.get('summary', {})
    retrieval = results.get('retrieval', {})
    staging = results.get('staging', {})
    reasoning = results.get('reasoning', {})

    if summary:
        report.append(f"- 总查询数: {summary.get('total_queries', 0)}")
        report.append(f"- 成功数: {summary.get('successful_queries', 0)}")
        report.append(f"- 成功率: {summary.get('success_rate', 0):.2%}\n")

    if retrieval:
        report.append("**检索质量指标**:\n")
        report.append(f"- Precision@1: {retrieval.get('precision@1', 0):.4f}")
        report.append(f"- Precision@3: {retrieval.get('precision@3', 0):.4f}")
        report.append(f"- Precision@5: {retrieval.get('precision@5', 0):.4f}")
        report.append(f"- Recall@5: {retrieval.get('recall@5', 0):.4f}")
        report.append(f"- MAP: {retrieval.get('map', 0):.4f}")
        report.append(f"- MRR: {retrieval.get('mrr', 0):.4f}")
        report.append(f"- nDCG@5: {retrieval.get('ndcg@5', 0):.4f}\n")

    if staging:
        report.append("**分期准确度指标**:\n")
        report.append(f"- T 分期准确率: {staging.get('t_accuracy', 0):.2%}")
        report.append(f"- N 分期准确率: {staging.get('n_accuracy', 0):.2%}")
        report.append(f"- M 分期准确率: {staging.get('m_accuracy', 0):.2%}")
        report.append(f"- TNM 联合准确率: {staging.get('tnm_accuracy', 0):.2%}")
        report.append(f"- T 分期 MAE: {staging.get('t_mae_mean', 0):.2f}")
        report.append(f"- N 分期 MAE: {staging.get('n_mae_mean', 0):.2f}\n")

    if reasoning:
        report.append("**推理质量指标**:\n")
        report.append(f"- 医学概念覆盖率: {reasoning.get('concept_coverage_mean', 0):.2%}")
        report.append(f"- 包含推理过程比例: {reasoning.get('has_reasoning_ratio', 0):.2%}")
        report.append(f"- 平均引用病例数: {reasoning.get('citations_count_mean', 0):.2f}")
        report.append(f"- 平均推理文本长度: {reasoning.get('text_length_mean', 0):.0f} 字符")
        report.append(f"- 规则质量评分: {reasoning.get('rule_based_score_mean', 0):.2f} / 8.0")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='Generate evaluation reports from JSON results')
    parser.add_argument('--input', type=str, required=True,
                        help='Path to input JSON results file')
    parser.add_argument('--input-numeric', type=str, default=None,
                        help='Path to numeric-only results (for comparison mode)')
    parser.add_argument('--input-multimodal', type=str, default=None,
                        help='Path to multimodal results (for comparison mode)')
    parser.add_argument('--output-dir', type=str, default='outputs',
                        help='Output directory for reports')
    parser.add_argument('--title', type=str, default='RAG 评估报告',
                        help='Report title')

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 对比模式
    if args.input_numeric and args.input_multimodal:
        print("生成对比报告...")
        numeric_results = load_json_file(Path(args.input_numeric))
        multimodal_results = load_json_file(Path(args.input_multimodal))

        # 生成 Markdown 报告
        md_report = generate_comparison_report(numeric_results, multimodal_results, args.title)
        md_file = output_dir / "comparison_report.md"
        with open(md_file, 'w', encoding='utf-8') as f:
            f.write(md_report)
        print(f"✓ 对比报告 (Markdown) 已保存至: {md_file}")

        # 保存整合后的 JSON
        combined = {
            'numeric_only': numeric_results,
            'multimodal': multimodal_results,
            'generated_at': datetime.now().isoformat()
        }
        json_file = output_dir / "comparison_report.json"
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(combined, f, ensure_ascii=False, indent=2)
        print(f"✓ 对比报告 (JSON) 已保存至: {json_file}")

    # 单模式
    else:
        print(f"生成报告 from {args.input}...")
        results = load_json_file(Path(args.input))

        # 生成 Markdown 报告
        md_report = generate_markdown_report(results, args.title)
        md_file = output_dir / "evaluation_report.md"
        with open(md_file, 'w', encoding='utf-8') as f:
            f.write(md_report)
        print(f"✓ 报告 (Markdown) 已保存至: {md_file}")


if __name__ == "__main__":
    main()
