"""Generate evaluation report from RAG retrieval assessment results (Second Edition - Fixed).

This script (Second Edition - Fixed):
1. Runs pathology text similarity analysis (pathology_text_similarity.py)
2. Runs End-to-End RAG pipeline evaluation (evaluate_rag_pipeline.py)
3. Generates a comprehensive markdown report

Usage:
    python scripts/run_full_evaluation.py
"""
import json
import subprocess
import sys
from pathlib import Path
from datetime import datetime


def run_command(cmd: list, description: str) -> bool:
    """Run a shell command and print output"""
    print(f"\n{'='*60}")
    print(f"Running: {description}")
    print(f"Command: {' '.join(cmd)}")
    print('='*60)

    result = subprocess.run(cmd, capture_output=False, text=True)
    return result.returncode == 0


def load_json_file(path: Path) -> dict:
    """Load JSON file"""
    if path.exists():
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}


def generate_markdown_report_v2(results_dir: Path) -> str:
    """Generate comprehensive markdown report from Second Edition evaluation results"""

    # Load all results
    pipeline_results = load_json_file(results_dir / "rag_pipeline_evaluation.json")
    pathology_similarity = load_json_file(results_dir / "pathology_similarity" / "similarity_scores.json")

    report = []
    report.append("# RAG 检索系统评估报告（第二版 - 修复版）")
    report.append(f"\n生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    # Section 1: Executive Summary
    report.append("## 1. 执行摘要\n")

    if pipeline_results:
        report.append("### 1.1 全流程评估亮点\n")
        summary = pipeline_results.get('summary', {})
        retrieval = pipeline_results.get('retrieval', {})
        staging = pipeline_results.get('staging', {})
        reasoning = pipeline_results.get('reasoning', {})

        report.append("| 类别 | 指标 | 数值 |")
        report.append("|------|------|------|")
        report.append(f"| 检索 | Precision@5 | {retrieval.get('precision@5', 0):.4f} |")
        report.append(f"| 检索 | MAP | {retrieval.get('map', 0):.4f} |")
        report.append(f"| 分期 | T 分期准确率 | {staging.get('t_accuracy', 0):.2%} |")
        report.append(f"| 分期 | TNM 联合准确率 | {staging.get('tnm_accuracy', 0):.2%} |")
        report.append(f"| 推理 | 医学概念覆盖率 | {reasoning.get('concept_coverage_mean', 0):.2%} |")
        report.append(f"| 推理 | 规则质量评分 | {reasoning.get('rule_based_score_mean', 0):.2f} / 8.0 |\n")

        mode_note = ""
        if summary.get('is_fallback_mode'):
            mode_note = " (Fallback模式：无LLM，使用统计投票和已有检索结果"
        report.append(f"**评估模式**: {mode_note or '完整模式'}\n")

    # Section 2: End-to-End RAG Pipeline Results
    report.append("## 2. 全流程 RAG 评估结果\n")

    if pipeline_results:
        summary = pipeline_results.get('summary', {})
        report.append("### 2.1 评估概览\n")
        report.append(f"- 总查询数: {summary.get('total_queries', 0)}\n")
        report.append(f"- 成功数: {summary.get('successful_queries', 0)}\n")
        report.append(f"- 成功率: {summary.get('success_rate', 0):.2%}\n")
        if summary.get('is_fallback_mode'):
            report.append("- 模式: Fallback（无LLM，使用统计投票\n")

        report.append("### 2.2 检索质量指标\n")
        retrieval = pipeline_results.get('retrieval', {})
        report.append("| 指标 | 数值 |")
        report.append("|------|------|")
        report.append(f"| Precision@1 | {retrieval.get('precision@1', 0):.4f} |")
        report.append(f"| Precision@3 | {retrieval.get('precision@3', 0):.4f} |")
        report.append(f"| Precision@5 | {retrieval.get('precision@5', 0):.4f} |")
        report.append(f"| Recall@5 | {retrieval.get('recall@5', 0):.4f} |")
        report.append(f"| MAP | {retrieval.get('map', 0):.4f} |")
        report.append(f"| MRR | {retrieval.get('mrr', 0):.4f} |")
        report.append(f"| nDCG@5 | {retrieval.get('ndcg@5', 0):.4f} |\n")

        report.append("### 2.3 分期准确度指标\n")
        staging = pipeline_results.get('staging', {})
        report.append("| 指标 | 数值 |")
        report.append("|------|------|")
        report.append(f"| T 分期准确率 | {staging.get('t_accuracy', 0):.2%} |")
        report.append(f"| N 分期准确率 | {staging.get('n_accuracy', 0):.2%} |")
        report.append(f"| M 分期准确率 | {staging.get('m_accuracy', 0):.2%} |")
        report.append(f"| TNM 联合准确率 | {staging.get('tnm_accuracy', 0):.2%} |")
        report.append(f"| T 分期 MAE | {staging.get('t_mae_mean', 0):.2f} |")
        report.append(f"| N 分期 MAE | {staging.get('n_mae_mean', 0):.2f} |\n")

        report.append("### 2.4 推理质量指标\n")
        reasoning = pipeline_results.get('reasoning', {})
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
        report.append(f"| 解释清晰度 | {reasoning.get('clarity_mean', 0):.2f} / 2.0 |\n")

    # Section 3: Pathology Text Similarity
    report.append("## 3. 病理文本相似度分析\n")

    path_stats = pathology_similarity.get("statistics", {})
    if path_stats:
        report.append("### 3.1 相似度分数统计\n")
        report.append("| 相似度类型 | 平均分 | 最小值 | 最大值 | 样本数 |")
        report.append("|------------|--------|--------|--------|--------|")
        for dim, stats in path_stats.items():
            if isinstance(stats, dict):
                report.append(
                    f"| {dim} | "
                    f"{stats.get('mean', 0):.4f} | "
                    f"{stats.get('min', 0):.4f} | "
                    f"{stats.get('max', 0):.4f} | "
                    f"{stats.get('count', 0)} |"
                )
        report.append("")

    # Section 4: Recommendations
    report.append("## 4. 结论与建议\n")
    report.append("基于第二版（修复版）评估结果，我们提出以下建议：\n")

    if pipeline_results:
        staging = pipeline_results.get('staging', {})
        reasoning = pipeline_results.get('reasoning', {})
        report.append(f"1. **分期性能**: T 分期准确率 {staging.get('t_accuracy', 0):.1%}，TNM 联合准确率 {staging.get('tnm_accuracy', 0):.1%}\n")
        report.append(f"2. **推理质量**: 规则质量评分 {reasoning.get('rule_based_score_mean', 0):.1f}/8.0，医学概念覆盖率 {reasoning.get('concept_coverage_mean', 0):.1%}\n")
        report.append("3. **后续工作**: 配置好 LLM 后，可重新运行 FULL_MODE=true 进行完整评估\n")

    report.append("\n---\n")
    report.append("*本报告由 RAG 检索评估系统（第二版 - 修复版）自动生成*\n")
    report.append("*评估计划参考：docs/RAG_RETRIEVAL_EVALUATION_PLAN.md*\n")
    report.append("*修复记录见文档第8章*\n")

    return "\n".join(report)


def main():
    """Main function to run full evaluation pipeline (Second Edition - Fixed)"""
    root = Path(__file__).parent.parent
    results_dir = root / "outputs"

    print("="*60)
    print("RAG 检索系统完整评估流程（第二版 - 修复版）")
    print("="*60)

    # Step 1: Run pathology similarity analysis
    if not run_command(
        [sys.executable, str(root / "scripts" / "pathology_text_similarity.py")],
        "Step 1: Running pathology text similarity analysis"
    ):
        print("Warning: Pathology similarity analysis had issues, continuing...")

    # Step 2: Run End-to-End RAG Pipeline Evaluation (Lightweight mode)
    print("\n" + "="*60)
    print("Step 2: Running End-to-End RAG Pipeline Evaluation (Lightweight)")
    print("="*60)
    if not run_command(
        [sys.executable, str(root / "scripts" / "evaluate_rag_pipeline.py")],
        "Step 2: Running End-to-End RAG Pipeline Evaluation"
    ):
        print("Warning: Pipeline evaluation had issues, continuing...")

    # Step 3: Generate report (V2 - Fixed)
    print("\n" + "="*60)
    print("Step 3: Generating evaluation report (V2 - Fixed)")
    print("="*60)

    report = generate_markdown_report_v2(results_dir)

    report_file = results_dir / "evaluation_report_v2.md"
    report_file.parent.mkdir(parents=True, exist_ok=True)
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(report)

    print(f"\nGenerated report: {report_file}")
    print("\n" + "="*60)
    print("Evaluation Complete!")
    print("="*60)

    # Print summary
    print("\n### Report Preview ###")
    print(report[:4000])


if __name__ == "__main__":
    main()
