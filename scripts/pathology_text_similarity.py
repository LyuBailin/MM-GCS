"""Pathology Text Similarity Evaluator for gastric cancer ultrasound reports.

This module implements interpretable pathology text similarity metrics based on:
1. Medical concept overlap (location, echo pattern, tissue layers, boundary)
2. TNM staging feature similarity
3. Clinical relevance scoring

Usage:
    from pathology_text_similarity import PathologyTextSimilarityEvaluator

    evaluator = PathologyTextSimilarityEvaluator()
    scores = evaluator.compute_overall_similarity(report1, report2)
"""
from typing import Dict, List, Set, Tuple
import re
import json
from pathlib import Path
from collections import defaultdict


class PathologyTextSimilarityEvaluator:
    """病理文本相似度评估器"""

    # 医学关键词典
    MEDICAL_CONCEPTS = {
        'location': ['贲门', '胃底', '胃体', '胃角', '胃窦', '幽门', '全胃'],
        'echo': ['低回声', '等回声', '高回声', '混合回声', '无回声'],
        'layer': ['粘膜层', '粘膜下层', '固有肌层', '浆膜层', '浆膜下层'],
        'boundary': ['清晰', '模糊', '规则', '不规则', '分界清楚', '分界模糊'],
        'invasion': ['侵犯', '穿透', '累及', '侵及'],
        'embolus': ['脉管瘤栓', '神经侵犯', '神经纤维'],
    }

    def __init__(self):
        self.t_stage_keywords = {
            'T1': ['粘膜层', '粘膜下层'],
            'T2': ['固有肌层', '肌层'],
            'T3': ['浆膜下层', '浆膜'],
            'T4': ['侵犯周围', '穿透浆膜', '邻近器官', '食管']
        }

        self.n_stage_keywords = {
            'N0': ['未见转移', '0/'],
            'N_positive': ['转移', '见癌', '枚']
        }

        self.m_stage_keywords = {
            'M0': ['未见远处转移'],
            'M1': ['远处转移', '腹膜', '肝转移', '肺转移']
        }

    def extract_concepts(self, text: str) -> Dict[str, Set[str]]:
        """从文本中提取医学概念"""
        concepts = {}
        for category, keywords in self.MEDICAL_CONCEPTS.items():
            found = set()
            for kw in keywords:
                if kw in text:
                    found.add(kw)
            concepts[category] = found
        return concepts

    def compute_location_similarity(self, report1: str, report2: str) -> float:
        """计算位置相似度"""
        loc_map = {
            '贲门': 0, '胃底': 0,
            '胃体': 1, '胃角': 1,
            '胃窦': 2, '幽门': 2,
            '全胃': 3
        }
        c1 = self.extract_concepts(report1)['location']
        c2 = self.extract_concepts(report2)['location']

        if not c1 or not c2:
            return 0.5

        # 找到最相似的位置对
        max_sim = 0.0
        for l1 in c1:
            for l2 in c2:
                if l1 == l2:
                    max_sim = max(max_sim, 1.0)
                elif loc_map.get(l1, -1) == loc_map.get(l2, -1):
                    max_sim = max(max_sim, 0.5)
        return max_sim

    def compute_echo_similarity(self, report1: str, report2: str) -> float:
        """计算回声模式相似度"""
        c1 = self.extract_concepts(report1)['echo']
        c2 = self.extract_concepts(report2)['echo']

        if not c1 and not c2:
            return 0.5
        if not c1 or not c2:
            return 0.3

        # 计算 Jaccard 相似度
        intersection = len(c1 & c2)
        union = len(c1 | c2)
        return intersection / union if union > 0 else 0.0

    def compute_layer_similarity(self, report1: str, report2: str) -> float:
        """计算浸润层次相似度"""
        layer_order = ['粘膜层', '粘膜下层', '固有肌层', '浆膜层', '浆膜下层']

        def get_max_depth(report: str) -> int:
            c = self.extract_concepts(report)['layer']
            for i, layer in enumerate(reversed(layer_order)):
                if layer in c:
                    return len(layer_order) - 1 - i
            return -1

        d1 = get_max_depth(report1)
        d2 = get_max_depth(report2)

        if d1 == -1 or d2 == -1:
            return 0.5

        diff = abs(d1 - d2)
        if diff == 0:
            return 1.0
        elif diff == 1:
            return 0.7
        elif diff == 2:
            return 0.4
        else:
            return 0.1

    def compute_boundary_similarity(self, report1: str, report2: str) -> float:
        """计算边界特征相似度"""
        c1 = self.extract_concepts(report1)['boundary']
        c2 = self.extract_concepts(report2)['boundary']

        if not c1 and not c2:
            return 0.5
        if not c1 or not c2:
            return 0.3

        # 清晰/规则 vs 模糊/不规则
        clear_terms = {'清晰', '规则', '分界清楚'}
        unclear_terms = {'模糊', '不规则', '分界模糊'}

        def categorize(concepts: Set[str]) -> str:
            if any(c in clear_terms for c in concepts):
                return 'clear'
            elif any(c in unclear_terms for c in concepts):
                return 'unclear'
            return 'unknown'

        cat1 = categorize(c1)
        cat2 = categorize(c2)

        if cat1 == 'unknown' or cat2 == 'unknown':
            return 0.5
        return 1.0 if cat1 == cat2 else 0.0

    def infer_t_stage(self, report: str) -> str:
        """从报告中推断 T 分期"""
        for stage, keywords in self.t_stage_keywords.items():
            for kw in keywords:
                if kw in report:
                    return stage
        return 'Unknown'

    def compute_t_stage_similarity(self, report1: str, report2: str) -> float:
        """计算 T 分期相似度"""
        t1 = self.infer_t_stage(report1)
        t2 = self.infer_t_stage(report2)

        if t1 == 'Unknown' or t2 == 'Unknown':
            return 0.5

        # 提取 T 分期数值
        def t_to_num(t: str) -> int:
            if t.startswith('T'):
                stage = t[1:]
                if stage.isdigit():
                    return int(stage)
                elif stage == '4a':
                    return 4
                elif stage == '4b':
                    return 5
            return -1

        n1 = t_to_num(t1)
        n2 = t_to_num(t2)

        if n1 == -1 or n2 == -1:
            return 0.5

        diff = abs(n1 - n2)
        if diff == 0:
            return 1.0
        elif diff == 1:
            return 0.7
        elif diff == 2:
            return 0.4
        else:
            return 0.1

    def compute_n_stage_similarity(self, report1: str, report2: str) -> float:
        """计算 N 分期相似度"""
        def extract_n_count(report: str) -> int:
            # 提取淋巴结转移数量
            pattern = r'(\d+)/(\d+)'
            matches = re.findall(pattern, report)
            if matches:
                total_positive = sum(int(m[0]) for m in matches)
                return total_positive
            # 检查是否有 N 分期关键词
            for kw in self.n_stage_keywords['N0']:
                if kw in report:
                    return 0
            return -1

        n1 = extract_n_count(report1)
        n2 = extract_n_count(report2)

        if n1 == -1 or n2 == -1:
            return 0.5

        # N 分期标准：N0=0, N1=1-2, N2=3-6, N3=7+
        def n_to_stage(n: int) -> int:
            if n <= 0:
                return 0
            elif n <= 2:
                return 1
            elif n <= 6:
                return 2
            else:
                return 3

        s1 = n_to_stage(n1)
        s2 = n_to_stage(n2)

        diff = abs(s1 - s2)
        if diff == 0:
            return 1.0
        elif diff == 1:
            return 0.6
        else:
            return 0.2

    def compute_m_stage_similarity(self, report1: str, report2: str) -> float:
        """计算 M 分期相似度"""
        def infer_m_stage(report: str) -> str:
            for kw in self.m_stage_keywords['M1']:
                if kw in report:
                    return 'M1'
            return 'M0'

        m1 = infer_m_stage(report1)
        m2 = infer_m_stage(report2)

        return 1.0 if m1 == m2 else 0.0

    def compute_overall_similarity(
        self,
        report1: str,
        report2: str,
        weights: Dict[str, float] = None
    ) -> Dict[str, float]:
        """计算综合文本相似度

        Args:
            report1: 第一份病理报告
            report2: 第二份病理报告
            weights: 各维度权重配置

        Returns:
            包含各维度相似度和综合相似度的字典
        """
        if weights is None:
            weights = {
                'location': 0.20,
                'echo': 0.15,
                'layer': 0.20,
                't_stage': 0.25,
                'boundary': 0.20
            }

        scores = {
            'location': self.compute_location_similarity(report1, report2),
            'echo': self.compute_echo_similarity(report1, report2),
            'layer': self.compute_layer_similarity(report1, report2),
            't_stage': self.compute_t_stage_similarity(report1, report2),
            'boundary': self.compute_boundary_similarity(report1, report2),
            'n_stage': self.compute_n_stage_similarity(report1, report2),
            'm_stage': self.compute_m_stage_similarity(report1, report2)
        }

        # 计算加权和
        overall = sum(scores[k] * weights.get(k, 0.15) for k in weights)
        scores['overall'] = overall

        return scores


def compute_pathology_similarity_batch(
    query_reports: List[str],
    reference_reports: List[str],
    evaluator: PathologyTextSimilarityEvaluator = None
) -> Tuple[List[Dict[str, float]], Dict[str, List[float]]]:
    """批量计算病理文本相似度矩阵

    Args:
        query_reports: 查询报告列表
        reference_reports: 参考报告列表
        evaluator: 评估器实例（可选）

    Returns:
        (similarity_matrix, summary_stats)
        - similarity_matrix[i][j] = 第 i 个查询与第 j 个参考的相似度
        - summary_stats: 各维度相似度的统计信息
    """
    if evaluator is None:
        evaluator = PathologyTextSimilarityEvaluator()

    n, m = len(query_reports), len(reference_reports)
    all_scores = []

    for i, qr in enumerate(query_reports):
        row_scores = []
        for j, rr in enumerate(reference_reports):
            scores = evaluator.compute_overall_similarity(qr, rr)
            row_scores.append(scores)
        all_scores.append(row_scores)

    # 计算统计信息
    summary = defaultdict(list)
    for row in all_scores:
        for scores in row:
            for key, val in scores.items():
                summary[key].append(val)

    summary_stats = {k: sum(v)/len(v) if v else 0 for k, v in summary.items()}

    return all_scores, dict(summary_stats)


def evaluate_pathology_similarity_for_dataset(
    eval_file: str,
    output_file: str = None
) -> Dict:
    """对评估数据集中的 query-relevant 对计算病理文本相似度

    Args:
        eval_file: retrieval_eval.jsonl 文件路径
        output_file: 输出文件路径（可选）

    Returns:
        包含相似度分数和统计信息的字典
    """
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))

    # 加载评估数据
    eval_entries = []
    with open(eval_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                eval_entries.append(json.loads(line))

    print(f"Loaded {len(eval_entries)} evaluation entries")

    evaluator = PathologyTextSimilarityEvaluator()

    # 从 clinical_data_2019.json 加载患者数据以获取病理报告
    root = Path(__file__).parent.parent
    clinical_data_path = root / "gastric-scan-next" / "data" / "clinical_data_2019.json"

    patient_reports = {}
    if clinical_data_path.exists():
        with open(clinical_data_path, 'r', encoding='utf-8') as f:
            clinical_data = json.load(f)

        for pid, patient in clinical_data.items():
            pathology = patient.get('pathology', {})
            if isinstance(pathology, dict):
                report = pathology.get('type', '')
            else:
                report = str(pathology)
            patient_reports[str(pid)] = report

        print(f"Loaded {len(patient_reports)} patient reports from clinical_data_2019.json")
    else:
        print(f"Warning: Clinical data not found at {clinical_data_path}")

    # 存储每对的相似度分数
    all_pair_scores = []
    dimension_stats = defaultdict(list)

    for entry in eval_entries:
        # 从查询患者中提取病理报告
        query_patient = entry.get('query_patient', {})
        query_pathology = query_patient.get('pathology', {})
        if isinstance(query_pathology, dict):
            query_report = query_pathology.get('type', '')
        else:
            query_report = str(query_pathology)

        relevant_ids = entry.get('relevant_ids', [])

        for rel_id in relevant_ids[:10]:  # 限制每个 query 最多分析 10 个 relevant
            rel_id_str = str(rel_id)
            if rel_id_str in patient_reports and patient_reports[rel_id_str]:
                rel_report = patient_reports[rel_id_str]

                scores = evaluator.compute_overall_similarity(query_report, rel_report)
                scores['query_id'] = entry.get('query_id')
                scores['query_patient_id'] = entry.get('query_patient_id')
                scores['relevant_id'] = rel_id_str
                all_pair_scores.append(scores)

                for k, v in scores.items():
                    if isinstance(v, float):
                        dimension_stats[k].append(v)

    # 计算统计信息
    stats = {}
    for dim, values in dimension_stats.items():
        if values:
            stats[dim] = {
                'mean': sum(values) / len(values),
                'min': min(values),
                'max': max(values),
                'count': len(values)
            }

    result = {
        'pair_scores': all_pair_scores,
        'statistics': stats,
        'total_pairs': len(all_pair_scores)
    }

    if output_file:
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"Saved pathology similarity results to {output_path}")

    return result


def main():
    """主函数：运行病理文本相似度评估"""
    root = Path(__file__).parent.parent
    eval_file = root / "data" / "retrieval_eval.jsonl"
    output_file = root / "outputs" / "pathology_similarity" / "similarity_scores.json"

    if not eval_file.exists():
        print(f"Evaluation file not found: {eval_file}")
        return

    print("Running pathology text similarity evaluation...")
    result = evaluate_pathology_similarity_for_dataset(str(eval_file), str(output_file))

    print("\n=== Pathology Text Similarity Results ===")
    stats = result.get('statistics', {})
    for dim, s in stats.items():
        print(f"{dim}: mean={s['mean']:.4f}, min={s['min']:.4f}, max={s['max']:.4f} (n={s['count']})")

    print(f"\nTotal pairs evaluated: {result.get('total_pairs', 0)}")


if __name__ == "__main__":
    main()
