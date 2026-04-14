#!/usr/bin/env python3
"""
分析 T 分期与肿瘤厚度、长度的关系
用于修正 Contrastive CoT Prompt 中的医学阈值
"""

import numpy as np
import json
from pathlib import Path


def load_clinical_data():
    """
    加载临床数据，获取更完整的分期-厚度对应关系
    """
    base_path = Path("gastric-scan-next/data/")
    clinical_paths = [
        base_path / "clinical_data_2019.json",
    ]

    all_patients = []
    for path in clinical_paths:
        if path.exists():
            print(f"  加载: {path}")
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if isinstance(data, dict):
                    # 格式是 {patient_id: patient_data}
                    for pid, pdata in data.items():
                        pdata['patient_id'] = pid
                        all_patients.append(pdata)

    print(f"\n✅ 总共加载了 {len(all_patients)} 个患者临床数据")
    return all_patients


def analyze_stage_relationships():
    """分析各分期的厚度、长度分布"""

    print("=" * 80)
    print("T 分期 - 肿瘤厚度/长度 关系分析")
    print("=" * 80)

    # 分析临床数据
    print("\n【1】从临床数据分析...")
    patients = load_clinical_data()

    # 按 T 分期分组
    t_stage_groups = {}
    for p in patients:
        # 获取 T 分期
        t_stage = None
        if 'pathology' in p and 'pT' in p['pathology']:
            t_stage = p['pathology']['pT']
        elif 't_stage' in p:
            t_stage = p['t_stage']

        if not t_stage:
            continue

        # 规范化 T 分期名称
        t_stage = str(t_stage).strip()
        if t_stage not in t_stage_groups:
            t_stage_groups[t_stage] = []
        t_stage_groups[t_stage].append(p)

    print("\n临床数据中各分期分布:")
    for stage in sorted(t_stage_groups.keys()):
        print(f"  {stage}: {len(t_stage_groups[stage])} 个患者")

    # 统计厚度分布
    print("\n" + "=" * 80)
    print("【关键统计】肿瘤厚度分布 (cm)")
    print("=" * 80)

    thickness_by_stage = {}
    length_by_stage = {}

    for stage in sorted(t_stage_groups.keys()):
        pts = t_stage_groups[stage]
        thickness_values = []
        length_values = []
        for p in pts:
            # 获取厚度
            t = None
            if 'tumorSize' in p and 'thickness' in p['tumorSize']:
                t = p['tumorSize']['thickness']
            elif 'tumor_thickness' in p:
                t = p['tumor_thickness']

            if t and isinstance(t, (int, float)) and t > 0:
                thickness_values.append(float(t))

            # 获取长度
            l = None
            if 'tumorSize' in p and 'length' in p['tumorSize']:
                l = p['tumorSize']['length']
            elif 'tumor_length' in p:
                l = p['tumor_length']

            if l and isinstance(l, (int, float)) and l > 0:
                length_values.append(float(l))

        if thickness_values:
            thickness_by_stage[stage] = np.array(thickness_values)
        if length_values:
            length_by_stage[stage] = np.array(length_values)

        if thickness_values:
            print(f"\n📊 {stage} 期 (n={len(thickness_values)}):")
            print(f"  厚度范围: {np.min(thickness_values):.2f} - {np.max(thickness_values):.2f} cm")
            print(f"  厚度均值: {np.mean(thickness_values):.2f} cm")
            print(f"  厚度中位数: {np.median(thickness_values):.2f} cm")
            print(f"  厚度标准差: {np.std(thickness_values):.2f} cm")
            print(f"  厚度 25%分位数: {np.percentile(thickness_values, 25):.2f} cm")
            print(f"  厚度 75%分位数: {np.percentile(thickness_values, 75):.2f} cm")
            print(f"  厚度 90%分位数: {np.percentile(thickness_values, 90):.2f} cm")
            print(f"  厚度 95%分位数: {np.percentile(thickness_values, 95):.2f} cm")

    # 计算最佳分界点
    print("\n" + "=" * 80)
    print("【推荐阈值】基于临床数据统计")
    print("=" * 80)

    # 先输出所有 T1 病例的详细信息
    if 'T1' in thickness_by_stage:
        print(f"\n📋 T1 期所有病例的厚度值:")
        t1_thickness_sorted = sorted(thickness_by_stage['T1'])
        print(f"  排序后: {[f'{x:.2f}' for x in t1_thickness_sorted]}")

    if 'T1' in thickness_by_stage and 'T2' in thickness_by_stage:
        t1_data = thickness_by_stage['T1']
        t2_data = thickness_by_stage['T2']

        t1_max = np.max(t1_data)
        t1_95 = np.percentile(t1_data, 95)
        t1_90 = np.percentile(t1_data, 90)
        t2_min = np.min(t2_data)
        t2_5 = np.percentile(t2_data, 5)
        t2_10 = np.percentile(t2_data, 10)

        print(f"\n📍 T1 期:")
        print(f"   最大厚度 = {t1_max:.2f}cm")
        print(f"   90%分位数 = {t1_90:.2f}cm")
        print(f"   95%分位数 = {t1_95:.2f}cm")
        print(f"📍 T2 期:")
        print(f"   最小厚度 = {t2_min:.2f}cm")
        print(f"   5%分位数 = {t2_5:.2f}cm")
        print(f"   10%分位数 = {t2_10:.2f}cm")

        # 计算推荐分界点
        recommended_cutoff = max(t1_max, t2_min)
        print(f"\n✅ 推荐 T1 上界: ≤ {t1_max:.2f} cm (T1 实际最大值)")

        # 分析重叠区域
        overlap_min = max(np.min(t1_data), np.min(t2_data))
        overlap_max = min(np.max(t1_data), np.max(t2_data))
        if overlap_min < overlap_max:
            print(f"\n⚠️  注意: T1 和 T2 在厚度范围 [{overlap_min:.2f}, {overlap_max:.2f}] cm 存在重叠")
            print("   在这个范围内，需要结合其他特征（边界、形态等）综合判断")

    # 输出详细的 T1 病例信息
    print("\n" + "=" * 80)
    print("【详细病例】T1 期完整数据")
    print("=" * 80)

    if 'T1' in t_stage_groups:
        t1_patients = t_stage_groups['T1']
        print(f"\nT1 期患者列表 (n={len(t1_patients)}):")
        for idx, p in enumerate(t1_patients, 1):
            pid = p.get('patient_id', '?')

            # 获取厚度
            thickness = '?'
            if 'tumorSize' in p and 'thickness' in p['tumorSize']:
                thickness = p['tumorSize']['thickness']
            elif 'tumor_thickness' in p:
                thickness = p['tumor_thickness']

            # 获取长度
            length = '?'
            if 'tumorSize' in p and 'length' in p['tumorSize']:
                length = p['tumorSize']['length']
            elif 'tumor_length' in p:
                length = p['tumor_length']

            # 获取分期
            t_stage = p.get('pathology', {}).get('pT', '?')
            n_stage = p.get('pathology', {}).get('pN', '?')
            m_stage = p.get('pathology', {}).get('pM', '?')

            print(f"  [{idx}] 患者 {pid}: 厚度={thickness}cm, 长度={length}cm, 分期={t_stage}{n_stage}{m_stage}")

    print("\n" + "=" * 80)
    print("【关键发现】")
    print("=" * 80)

    if 'T1' in thickness_by_stage:
        t1_max = np.max(thickness_by_stage['T1'])
        print(f"\n🔴 T1 期最大厚度: {t1_max:.2f} cm")
        print(f"   这意味着厚度 ≤ {t1_max:.2f} cm 的病例仍可能是 T1 期！")
        print(f"\n🔴 当前 Prompt 中的阈值 (≤ 0.5cm) 是错误的，需要修正！")

    print("\n" + "=" * 80)
    print("分析完成！")
    print("=" * 80)

    return thickness_by_stage, t_stage_groups


if __name__ == "__main__":
    analyze_stage_relationships()
