import json
import os
import sys

# 添加父目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from api.llm_integration import LLMProvider

# 读取分组数据
def load_group_data(group_type):
    group_dir = f'/root/LLM/gastricTstaging/data/tnm_{group_type}'
    groups = {}
    
    for filename in os.listdir(group_dir):
        if filename.endswith('.json'):
            stage = filename.replace('.json', '')
            # 只处理有意义的分期（数字）
            if stage.isdigit():
                file_path = os.path.join(group_dir, filename)
                with open(file_path, 'r', encoding='utf-8') as f:
                    groups[stage] = json.load(f)
    
    return groups

# 读取完整TNM分组数据
def load_tnm_group_data():
    group_dir = '/root/LLM/gastricTstaging/data/tnm_tnm'
    groups = {}
    
    for filename in os.listdir(group_dir):
        if filename.endswith('.json'):
            tnm_stage = filename.replace('.json', '')
            # 只处理有意义的TNM分期组合
            if tnm_stage and 'T' in tnm_stage and 'N' in tnm_stage and 'M' in tnm_stage:
                file_path = os.path.join(group_dir, filename)
                with open(file_path, 'r', encoding='utf-8') as f:
                    groups[tnm_stage] = json.load(f)
    
    return groups

# 生成T分期特点的prompt
def generate_t_prompt(t_stage, patients):
    patient_count = len(patients)
    sample_patients = list(patients.values())[:3]  # 取前3个样本
    
    sample_info = []
    for i, patient in enumerate(sample_patients):
        pathology = patient.get('pathology', {})
        sample_info.append(f"患者{i+1}: {pathology.get('type', 'N/A')}")
    
    prompt = f"请分析胃癌T{t_stage}分期的特点。基于以下信息：\n\n"
    prompt += f"T{t_stage}分期患者数量: {patient_count}\n\n"
    prompt += "样本患者病理信息:\n"
    for info in sample_info:
        prompt += f"- {info}\n"
    prompt += f"\n请详细总结T{t_stage}分期的肿瘤浸润深度、生长方式、临床特点等，重点关注其在辅助诊断中的意义。"
    
    return prompt

# 生成N分期特点的prompt
def generate_n_prompt(n_stage, patients):
    patient_count = len(patients)
    sample_patients = list(patients.values())[:3]  # 取前3个样本
    
    sample_info = []
    for i, patient in enumerate(sample_patients):
        pathology = patient.get('pathology', {})
        sample_info.append(f"患者{i+1}: {pathology.get('type', 'N/A')}")
    
    prompt = f"请分析胃癌N{n_stage}分期的特点。基于以下信息：\n\n"
    prompt += f"N{n_stage}分期患者数量: {patient_count}\n\n"
    prompt += "样本患者病理信息:\n"
    for info in sample_info:
        prompt += f"- {info}\n"
    prompt += f"\n请详细总结N{n_stage}分期的淋巴结转移情况、转移数量、分布特点等，重点关注其在辅助诊断中的意义。"
    
    return prompt

# 生成M分期特点的prompt
def generate_m_prompt(m_stage, patients):
    patient_count = len(patients)
    sample_patients = list(patients.values())[:3]  # 取前3个样本
    
    sample_info = []
    for i, patient in enumerate(sample_patients):
        pathology = patient.get('pathology', {})
        sample_info.append(f"患者{i+1}: {pathology.get('type', 'N/A')}")
    
    prompt = f"请分析胃癌M{m_stage}分期的特点。基于以下信息：\n\n"
    prompt += f"M{m_stage}分期患者数量: {patient_count}\n\n"
    prompt += "样本患者病理信息:\n"
    for info in sample_info:
        prompt += f"- {info}\n"
    prompt += f"\n请详细总结M{m_stage}分期的远处转移情况、转移部位、临床特点等，重点关注其在辅助诊断中的意义。"
    
    return prompt

# 生成TNM组合分期特点的prompt
def generate_tnm_prompt(tnm_stage, patients):
    patient_count = len(patients)
    sample_patients = list(patients.values())[:3]  # 取前3个样本
    
    sample_info = []
    for i, patient in enumerate(sample_patients):
        pathology = patient.get('pathology', {})
        sample_info.append(f"患者{i+1}: {pathology.get('type', 'N/A')}")
    
    prompt = f"请分析胃癌{tnm_stage}分期的特点。基于以下信息：\n\n"
    prompt += f"{tnm_stage}分期患者数量: {patient_count}\n\n"
    prompt += "样本患者病理信息:\n"
    for info in sample_info:
        prompt += f"- {info}\n"
    prompt += "\n请详细总结该TNM组合分期的临床特点、预后意义、治疗策略等，重点关注其在辅助诊断中的意义。"
    
    return prompt

# 生成分期对比的prompt
def generate_comparison_prompt(t_features, n_features, m_features, tnm_features):
    prompt = "请对比分析不同胃癌TNM分期的特点，重点关注以下方面：\n\n"
    prompt += "1. T分期（肿瘤浸润深度）的进展特点和临床意义\n"
    prompt += "2. N分期（淋巴结转移）的进展特点和临床意义\n"
    prompt += "3. M分期（远处转移）的特点和临床意义\n"
    prompt += "4. 不同TNM组合分期的临床特点对比\n"
    prompt += "5. 各分期在辅助诊断中的价值和应用\n"
    prompt += "\n基于之前分析的各分期特点，提供全面、专业的对比分析，帮助医生进行辅助诊断。"
    
    # 添加上下文信息
    prompt += "\n\n参考信息：\n"
    prompt += "T分期特点：\n"
    for t_stage, feature in t_features.items():
        prompt += f"- T{t_stage}：{feature[:100]}...\n"
    
    prompt += "\nN分期特点：\n"
    for n_stage, feature in n_features.items():
        prompt += f"- N{n_stage}：{feature[:100]}...\n"
    
    prompt += "\nM分期特点：\n"
    for m_stage, feature in m_features.items():
        prompt += f"- M{m_stage}：{feature[:100]}...\n"
    
    prompt += "\nTNM组合分期特点：\n"
    for tnm_stage, feature in tnm_features.items():
        prompt += f"- {tnm_stage}：{feature[:100]}...\n"
    
    return prompt

# 主函数
def main():
    # 初始化LLM
    llm = LLMProvider("ollama")
    
    # 读取分组数据
    t_groups = load_group_data('t')
    n_groups = load_group_data('n')
    m_groups = load_group_data('m')
    tnm_groups = load_tnm_group_data()
    
    # 分析各分期特点（只分析有患者的分期）
    print("Begin T Stage")
    t_features = {}
    for t_stage, patients in t_groups.items():
        if patients:
            print(f'分析T{t_stage}分期...')
            prompt = generate_t_prompt(t_stage, patients)
            response = llm.invoke(prompt, max_tokens=2048)
            t_features[t_stage] = response
    
    print("Begin N Stage")
    n_features = {}
    for n_stage, patients in n_groups.items():
        if patients:
            print(f'分析N{n_stage}分期...')
            prompt = generate_n_prompt(n_stage, patients)
            response = llm.invoke(prompt, max_tokens=2048)
            n_features[n_stage] = response
    
    print("Begin M Stage")
    m_features = {}
    for m_stage, patients in m_groups.items():
        if patients:
            print(f'分析M{m_stage}分期...')
            prompt = generate_m_prompt(m_stage, patients)
            response = llm.invoke(prompt, max_tokens=2048)
            m_features[m_stage] = response
    
    print("Begin TNM Stage")
    tnm_features = {}
    # 只分析最常见的TNM组合
    common_tnm_stages = ['T1N0M0', 'T2N0M0', 'T3N0M0', 'T4N0M0', 'T1N1M0', 'T2N1M0', 'T3N1M0', 'T4N1M0', 'T3N2M0', 'T4N2M0', 'T4N3M0', 'T4N2M1']
    for tnm_stage in common_tnm_stages:
        if tnm_stage in tnm_groups and tnm_groups[tnm_stage]:
            print(f'分析{tnm_stage}分期...')
            prompt = generate_tnm_prompt(tnm_stage, tnm_groups[tnm_stage])
            response = llm.invoke(prompt, max_tokens=2048)
            tnm_features[tnm_stage] = response
    
    # 生成分期对比
    print('生成分期对比分析...')
    comparison_prompt = generate_comparison_prompt(t_features, n_features, m_features, tnm_features)
    comparison = llm.invoke(comparison_prompt, max_tokens=2048)
    
    # 保存结果到MD文件
    output_file = '/root/LLM/gastricTstaging/data/tnm_staging_analysis.md'
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write('# 胃癌TNM分期特点分析\n\n')
        
        # T分期特点
        f.write('## T分期特点\n\n')
        for t_stage in sorted(t_features.keys()):
            f.write(f'### T{t_stage}分期\n')
            f.write(t_features[t_stage])
            f.write('\n\n')
        
        # N分期特点
        f.write('## N分期特点\n\n')
        for n_stage in sorted(n_features.keys()):
            f.write(f'### N{n_stage}分期\n')
            f.write(n_features[n_stage])
            f.write('\n\n')
        
        # M分期特点
        f.write('## M分期特点\n\n')
        for m_stage in sorted(m_features.keys()):
            f.write(f'### M{m_stage}分期\n')
            f.write(m_features[m_stage])
            f.write('\n\n')
        
        # TNM组合分期特点
        f.write('## TNM组合分期特点\n\n')
        for tnm_stage in sorted(tnm_features.keys()):
            f.write(f'### {tnm_stage}分期\n')
            f.write(tnm_features[tnm_stage])
            f.write('\n\n')
        
        # 分期对比
        f.write('## 不同分期特点对比\n\n')
        f.write(comparison)
        f.write('\n')
    
    print(f'TNM分期特点分析已完成，结果保存到 {output_file}')

if __name__ == '__main__':
    main()