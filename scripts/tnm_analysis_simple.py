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

# 生成综合分析prompt
def generate_comprehensive_prompt(t_groups, n_groups, m_groups):
    # 收集各分期的患者数量和样本信息
    t_info = []
    for t_stage, patients in t_groups.items():
        if patients:
            count = len(patients)
            sample = list(patients.values())[0].get('pathology', {}).get('type', 'N/A')[:100] + '...' if patients else '无'
            t_info.append(f"T{t_stage}: {count}例，样本：{sample}")
    
    n_info = []
    for n_stage, patients in n_groups.items():
        if patients:
            count = len(patients)
            sample = list(patients.values())[0].get('pathology', {}).get('type', 'N/A')[:100] + '...' if patients else '无'
            n_info.append(f"N{n_stage}: {count}例，样本：{sample}")
    
    m_info = []
    for m_stage, patients in m_groups.items():
        if patients:
            count = len(patients)
            sample = list(patients.values())[0].get('pathology', {}).get('type', 'N/A')[:100] + '...' if patients else '无'
            m_info.append(f"M{m_stage}: {count}例，样本：{sample}")
    
    prompt = "请作为胃癌专家，基于以下实际患者数据，分析胃癌TNM分期的特点：\n\n"
    
    prompt += "## T分期数据\n"
    for info in t_info:
        prompt += f"- {info}\n"
    
    prompt += "\n## N分期数据\n"
    for info in n_info:
        prompt += f"- {info}\n"
    
    prompt += "\n## M分期数据\n"
    for info in m_info:
        prompt += f"- {info}\n"
    
    prompt += "\n请按照以下结构提供详细分析：\n"
    prompt += "1. T分期各阶段特点（肿瘤浸润深度、生长方式、临床意义）\n"
    prompt += "2. N分期各阶段特点（淋巴结转移情况、临床意义）\n"
    prompt += "3. M分期各阶段特点（远处转移情况、临床意义）\n"
    prompt += "4. 常见TNM组合分期特点（如T1N0M0、T2N1M0、T4N3M0等）\n"
    prompt += "5. 不同分期的对比分析及其在辅助诊断中的应用价值\n"
    prompt += "\n请提供专业、详细的分析，重点关注临床实践中的辅助诊断价值。"
    
    return prompt

# 主函数
def main():
    # 初始化LLM
    llm = LLMProvider()
    
    # 读取分组数据
    t_groups = load_group_data('t')
    n_groups = load_group_data('n')
    m_groups = load_group_data('m')
    
    # 生成综合分析prompt
    prompt = generate_comprehensive_prompt(t_groups, n_groups, m_groups)
    
    # 调用LLM进行分析
    print('正在生成TNM分期综合分析...')
    analysis = llm.invoke(prompt, max_tokens=8192)
    
    # 保存结果到MD文件
    output_file = '/root/LLM/gastricTstaging/data/tnm_staging_analysis.md'
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write('# 胃癌TNM分期特点分析\n\n')
        f.write(analysis)
        f.write('\n')
    
    print(f'TNM分期特点分析已完成，结果保存到 {output_file}')

if __name__ == '__main__':
    main()