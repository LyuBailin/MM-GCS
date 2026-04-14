import json
import os
import matplotlib.pyplot as plt

# 读取临床数据
def load_clinical_data():
    data_path = '/root/LLM/gastricTstaging/gastric-scan-next/data/clinical_data.json'
    with open(data_path, 'r', encoding='utf-8') as f:
        return json.load(f)

# 根据TNM分期分组
def group_by_tnm(data):
    # 按pStage分组
    stage_groups = {}
    # 按pT分组
    t_groups = {}
    # 按pN分组
    n_groups = {}
    # 按pM分组
    m_groups = {}
    # 按完整TNM分期分组
    tnm_groups = {}
    
    for patient_id, patient_data in data.items():
        pathology = patient_data.get('pathology', {})
        pT = pathology.get('pT', 'Unknown')
        pN = pathology.get('pN', 'Unknown')
        pM = pathology.get('pM', 'Unknown')
        pStage = pathology.get('pStage', 'Unknown')
        
        # 按pStage分组
        if pStage not in stage_groups:
            stage_groups[pStage] = {}
        stage_groups[pStage][patient_id] = patient_data
        
        # 按pT分组
        if pT not in t_groups:
            t_groups[pT] = {}
        t_groups[pT][patient_id] = patient_data
        
        # 按pN分组
        if pN not in n_groups:
            n_groups[pN] = {}
        n_groups[pN][patient_id] = patient_data
        
        # 按pM分组
        if pM not in m_groups:
            m_groups[pM] = {}
        m_groups[pM][patient_id] = patient_data
        
        # 按完整TNM分期分组
        tnm_key = f'T{pT}N{pN}M{pM}'
        if tnm_key not in tnm_groups:
            tnm_groups[tnm_key] = {}
        tnm_groups[tnm_key][patient_id] = patient_data
    
    return {
        'stage': stage_groups,
        't': t_groups,
        'n': n_groups,
        'm': m_groups,
        'tnm': tnm_groups
    }

# 画图展示分组数量分布
def plot_distribution(groups, title, output_file):
    labels = list(groups.keys())
    counts = [len(patients) for patients in groups.values()]
    
    plt.figure(figsize=(12, 6))
    plt.bar(labels, counts)
    plt.title(title)
    plt.xlabel('Group')
    plt.ylabel('Number of Patients')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(output_file)
    plt.close()

# 将分组数据写入JSON文件
def save_groups_to_json(groups, base_dir):
    for group_type, group_data in groups.items():
        group_dir = os.path.join(base_dir, f'tnm_{group_type}')
        os.makedirs(group_dir, exist_ok=True)
        
        for group_name, patients in group_data.items():
            # 确保文件名安全
            safe_group_name = group_name.replace('/', '_').replace('\\', '_')
            output_file = os.path.join(group_dir, f'{safe_group_name}.json')
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(patients, f, ensure_ascii=False, indent=2)

# 主函数
def main():
    # 读取数据
    data = load_clinical_data()
    
    # 分组
    groups = group_by_tnm(data)
    
    # 创建输出目录
    output_dir = '/root/LLM/gastricTstaging/data/tnm_groups'
    os.makedirs(output_dir, exist_ok=True)
    
    # 画图
    plot_distribution(groups['stage'], 'Patient quantity distribution by pStage grouping', os.path.join(output_dir, 'stage_distribution.png'))
    plot_distribution(groups['t'], 'Patient quantity distribution by pT grouping', os.path.join(output_dir, 't_distribution.png'))
    plot_distribution(groups['n'], 'Patient quantity distribution by pN grouping', os.path.join(output_dir, 'n_distribution.png'))
    plot_distribution(groups['m'], 'Patient quantity distribution by pM grouping', os.path.join(output_dir, 'm_distribution.png'))
    plot_distribution(groups['tnm'], 'Patient quantity distribution by complete TNM stage grouping', os.path.join(output_dir, 'tnm_distribution.png'))
    
    # 保存分组数据
    save_groups_to_json(groups, '/root/LLM/gastricTstaging/data')
    
    print('TNM分组完成，结果已保存到 /root/LLM/gastricTstaging/data 目录')

if __name__ == '__main__':
    main()