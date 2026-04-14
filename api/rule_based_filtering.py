import re
from typing import Dict, List, Optional, Tuple


def extract_tumor_size(pathology_text: str) -> Optional[Tuple[float, float]]:
    """从病理文本中提取肿瘤大小"""
    # 匹配"大小7*5cm"或"大小约3.0*2.0cm"格式
    size_match = re.search(r'大小[约]?\s*(\d+(?:\.\d+)?)[×*](\d+(?:\.\d+)?)\s*cm', pathology_text)
    if size_match:
        try:
            length = float(size_match.group(1))
            width = float(size_match.group(2))
            return (length, width)
        except (ValueError, IndexError):
            pass
    return None


def extract_lymph_node_metastasis(pathology_text: str) -> Optional[int]:
    """从病理文本中提取淋巴结转移数量"""
    # 匹配"淋巴结见转移癌，具体如下：..."格式
    # 提取所有"LNx/y"格式的字符串，计算转移总数
    ln_matches = re.findall(r'LN\s*(\d+)/(\d+)', pathology_text)
    if ln_matches:
        total_positive = 0
        for match in ln_matches:
            try:
                positive = int(match[0])
                total_positive += positive
            except (ValueError, IndexError):
                pass
        return total_positive
    
    # 匹配"转移癌"等关键词
    if "无淋巴结转移" in pathology_text or "LN=0" in pathology_text:
        return 0
    
    return None


def _contains_any(text: str, patterns: List[str]) -> bool:
    return any(p in text for p in patterns)


def filter_t_stage(patient_data: Dict) -> List[str]:
    """
    根据规则过滤 T 分期（以用户提供的 T0-T4 定义为准）。

    输出仅包含：T0/T1/T2/T3/T4
    """
    pathology_text = patient_data.get('pathology', '')
    text_lower = pathology_text.lower()

    # 侵润深度关键词（用“最深侵润”来决定最终 T 分期）
    has_mucosa = _contains_any(pathology_text, ['黏膜固有层', '黏膜层', '粘膜层', 'lamina propria', 'mucosa'])  # 覆盖常见写法
    has_submucosa = _contains_any(pathology_text, ['黏膜下层', '粘膜下层', 'submucosa'])
    has_muscularis = _contains_any(pathology_text, ['肌层', '固有肌层', 'muscularis propria'])

    # 注意：病理文本常出现“未侵犯/未累及浆膜层”等否定句，不能因为出现“浆膜层”就判为阳性
    serosa_negative = _contains_any(
        pathology_text,
        ['未侵犯浆膜层', '未侵及浆膜层', '未累及浆膜层', '未穿透浆膜层', '浆膜层未受累', '浆膜未受累'],
    )
    # 避免“未侵犯浆膜层”里包含“侵犯浆膜层”子串导致误判：用负向前瞻/回溯做精确匹配
    serosa_positive = re.search(r'(?<!未)(侵犯|侵及|累及|穿透|达|至)浆膜层', pathology_text) is not None
    has_serosa = serosa_positive or (('浆膜层' in pathology_text) and not serosa_negative) or ('serosa' in text_lower)

    subserosa_negative = _contains_any(pathology_text, ['未达浆膜下层', '未侵及浆膜下层', '未累及浆膜下层', '浆膜下层未受累'])
    subserosa_positive = re.search(r'(?<!未)(侵犯|侵及|累及)浆膜下层', pathology_text) is not None
    has_subserosa = subserosa_positive or ((('浆膜下层' in pathology_text) and not subserosa_negative) or ('subserosa' in text_lower))

    # 周围组织/邻近器官侵犯提示更深的 T4（按用户表：直接侵犯浆膜层，并可能侵犯周围组织）
    has_adjacent_invasion = _contains_any(
        pathology_text,
        [
            '周围组织侵犯',
            '周围组织受累',
            '邻近器官侵犯',
            '胰腺侵犯',
            '肝被膜侵犯',
            '肝侵犯',
            '十二指肠累及',
            '结肠侵犯',
            '横结肠侵犯',
            '膈肌侵犯',
            '腹壁侵犯',
        ],
    )

    # T0：文本明确提示未侵犯浆膜层，但有“侵润/侵犯胃壁”等描述，且没有明确分层信息时作为占位分期
    has_no_serosa = _contains_any(pathology_text, ['未侵犯浆膜层', '未穿透浆膜层', '浆膜层未受累', '浆膜未受累'])
    has_wall_invasion = _contains_any(pathology_text, ['侵犯胃壁', '浸润胃壁', '侵润胃壁', '侵犯固体胃壁', '侵犯固有胃壁'])
    has_layer_info = has_mucosa or has_submucosa or has_muscularis or has_subserosa or has_serosa

    if has_serosa or has_adjacent_invasion:
        return ['T4']
    if has_subserosa:
        return ['T3']
    if has_muscularis:
        return ['T2']
    if has_mucosa or has_submucosa:
        return ['T1']
    if has_no_serosa and has_wall_invasion and not has_layer_info:
        return ['T0']

    # 没有足够信息，返回所有可能的分期
    return ['T0', 'T1', 'T2', 'T3', 'T4']


def filter_n_stage(patient_data: Dict) -> List[str]:
    """
    根据规则过滤 N 分期（以用户提供的 N0-N4 定义为准）。

    输出仅包含：N0/N1/N2/N3/N4
    N4：出现远处淋巴结（如锁骨上、腹主动脉旁等）转移线索。
    """
    pathology_text = patient_data.get('pathology', '')

    # 提取淋巴结转移数量
    ln_count = extract_lymph_node_metastasis(pathology_text)

    text_lower = pathology_text.lower()
    has_distant_nodes = _contains_any(
        pathology_text,
        [
            '远处淋巴结',
            '锁骨上淋巴结',
            '左锁骨上淋巴结',
            '腹主动脉淋巴结',
            '腹主动脉旁淋巴结',
            '主动脉旁淋巴结',
        ],
    ) or _contains_any(
        text_lower,
        [
            'virchow',
            'supraclavicular',
            'para-aortic',
            'paraaortic',
        ],
    )

    if has_distant_nodes:
        return ['N4']

    if ln_count is not None:
        if ln_count == 0:
            return ['N0']
        if 1 <= ln_count <= 2:
            return ['N1']
        if 3 <= ln_count <= 6:
            return ['N2']
        if ln_count >= 7:
            return ['N3']

    # 兜底规则：只根据描述强弱给出候选范围
    if _contains_any(pathology_text, ['无淋巴结转移', 'LN=0', '未见淋巴结转移']):
        return ['N0']
    if _contains_any(pathology_text, ['广泛淋巴结转移', '多发淋巴结肿大', '多站淋巴结转移', '融合淋巴结', '癌结节']):
        return ['N2', 'N3']
    if _contains_any(pathology_text, ['淋巴结转移', '转移癌', '转移至淋巴结', '见转移癌']):
        return ['N1', 'N2', 'N3']

    return ['N0', 'N1', 'N2', 'N3', 'N4']


def filter_m_stage(patient_data: Dict) -> List[str]:
    """根据规则过滤 M 分期（M0/M1）。"""
    pathology_text = patient_data.get('pathology', '')

    text_lower = pathology_text.lower()
    has_distant_met = _contains_any(
        pathology_text,
        [
            '远处转移',
            '腹膜转移',
            '腹膜播散',
            '播散',
            '肝转移',
            '肺转移',
            '骨转移',
            '脑转移',
            '卵巢转移',
            'Krukenberg',
            '克鲁肯贝格',
            '皮肤转移',
        ],
    ) or _contains_any(
        text_lower,
        [
            'metastasis',
            'metastases',
            'peritoneal',
            'dissemination',
            'distant',
        ],
    )

    # 远处淋巴结转移也归为 M1（与 N4 可同时成立）
    has_distant_nodes = _contains_any(
        pathology_text,
        [
            '远处淋巴结',
            '锁骨上淋巴结',
            '腹主动脉淋巴结',
            '腹主动脉旁淋巴结',
            '主动脉旁淋巴结',
        ],
    ) or _contains_any(text_lower, ['virchow', 'supraclavicular', 'para-aortic', 'paraaortic'])

    if has_distant_met or has_distant_nodes:
        return ['M1']
    return ['M0']


def apply_rules(patient_data: Dict) -> Dict[str, List[str]]:
    """应用所有规则进行过滤"""
    pass
    return {
        'T': filter_t_stage(patient_data),
        'N': filter_n_stage(patient_data),
        'M': filter_m_stage(patient_data)
    }
