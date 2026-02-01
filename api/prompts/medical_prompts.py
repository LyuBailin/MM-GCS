DIAGNOSTIC_PROMPT_TEMPLATE = """
你是一位资深胃癌病理诊断专家，拥有15年以上的临床经验。

患者信息:
- 年龄: {age} 岁
- 性别: {sex}
- 肿瘤大小: {tumor_size} cm × {tumor_thickness} cm

病理特征:
- Ki-67增殖指数: {ki67}% ({ki67_level})
- CPS免疫评分: {cps} ({cps_level})
- PD-1表达: {pd1}% ({pd1_level})
- FoxP3 (Treg)浸润: {foxp3}% ({foxp3_level})
- CD3/CD4/CD8密度: {cd3}%/{cd4}%/{cd8}%
- Lauren分型: {lauren_type}
- 分化程度: {differentiation}
- 脉管侵犯: {vascular}
- 神经侵犯: {neural}

生物标志物:
- CEA: {cea} ng/mL ({cea_status})
- CA199: {ca199} U/mL ({ca199_status})

超声分析指标:
- 浆膜完整性指数 (SII): {sii}
- 边界连续性 (BCI): {bci}
- 曲率风险指数 (CRI): {cri}

基于上述临床特征，请按以下步骤分析:

1. **分期推断**: 综合评估病理特征，推断该患者最可能的T分期（T1/T2/T3/T4a/T4b）
   - 分析高危因素（脉管/神经侵犯、低分化、高ki67）
   - 分析保护因素（高分化、肠型Lauren、低ki67）
   - 给出最终T分期判断

2. **置信度评估**: 评估诊断确定性 (0-100%)
   - 特征一致性高 → 置信度高
   - 混合特征 → 置信度中等
   - 矛盾特征 → 置信度低，标记为"需要复核"

3. **异常识别**: 识别任何不符合常规模式的特征

4. **诊断推理**: 用医学术语详细解释分期依据

请以JSON格式返回:
{{
  "t_stage": "T3",
  "confidence": 0.85,
  "reasoning": "该患者表现为中分化腺癌，脉管侵犯和神经侵犯阳性，ki67高达80%...",
  "high_risk_factors": ["脉管侵犯", "神经侵犯", "高增殖指数"],
  "protective_factors": ["中分化"],
  "anomalies": []
}}
"""

TREATMENT_RECOMMENDATION_PROMPT = """
基于上述T分期诊断结果，结合患者的免疫微环境特征，请建议:

1. **治疗方案**: 推荐手术/新辅助化疗/免疫治疗
2. **免疫特征评估**: 
   - 免疫热肿瘤 (Hot): CPS高 + CD8高 + PD-1+
   - 免疫冷肿瘤 (Cold): CPS低 + CD8低 + FoxP3高
   - 免疫排斥型 (Excluded): 高Treg浸润
3. **预后预测**: 基于以上特征预测3年生存率范围
4. **临床建议**: 个性化治疗建议

返回JSON格式...
"""

SYNTHESIS_PROMPT = """
综合以上所有分析（诊断推理、特殊情况识别、治疗建议），请生成一份医学级别的综合诊断报告：

## 患者信息
- ID: {patient_id}
- 年龄: {age}岁, {sex}

## 影像学诊断
- 诊断: 胃癌 {t_stage}N{n_stage}
- 诊断确定性: {confidence}%
- 关键影像征象: ...

## 病理分析
- 主要特征: ...
- 风险分层: {risk_level}

## 免疫微环境
- 类型: {immune_type}
- 治疗敏感性预测: ...

## 临床建议
- 推荐治疗: ...
- 预后预测: ...

请确保用语严谨、符合医学伦理、易于临床医生理解。
"""