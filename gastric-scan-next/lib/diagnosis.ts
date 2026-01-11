import { ConceptState, Patient } from '@/types';
import { CONCEPT_CONFIGS } from './medical-config';

export interface DiagnosisResult {
  tStage: string;
  nStage: string;
  probabilities: {
    t4: number;
    t3: number;
    t2: number; // T1/T2
    n3: number;
    n2: number;
    n1: number;
    n0: number;
  };
  confidence: {
    t: number;
    n: number;
    overall: number;
  };
  scores: {
    t: number;
    n: number;
  };
  flags: {
    isT4: boolean;
    hasMetastasis: boolean;
    highRisk: boolean;
  };
  // 与病理金标准的对比（仅在有病理数据时存在）
  validation?: {
    groundTruth: { t: string; n: string; m: string; stage: string } | null;
    tMatch: boolean;
    nMatch: boolean;
    discrepancy: 'none' | 'minor' | 'major';
    discrepancyExplanation: string;
  };
  // 详细推理过程
  reasoning: {
    tStageFactors: Array<{ factor: string; contribution: string; impact: 'positive' | 'negative' | 'neutral' }>;
    nStageFactors: Array<{ factor: string; contribution: string; impact: 'positive' | 'negative' | 'neutral' }>;
    limitations: string[];
    clinicalSuggestions: string[];
  };
  // 新增：术前决策建议（核心临床价值）
  preoperativeAdvice: {
    overallAssessment: string;  // 综合评估
    urgency: 'routine' | 'priority' | 'urgent';  // 紧迫程度
    recommendedWorkup: string[];  // 建议完善检查
    treatmentConsiderations: string[];  // 治疗考量
    mdtRequired: boolean;  // 是否需要MDT
    uncertaintyNotes: string[];  // 不确定性说明
  };
}

export function calculateDiagnosis(state: ConceptState, patient: Patient | null, language: 'zh' | 'en' = 'zh'): DiagnosisResult {
  // ---------------------------------------------------------
  // Enhanced Logic for Probabilities (Based on updated CBM)
  // ---------------------------------------------------------
  
  // T-Stage Logic with detailed factor tracking
  const tStageFactors: DiagnosisResult['reasoning']['tStageFactors'] = [];
  
  const proliferationScore = state.c1 * 0.4 + state.c3 * 0.3;
  if (state.c1 > 50) {
    tStageFactors.push({ 
      factor: language === 'zh' ? `Ki-67 高表达 (${state.c1}%)` : `High Ki-67 (${state.c1}%)`, 
      contribution: language === 'zh' ? '提示高增殖活性，倾向进展期' : 'High proliferation, leans toward advanced', 
      impact: 'negative' 
    });
  } else if (state.c1 > 30) {
    tStageFactors.push({ 
      factor: language === 'zh' ? `Ki-67 中等 (${state.c1}%)` : `Moderate Ki-67 (${state.c1}%)`, 
      contribution: language === 'zh' ? '增殖活性中等' : 'Moderate proliferation', 
      impact: 'neutral' 
    });
  } else {
    tStageFactors.push({ 
      factor: language === 'zh' ? `Ki-67 低表达 (${state.c1}%)` : `Low Ki-67 (${state.c1}%)`, 
      contribution: language === 'zh' ? '增殖活性低，倾向早期' : 'Low proliferation, leans toward early', 
      impact: 'positive' 
    });
  }

  const invasionScore = (state.vascularInvasion ? 30 : 0) + (state.neuralInvasion ? 20 : 0);
  if (state.vascularInvasion) {
    tStageFactors.push({ 
      factor: language === 'zh' ? '脉管侵犯 (LVI+)' : 'Vascular Invasion (LVI+)', 
      contribution: language === 'zh' ? '显著增加局部进展风险 (+30分)' : 'Increases local progression risk (+30 pts)', 
      impact: 'negative' 
    });
  }
  if (state.neuralInvasion) {
    tStageFactors.push({ 
      factor: language === 'zh' ? '神经侵犯 (PNI+)' : 'Neural Invasion (PNI+)', 
      contribution: language === 'zh' ? '增加局部复发风险 (+20分)' : 'Increases local recurrence risk (+20 pts)', 
      impact: 'negative' 
    });
  }

  const diffVal = state.differentiation || 2;
  const differentiationPenalty = (diffVal - 1) * 8; 
  const diffLabels = language === 'zh' 
    ? ['高分化', '中分化', '中-低分化', '低分化', '未知']
    : ['Well-diff', 'Moderately-diff', 'Mod-Poorly-diff', 'Poorly-diff', 'Unknown'];
  if (diffVal >= 3) {
    tStageFactors.push({ 
      factor: language === 'zh' ? `分化程度: ${diffLabels[diffVal - 1]}` : `Differentiation: ${diffLabels[diffVal - 1]}`, 
      contribution: language === 'zh' ? '低分化与更深浸润相关' : 'Poor diff correlates with deeper invasion', 
      impact: 'negative' 
    });
  }

  const tScore = Math.min(100, proliferationScore * 0.5 + invasionScore + differentiationPenalty);
  
  const probT4 = Math.max(0, Math.min(100, tScore));
  const probT3 = Math.max(0, Math.min(100, (100 - probT4) * 0.7));
  const probT2 = 100 - probT4 - probT3;

  const isT4 = probT4 > 60;
  const tStage = isT4 ? "T4a" : (probT3 > 45 ? "T3" : "T1/T2");
  const tConf = Math.floor(Math.max(probT4, probT3, probT2));

  // N-Stage Logic with detailed factor tracking
  const nStageFactors: DiagnosisResult['reasoning']['nStageFactors'] = [];
  
  const immuneScore = state.c4 * 0.5 + state.c2 * 0.3;
  if (state.c4 > 30) {
    nStageFactors.push({ 
      factor: language === 'zh' ? `FoxP3 高 (${state.c4}%)` : `High FoxP3 (${state.c4}%)`, 
      contribution: language === 'zh' ? 'Treg 浸润增加，免疫抑制微环境' : 'High Treg infiltration, immunosuppressive TME', 
      impact: 'negative' 
    });
  }
  if (state.c2 > 10) {
    nStageFactors.push({ 
      factor: language === 'zh' ? `CPS 阳性 (${state.c2})` : `CPS Positive (${state.c2})`, 
      contribution: language === 'zh' ? 'PD-L1 表达，可能对免疫治疗敏感' : 'PD-L1 expression, may be sensitive to immunotherapy', 
      impact: 'neutral' 
    });
  }

  const microEnvScore = (state.c6 > state.c7) ? 20 : 0; 
  if (state.c6 > state.c7) {
    nStageFactors.push({ 
      factor: language === 'zh' ? 'CD4/CD8 比值倒置' : 'CD4/CD8 Inversion', 
      contribution: language === 'zh' ? 'CD4 > CD8，可能提示免疫失调' : 'CD4 > CD8, suggests immune imbalance', 
      impact: 'negative' 
    });
  }

  const laurenVal = state.lauren ?? 1;
  const laurenRisk = (laurenVal === 0) ? 30 : (laurenVal === 4 ? 15 : 0);
  const laurenLabels = language === 'zh' 
    ? ['弥漫型', '肠型', '混合型', '未知']
    : ['Diffuse', 'Intestinal', 'Mixed', 'Unknown'];
  if (laurenVal === 0) {
    nStageFactors.push({ 
      factor: language === 'zh' ? `Lauren 分型: 弥漫型` : `Lauren Type: Diffuse`, 
      contribution: language === 'zh' ? '弥漫型与更高淋巴结转移率相关' : 'Diffuse type correlates with nodal metastasis', 
      impact: 'negative' 
    });
  } else if (laurenVal === 1) {
    nStageFactors.push({ 
      factor: language === 'zh' ? `Lauren 分型: 肠型` : `Lauren Type: Intestinal`, 
      contribution: language === 'zh' ? '肠型预后相对较好' : 'Intestinal type has better prognosis', 
      impact: 'positive' 
    });
  }

  const nScore = Math.min(100, immuneScore + microEnvScore + laurenRisk);
  
  const probN3 = Math.max(0, Math.min(100, nScore * 0.8));
  const probN2 = Math.max(0, Math.min(100, (nScore - 30) * 0.6));
  const probN1 = Math.max(0, Math.min(100, (nScore - 20) * 0.5));
  const probN0 = Math.max(0, 100 - probN3 - probN2 - probN1);
  
  const nStage = probN3 > 50 ? "N3" : (probN2 > 40 ? "N2" : (probN1 > 30 ? "N1" : "N0"));
  const nConf = Math.floor(Math.max(probN0, probN1, probN2, probN3));
  
  const hasMetastasis = nStage !== "N0";
  const highRisk = isT4 || state.c4 > 60 || state.c3 > 60 || state.vascularInvasion === 1;
  const stageConfidence = Math.floor((tConf + nConf) / 2);

  // 模型局限性说明
  const limitations = language === 'zh' ? [
    '本模型基于免疫组化特征推断，未整合影像学深度信息',
    '超声图像分辨率可能影响边界判断准确性',
    '模型训练数据以中国人群为主，跨人群泛化性待验证'
  ] : [
    'Model based on IHC features, imaging features pending full integration',
    'Resolution may affect boundary accuracy',
    'Training data primarily Asian cohorts, validation pending'
  ];

  // 临床建议
  const clinicalSuggestions: string[] = [];
  if (highRisk) {
    clinicalSuggestions.push(language === 'zh' ? '建议多学科会诊 (MDT) 讨论治疗方案' : 'Recommend MDT for treatment planning');
    clinicalSuggestions.push(language === 'zh' ? '考虑新辅助化疗评估' : 'Evaluate for neoadjuvant chemotherapy');
  }
  if (state.vascularInvasion || state.neuralInvasion) {
    clinicalSuggestions.push(language === 'zh' ? '术后需密切随访，警惕局部复发' : 'Close post-op follow-up required due to high recurrence risk');
  }
  if (state.c2 > 5) {
    clinicalSuggestions.push(language === 'zh' ? 'CPS 阳性，可考虑免疫检查点抑制剂' : 'CPS positive, consider checkpoint inhibitors');
  }
  if (clinicalSuggestions.length === 0) {
    clinicalSuggestions.push(language === 'zh' ? '倾向早期病变，建议规范手术切除' : 'Likely early stage, standard surgery recommended');
    clinicalSuggestions.push(language === 'zh' ? '术后定期随访监测' : 'Routine post-op monitoring');
  }

  // 术前决策建议（核心临床价值）
  const preoperativeAdvice = generatePreoperativeAdvice(
    tStage, nStage, tScore, nScore, highRisk, 
    state, tStageFactors, nStageFactors, language
  );

  // 与病理金标准对比
  let validation: DiagnosisResult['validation'] = undefined;
  if (patient?.clinical?.pathology) {
    const pT = patient.clinical.pathology.pT;
    const pN = patient.clinical.pathology.pN;
    const pM = patient.clinical.pathology.pM;
    const pStage = patient.clinical.pathology.pStage;
    
    if (pT && pN) {
      const groundTruth = { t: `T${pT}`, n: `N${pN}`, m: `M${pM || '0'}`, stage: pStage || '' };
      
      // T分期匹配判断
      const predictedTNum = tStage.includes('4') ? 4 : tStage.includes('3') ? 3 : 2;
      const actualTNum = parseInt(pT) || 0;
      const tMatch = Math.abs(predictedTNum - actualTNum) <= 1;
      
      // N分期匹配判断
      const predictedNNum = nStage.includes('3') ? 3 : nStage.includes('2') ? 2 : nStage.includes('1') ? 1 : 0;
      const actualNNum = parseInt(pN) || 0;
      const nMatch = Math.abs(predictedNNum - actualNNum) <= 1;
      
      // 差异程度
      const tDiff = Math.abs(predictedTNum - actualTNum);
      const nDiff = Math.abs(predictedNNum - actualNNum);
      const totalDiff = tDiff + nDiff;
      
      let discrepancy: 'none' | 'minor' | 'major' = 'none';
      let discrepancyExplanation = '';
      
      if (totalDiff === 0) {
        discrepancy = 'none';
        discrepancyExplanation = language === 'zh' ? '模型预测与病理金标准完全一致' : 'Prediction matches gold standard';
      } else if (totalDiff <= 2) {
        discrepancy = 'minor';
        discrepancyExplanation = language === 'zh' 
          ? `存在轻微差异：预测 ${tStage}${nStage} vs 实际 pT${pT}N${pN}。差异在临床可接受范围内。`
          : `Minor discrepancy: Predicted ${tStage}${nStage} vs Actual pT${pT}N${pN}. Clinically acceptable.`;
      } else {
        discrepancy = 'major';
        discrepancyExplanation = language === 'zh'
          ? `⚠️ 显著差异：预测 ${tStage}${nStage} vs 实际 pT${pT}N${pN}。`
          : `⚠️ Significant discrepancy: Predicted ${tStage}${nStage} vs Actual pT${pT}N${pN}.`;
        
        // 分析差异原因
        if (actualTNum > predictedTNum) {
          discrepancyExplanation += language === 'zh' 
            ? ' 模型低估了浸润深度，可能原因：(1) 超声图像未充分显示深层浸润；(2) 免疫组化指标未能反映真实侵袭性。'
            : ' Model underestimated invasion. Possible causes: (1) Incomplete imaging; (2) IHC markers lack intensity.';
        } else if (actualTNum < predictedTNum) {
          discrepancyExplanation += language === 'zh'
            ? ' 模型高估了浸润深度，可能原因：免疫组化指标偏高但肿瘤实际体积较小。'
            : ' Model overestimated invasion. Possible cause: High IHC with small tumor size.';
        }
        if (actualNNum > predictedNNum) {
          discrepancyExplanation += language === 'zh'
            ? ' 模型低估了淋巴结转移，建议重点关注 FoxP3/Lauren 分型等高危因素。'
            : ' Model underestimated nodal status. Focus on FoxP3/Lauren type.';
        }
      }
      
      validation = {
        groundTruth,
        tMatch,
        nMatch,
        discrepancy,
        discrepancyExplanation
      };
    }
  }

  return {
    tStage,
    nStage,
    probabilities: {
      t4: probT4,
      t3: probT3,
      t2: probT2,
      n3: probN3,
      n2: probN2,
      n1: probN1,
      n0: probN0
    },
    confidence: {
      t: tConf,
      n: nConf,
      overall: stageConfidence
    },
    scores: {
      t: tScore,
      n: nScore
    },
    flags: {
      isT4,
      hasMetastasis,
      highRisk
    },
    validation,
    reasoning: {
      tStageFactors,
      nStageFactors,
      limitations,
      clinicalSuggestions
    },
    preoperativeAdvice
  };
}

// 生成术前决策建议
function generatePreoperativeAdvice(
  tStage: string,
  nStage: string,
  tScore: number,
  nScore: number,
  highRisk: boolean,
  state: ConceptState,
  tFactors: DiagnosisResult['reasoning']['tStageFactors'],
  nFactors: DiagnosisResult['reasoning']['nStageFactors'],
  language: 'zh' | 'en' = 'zh'
): DiagnosisResult['preoperativeAdvice'] {
  
  const isAdvanced = tStage.includes('3') || tStage.includes('4') || nStage !== 'N0';
  const isEarly = tStage === 'T1/T2' && nStage === 'N0';
  
  // 综合评估
  let overallAssessment = '';
  if (isEarly) {
    overallAssessment = language === 'zh'
      ? `倾向早期胃癌 (c${tStage}${nStage})，预后较好。建议评估内镜下切除或腹腔镜手术可行性。`
      : `Likely early gastric cancer (c${tStage}${nStage}), favorable prognosis. Evaluate for ESD or laparoscopic surgery.`;
  } else if (highRisk || tStage.includes('4')) {
    overallAssessment = language === 'zh'
      ? `进展期胃癌可能性大 (c${tStage}${nStage})，存在多项高危因素。强烈建议多学科讨论，评估新辅助治疗获益。`
      : `Likely advanced gastric cancer (c${tStage}${nStage}) with high risk. Strongly recommend MDT for neoadjuvant options.`;
  } else {
    overallAssessment = language === 'zh'
      ? `局部进展期胃癌 (c${tStage}${nStage})，需综合评估手术时机和方案。`
      : `Locally advanced gastric cancer (c${tStage}${nStage}). Comprehensive evaluation of surgical timing required.`;
  }
  
  // 紧迫程度
  let urgency: 'routine' | 'priority' | 'urgent' = 'routine';
  if (tStage.includes('4') || state.vascularInvasion) {
    urgency = 'urgent';
  } else if (isAdvanced || highRisk) {
    urgency = 'priority';
  }
  
  // 建议完善检查
  const recommendedWorkup: string[] = [];
  if (isAdvanced) {
    recommendedWorkup.push(language === 'zh' ? '腹部增强 CT 评估浸润深度及远处转移' : 'Enhanced abdominal CT for invasion/metastasis');
    recommendedWorkup.push(language === 'zh' ? '内镜超声 (EUS) 精确评估 T 分期' : 'EUS for accurate T-staging');
  }
  if (nStage !== 'N0' || nScore > 30) {
    recommendedWorkup.push(language === 'zh' ? 'PET-CT 排除远处转移' : 'PET-CT to exclude systemic metastasis');
  }
  if (state.c2 > 5) {
    recommendedWorkup.push(language === 'zh' ? '完善 HER2 检测，评估靶向治疗可能' : 'HER2 testing for targeted therapy options');
  }
  if (recommendedWorkup.length === 0) {
    recommendedWorkup.push(language === 'zh' ? '常规术前检查（血常规、生化、肿瘤标志物）' : 'Routine pre-op labs (CBC, Chemistry, Markers)');
    recommendedWorkup.push(language === 'zh' ? '胃镜复查确认病变范围' : 'Repeat endoscopy for margin assessment');
  }
  
  // 治疗考量
  const treatmentConsiderations: string[] = [];
  if (isEarly) {
    treatmentConsiderations.push(language === 'zh' ? '符合 ESD 指征可考虑内镜下切除' : 'Consider ESD if criteria met');
    treatmentConsiderations.push(language === 'zh' ? '腹腔镜远端/近端胃切除术' : 'Laparoscopic distal/proximal gastrectomy');
  } else if (highRisk) {
    treatmentConsiderations.push(language === 'zh' ? '新辅助化疗 (SOX/XELOX/FLOT) 后再评估手术' : 'Neoadjuvant (SOX/XELOX/FLOT) before surgery');
    treatmentConsiderations.push(language === 'zh' ? '术后辅助化疗必要性高' : 'Post-op adjuvant chemotherapy strongly indicated');
  } else {
    treatmentConsiderations.push(language === 'zh' ? '根治性胃切除 + D2 淋巴结清扫' : 'Radical gastrectomy + D2 lymphadenectomy');
    treatmentConsiderations.push(language === 'zh' ? '术后根据病理结果决定辅助治疗' : 'Adjuvant therapy based on final pathology');
  }
  if (state.c2 > 10) {
    treatmentConsiderations.push(language === 'zh' ? 'CPS ≥ 10，可考虑免疫联合化疗' : 'CPS ≥ 10, consider IO + Chemotherapy');
  }
  
  // 是否需要MDT
  const mdtRequired = highRisk || tStage.includes('4') || nStage === 'N3';
  
  // 不确定性说明
  const uncertaintyNotes: string[] = language === 'zh' ? [
    '术前分期准确率约 70-85%，最终以术后病理为准',
    '超声对微小淋巴结转移检出率有限，可能存在低估'
  ] : [
    'Pre-op accuracy 70-85%, final stage per pathology',
    'Ultrasound may underestimate micro-nodal metastasis'
  ];
  
  // 根据置信度添加不确定性说明
  const avgConfidence = (tScore + nScore) / 2;
  if (avgConfidence < 50) {
    uncertaintyNotes.push(language === 'zh' ? '当前预测置信度偏低，建议结合其他影像学检查综合判断' : 'Low confidence, clinical correlation required');
  }
  
  // 根据高危因素数量
  const highRiskFactorCount = tFactors.filter(f => f.impact === 'negative').length + 
                              nFactors.filter(f => f.impact === 'negative').length;
  if (highRiskFactorCount >= 3) {
    uncertaintyNotes.push(language === 'zh' ? `存在 ${highRiskFactorCount} 项高危因素，实际分期可能偏晚` : `Multiple risk factors (${highRiskFactorCount}), final stage may be higher`);
  }
  
  return {
    overallAssessment,
    urgency,
    recommendedWorkup,
    treatmentConsiderations,
    mdtRequired,
    uncertaintyNotes
  };
}

export function getFeatureDescriptions(state: ConceptState, language: 'zh' | 'en') {
  const replaceVal = (text: string, val: number) => text.replace('{val}', val.toString());
  const getDesc = (key: 'c1' | 'c2' | 'c3' | 'c4') => {
    const config = CONCEPT_CONFIGS[key];
    const val = state[key];
    const descs = config.descriptions[language];
    
    if (val >= config.thresholds.danger) return replaceVal(descs.high, val);
    if (val >= config.thresholds.warning) return replaceVal(descs.mid, val);
    return replaceVal(descs.low, val);
  };

  return {
    ki67: getDesc('c1'),
    cps: getDesc('c2'),
    pd1: getDesc('c3'),
    foxp3: getDesc('c4'),
  };
}

export function generateNarrativeReport(
  state: ConceptState, 
  diagnosis: DiagnosisResult, 
  patient: Patient | null, 
  language: 'zh' | 'en'
): string[] {
  const { tStage, nStage, confidence, flags, validation, reasoning } = diagnosis;
  const lines: string[] = [];
  const clin = patient?.clinical;

  const descriptions = getFeatureDescriptions(state, language);

  if (language === 'zh') {
    // ==================== 1. AI 核心预测 ====================
    lines.push(`【AI 辅助诊断结论】`);
    lines.push(`• 预测分期：c${tStage}${nStage}`);
    lines.push(`• 风险等级：${flags.highRisk ? '⚠️ 高危 (High Risk)' : '✓ 低危 (Low Risk)'}`);
    lines.push(`• 置信指数：综合 ${confidence.overall}% (T: ${confidence.t}%, N: ${confidence.n}%)`);
    lines.push(``);

    // ==================== 3. 与病理对比 ====================
    if (validation) {
      lines.push(`【病理金标准对比验证】`);
      lines.push(`• 术后病理：p${validation.groundTruth?.t}${validation.groundTruth?.n}${validation.groundTruth?.m} (Stage ${validation.groundTruth?.stage})`);
      lines.push(`• 对比结果：${validation.discrepancy === 'none' ? '✓ 预测完全一致' : validation.discrepancy === 'minor' ? '△ 存在轻微差异' : '⚠️ 存在显著差异'}`);
      if (validation.discrepancyExplanation) {
        lines.push(`• 差异分析：${validation.discrepancyExplanation}`);
      }
      lines.push(``);
    }

    // ==================== 4. 逻辑推理链 ====================
    lines.push(`【分期逻辑推理链 (Evidence Logic)】`);
    lines.push(`[T分期依据]`);
    reasoning.tStageFactors.forEach(f => {
      const icon = f.impact === 'negative' ? '↑' : f.impact === 'positive' ? '↓' : '→';
      lines.push(`  ${icon} ${f.factor} ── ${f.contribution}`);
    });
    lines.push(``);

    lines.push(`[N分期依据]`);
    reasoning.nStageFactors.forEach(f => {
      const icon = f.impact === 'negative' ? '↑' : f.impact === 'positive' ? '↓' : '→';
      lines.push(`  ${icon} ${f.factor} ── ${f.contribution}`);
    });
    lines.push(``);

    lines.push(`【生物学行为分析】`);
    lines.push(`• 增殖活性：${descriptions.ki67}`);
    lines.push(`• 免疫微环境：${descriptions.cps}；${descriptions.foxp3}`);
    lines.push(`• 免疫逃逸：${descriptions.pd1}`);
    if (state.vascularInvasion) lines.push(`• 脉管侵犯：阳性 (LVI+) ⚠️`);
    if (state.neuralInvasion) lines.push(`• 神经侵犯：阳性 (PNI+) ⚠️`);
    lines.push(``);

    // ==================== 6. 建议 ====================
    lines.push(`【下一步临床行动建议】`);
    reasoning.clinicalSuggestions.forEach((s, i) => {
      lines.push(`  ${i + 1}. ${s}`);
    });

  } else {
    // English version - Detailed concised
    lines.push(`[AI CORE DIAGNOSTIC VERDICT]`);
    lines.push(`• Predicted Stage: c${tStage}${nStage}`);
    lines.push(`• Risk Profile: ${flags.highRisk ? 'HIGH RISK ⚠️' : 'LOW RISK ✓'}`);
    lines.push(`• Confidence: Aggregated ${confidence.overall}% (T: ${confidence.t}%, N: ${confidence.n}%)`);
    lines.push(``);

    if (validation) {
      lines.push(`[GOLD STANDARD VALIDATION]`);
      lines.push(`• Post-op Pathology: p${validation.groundTruth?.t}${validation.groundTruth?.n}${validation.groundTruth?.m} (Stage ${validation.groundTruth?.stage})`);
      lines.push(`• Result: ${validation.discrepancy === 'none' ? '✓ Complete Match' : validation.discrepancy === 'minor' ? '△ Minor Discrepancy' : '⚠️ Significant Discrepancy'}`);
      if (validation.discrepancyExplanation) {
        lines.push(`• Analysis: ${validation.discrepancyExplanation}`);
      }
      lines.push(``);
    }

    lines.push(`[STAGING EVIDENCE LOGIC]`);
    lines.push(`[T-Stage Factors]`);
    reasoning.tStageFactors.forEach(f => {
      const icon = f.impact === 'negative' ? '↑' : f.impact === 'positive' ? '↓' : '→';
      lines.push(`  ${icon} ${f.factor} ── ${f.contribution}`);
    });
    lines.push(``);

    lines.push(`[N-Stage Factors]`);
    reasoning.nStageFactors.forEach(f => {
      const icon = f.impact === 'negative' ? '↑' : f.impact === 'positive' ? '↓' : '→';
      lines.push(`  ${icon} ${f.factor} ── ${f.contribution}`);
    });
    lines.push(``);

    lines.push(`[BIOLOGICAL BEHAVIOR ANALYSIS]`);
    lines.push(`• Proliferation: ${descriptions.ki67}`);
    lines.push(`• Immune Environment: ${descriptions.cps}; ${descriptions.foxp3}`);
    lines.push(`• Immune Escape: ${descriptions.pd1}`);
    if (state.vascularInvasion) lines.push(`• Vascular Invasion: Positive (LVI+) ⚠️`);
    if (state.neuralInvasion) lines.push(`• Neural Invasion: Positive (PNI+) ⚠️`);
    lines.push(``);

    lines.push(`[NEXT CLINICAL ACTIONS]`);
    reasoning.clinicalSuggestions.forEach((s, i) => {
      lines.push(`  ${i + 1}. ${s}`);
    });
  }

  return lines;
}

export function generateSummaryPoints(
  state: ConceptState,
  diagnosis: DiagnosisResult,
  patient: Patient | null,
  language: 'zh' | 'en'
): string[] {
  const { tStage, nStage, flags } = diagnosis;
  
  const inferencePoint = language === 'zh'
    ? `模型结合 Ki-67/CPS/FoxP3/Lauren分型 推断 ${tStage}${nStage}，侵犯与微环境指标支持该结论。`
    : `Model fuses Ki-67/CPS/FoxP3/Lauren dynamics to infer ${tStage}${nStage}, supported by invasion/TME markers.`;

  const clinicalCorrelation = patient?.clinical
    ? language === 'zh'
      ? `病理示${patient.clinical.pathology.differentiation || '腺癌'}（${patient.clinical.pathology.lauren || 'N/A'}），CEA ${patient.clinical.biomarkers.cea ?? 'N/A'}${patient.clinical.biomarkers.cea_positive ? ' +' : ''}。`
      : `Pathology reports ${patient.clinical.pathology.differentiation || 'adenocarcinoma'} (${patient.clinical.pathology.lauren || 'N/A'}); biomarkers CEA ${patient.clinical.biomarkers.cea ?? 'N/A'}${patient.clinical.biomarkers.cea_positive ? ' +' : ''}.`
    : language === 'zh'
      ? '临床/病理数据待补录。'
      : 'Clinical/pathology data pending.';

  const actionPoint = flags.highRisk
    ? language === 'zh'
      ? '高危预警：建议多学科(MDT)讨论，特别是关于新辅助治疗的介入时机。'
      : 'High Risk Alert: Recommend MDT discussion regarding timing of neoadjuvant therapy.'
    : language === 'zh'
      ? '低危提示：建议定期复查监测 Ki-67 及免疫指标变化。'
      : 'Low Risk: Monitor Ki-67 and immune markers regularly.';

  return [inferencePoint, clinicalCorrelation, actionPoint];
}
