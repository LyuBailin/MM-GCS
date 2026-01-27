"use client";

import { useSettings } from '@/contexts/SettingsContext';
import { calculateDiagnosis } from '@/lib/diagnosis';
import { getConceptStateFromPatient } from '@/lib/patient-utils';
import { ConceptState, Patient, TStage, NStage } from '@/types';
import { Activity, BarChart2, ChevronRight, Info, Loader2, Microscope, ShieldAlert, Target, TrendingUp, X } from 'lucide-react';
import React, { useEffect, useMemo, useState } from 'react';
import { Bar, BarChart, CartesianGrid, Cell, LabelList, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';

interface StatisticsPanelProps {
  patients: Patient[];
  conceptStates: Map<string, ConceptState>; // patientId -> conceptState
  onClose?: () => void;
}

interface StatisticsData {
  total: number;
  tStageDistribution: Record<string, number>;
  nStageDistribution: Record<string, number>;
  avgConfidence: number;
  avgTScore: number;
  avgNScore: number;
  highRiskCount: number;
  hasMetastasisCount: number;
  t4Count: number;
}

const COLORS = {
  'T4b': '#ef4444',
  'T4a': '#f87171',
  'T3': '#f59e0b',
  'T1/T2': '#10b981',
  'N3': '#ef4444',
  'N2': '#f97316',
  'N1': '#eab308',
  'N0': '#10b981',
};

// Helper to map pathology string to chart stages
function mapPathologyToT(pT: string): TStage {
  if (!pT) return 'T1/T2'; // Default fallback
  const clean = pT.toLowerCase().replace('pt', '').trim();
  if (clean === '1' || clean === '2' || clean === '1/2') return 'T1/T2';
  if (clean === '3') return 'T3';
  if (clean === '4' || clean === '4a') return 'T4a';
  if (clean === '4b') return 'T4b';
  if (clean === '1a' || clean === '1b') return 'T1';
  if (clean === '2a' || clean === '2b') return 'T2';
  // Fallback for any unrecognized format
  return 'T1/T2';
}

function mapPathologyToN(pN: string): NStage {
  if (!pN) return 'N0'; // Default fallback
  const clean = pN.toLowerCase().replace('pn', '').trim();
  if (clean === '0') return 'N0';
  if (clean === '1') return 'N1';
  if (clean === '2') return 'N2';
  if (clean === '3' || clean === '3a' || clean === '3b') return 'N3';
  // Fallback for any unrecognized format
  return 'N0';
}

// 使用 Web Worker 或优化计算（分批处理）
function calculateStatisticsBatch(
  patients: Patient[],
  conceptStates: Map<string, ConceptState>,
  language: 'zh' | 'en' = 'zh',
  batchSize: number = 100
): StatisticsData {
  const tStageCounts: Record<string, number> = {};
  const nStageCounts: Record<string, number> = {};
  let totalConfidence = 0;
  let totalTScore = 0;
  let totalNScore = 0;
  let highRiskCount = 0;
  let hasMetastasisCount = 0;
  let t4Count = 0;
  let processedCount = 0;

  // 分批处理以提高性能
  for (let i = 0; i < patients.length; i += batchSize) {
    const batch = patients.slice(i, i + batchSize);
    
    batch.forEach(patient => {
      // 优先使用手动调整的状态，否则使用临床数据，最后使用默认状态
      let conceptState = conceptStates.get(patient.id);
      
      if (!conceptState) {
        conceptState = getConceptStateFromPatient(patient);
      }

      const diagnosis = calculateDiagnosis(conceptState, patient, language);
      processedCount++;
      
      // Actual Pathology Data from Excel (the source of truth)
      const path = patient.clinical?.pathology;
      
      let tStage = diagnosis.tStage;
      let nStage = diagnosis.nStage;
      let isHighRisk = diagnosis.flags.highRisk;
      let hasMetastasis = diagnosis.flags.hasMetastasis;
      let isT4 = diagnosis.flags.isT4;

      // Override with actual pathology if available ("按照实际情况来")
      if (path) {
        if (path.pT) {
          tStage = mapPathologyToT(path.pT);
          isT4 = path.pT.startsWith('4') || path.pT.includes('4');
        }
        if (path.pN) {
          nStage = mapPathologyToN(path.pN);
          hasMetastasis = path.pN !== '0';
        }
        // Redefine high risk based on gold standard: T4 or N2+
        if (isT4 || (path.pN && ['2', '3', 'N2', 'N3'].some(s => path.pN.includes(s)))) {
          isHighRisk = true;
        }
      }
      
      // T-Stage 分布
      tStageCounts[tStage] = (tStageCounts[tStage] || 0) + 1;
      
      // N-Stage 分布
      nStageCounts[nStage] = (nStageCounts[nStage] || 0) + 1;
      
      // 累计统计数据
      totalConfidence += diagnosis.confidence.overall;
      totalTScore += diagnosis.scores.t;
      totalNScore += diagnosis.scores.n;
      
      if (isHighRisk) highRiskCount++;
      if (hasMetastasis) hasMetastasisCount++;
      if (isT4) t4Count++;
    });
  }

  const validCount = processedCount || 1;

  return {
    total: patients.length,
    tStageDistribution: tStageCounts,
    nStageDistribution: nStageCounts,
    avgConfidence: totalConfidence / validCount,
    avgTScore: totalTScore / validCount,
    avgNScore: totalNScore / validCount,
    highRiskCount,
    hasMetastasisCount,
    t4Count,
  };
}

export const StatisticsPanel: React.FC<StatisticsPanelProps> = ({ patients, conceptStates, onClose }) => {
  const { language } = useSettings();
  const [isCalculating, setIsCalculating] = useState(true);
  const [useGlobalStats, setUseGlobalStats] = useState(true); // Default to global as requested
  const [statistics, setStatistics] = useState<StatisticsData>({
    total: 0,
    tStageDistribution: {},
    nStageDistribution: {},
    avgConfidence: 0,
    avgTScore: 0,
    avgNScore: 0,
    highRiskCount: 0,
    hasMetastasisCount: 0,
    t4Count: 0,
  });

  // Fetch global stats if enabled
  useEffect(() => {
    if (!useGlobalStats) return;

    setIsCalculating(true);
    fetch('/api/statistics')
      .then(res => res.json())
      .then(data => {
        setStatistics(data);
        setIsCalculating(false);
      })
      .catch(err => {
        console.error('Failed to fetch global statistics', err);
        setIsCalculating(false);
      });
  }, [useGlobalStats]);

  // 使用 useEffect 异步计算当前队列，避免阻塞 UI
  useEffect(() => {
    if (useGlobalStats) return;
    
    if (patients.length === 0) {
      setStatistics({
        total: 0,
        tStageDistribution: {},
        nStageDistribution: {},
        avgConfidence: 0,
        avgTScore: 0,
        avgNScore: 0,
        highRiskCount: 0,
        hasMetastasisCount: 0,
        t4Count: 0,
      });
      setIsCalculating(false);
      return;
    }

    setIsCalculating(true);
    
    // 使用 requestIdleCallback 或 setTimeout 分批计算
    const calculateAsync = () => {
      const result = calculateStatisticsBatch(patients, conceptStates, language, 50);
      setStatistics(result);
      setIsCalculating(false);
    };

    // 如果数据量大，使用 setTimeout 分批处理
    if (patients.length > 500) {
      setTimeout(calculateAsync, 0);
    } else {
      calculateAsync();
    }
  }, [patients, conceptStates, useGlobalStats, language]);

  // 准备图表数据
  const tStageChartData = useMemo(() => {
    return Object.entries(statistics.tStageDistribution)
      .map(([stage, count]) => ({
        stage,
        count,
        percentage: statistics.total > 0 ? ((count / statistics.total) * 100).toFixed(1) : '0.0',
      }))
      .sort((a, b) => {
        // 排序：T1/T2, T3, T4a, T4b
        const order: Record<string, number> = { 'T1/T2': 1, 'T3': 2, 'T4a': 3, 'T4b': 4 };
        return (order[a.stage] || 99) - (order[b.stage] || 99);
      });
  }, [statistics]);

  const nStageChartData = useMemo(() => {
    return Object.entries(statistics.nStageDistribution)
      .map(([stage, count]) => ({
        stage,
        count,
        percentage: statistics.total > 0 ? ((count / statistics.total) * 100).toFixed(1) : '0.0',
      }))
      .sort((a, b) => {
        // 排序：N0, N1, N2, N3
        const order: Record<string, number> = { 'N0': 1, 'N1': 2, 'N2': 3, 'N3': 4 };
        return (order[a.stage] || 99) - (order[b.stage] || 99);
      });
  }, [statistics]);

  const pieData = useMemo(() => {
    const lowRiskCount = statistics.total - statistics.highRiskCount;
    const highRiskPercentage = statistics.total > 0 
      ? ((statistics.highRiskCount / statistics.total) * 100).toFixed(1)
      : '0.0';
    const lowRiskPercentage = statistics.total > 0
      ? ((lowRiskCount / statistics.total) * 100).toFixed(1)
      : '0.0';
    
    return [
      { 
        name: language === 'zh' ? '高危' : 'High Risk', 
        value: statistics.highRiskCount, 
        percentage: highRiskPercentage,
        color: '#ef4444' 
      },
      { 
        name: language === 'zh' ? '低危' : 'Low Risk', 
        value: lowRiskCount, 
        percentage: lowRiskPercentage,
        color: '#10b981' 
      },
    ];
  }, [statistics, language]);

  if (isCalculating) {
    return (
      <div className="flex flex-col items-center justify-center h-full bg-[#050507] text-gray-500 p-8 space-y-4">
        <div className="relative">
          <div className="w-16 h-16 border-2 border-blue-500/20 border-t-blue-500 rounded-full animate-spin" />
          <Loader2 className="w-6 h-6 animate-pulse text-blue-400 absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2" />
        </div>
        <div className="text-center">
          <div className="text-sm font-black uppercase tracking-[0.2em] text-gray-300 mb-1">{language === 'zh' ? '正在聚合队列数据' : 'AGGREGATING DATA'}</div>
          <div className="text-[10px] text-gray-600 font-bold uppercase tracking-widest">
            {language === 'zh' ? `分析 ${patients.length} 个样本对象` : `Analyzing ${patients.length} samples`}
          </div>
        </div>
      </div>
    );
  }

  if (statistics.total === 0) {
    return (
      <div className="flex flex-col items-center justify-center h-full bg-[#050507] text-gray-500 p-8">
        <div className="w-20 h-20 rounded-full bg-white/5 flex items-center justify-center mb-6 border border-white/10">
          <BarChart2 size={32} className="opacity-20" />
        </div>
        <span className="text-xs font-black uppercase tracking-[0.2em] text-gray-600">{language === 'zh' ? '队列数据包为空' : 'EMPTY DATASET'}</span>
      </div>
    );
  }

  const CustomTooltip = ({ active, payload, label }: any) => {
    if (active && payload && payload.length) {
  return (
        <div className="bg-[#0d0d0f]/95 backdrop-blur-xl border border-white/10 p-3 rounded-xl shadow-2xl">
          <div className="text-[10px] font-black text-gray-500 uppercase tracking-widest mb-2 border-b border-white/5 pb-1">{label}</div>
          <div className="flex items-center gap-2">
            <div className="w-2 h-2 rounded-full" style={{ backgroundColor: payload[0].color || payload[0].fill }}></div>
            <div className="text-sm font-black text-gray-100 font-mono">{payload[0].value}</div>
            <div className="text-[10px] text-gray-500 font-bold uppercase tracking-tighter">
              {payload[0].payload.percentage}% {language === 'zh' ? '占比' : 'SHARE'}
            </div>
          </div>
        </div>
      );
    }
    return null;
  };

  return (
    <div className="flex flex-col h-full w-full bg-[#050507] overflow-hidden medical-grid">
      {/* Header - Industrial Clinical Style */}
      <div className="h-14 shrink-0 border-b border-white/10 flex items-center justify-between px-6 bg-black/40 backdrop-blur-md relative z-10">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-lg bg-blue-600/20 border border-blue-500/30 flex items-center justify-center text-blue-400">
            <TrendingUp size={18} />
            </div>
          <div>
            <div className="text-xs font-black text-gray-100 uppercase tracking-widest">{language === 'zh' ? '队列宏观统计报告' : 'COHORT MACRO STATISTICS'}</div>
            <div className="text-[9px] text-gray-500 font-bold uppercase tracking-tighter">
              {language === 'zh' ? '样本规模' : 'Sample Size'}: <span className="text-blue-500 font-mono">N={statistics.total}</span> | {new Date().toLocaleDateString()}
            </div>
          </div>
            </div>
        <div className="flex items-center gap-4">
          <div className="flex bg-black/40 rounded-lg p-0.5 border border-white/5">
            <button 
              onClick={() => setUseGlobalStats(false)}
              className={`px-3 py-1 rounded-md text-[9px] font-black uppercase transition-all ${!useGlobalStats ? 'bg-blue-600 text-white shadow-lg' : 'text-gray-500 hover:text-gray-300'}`}
            >
              {language === 'zh' ? '当前队列' : 'Cohort'}
            </button>
            <button 
              onClick={() => setUseGlobalStats(true)}
              className={`px-3 py-1 rounded-md text-[9px] font-black uppercase transition-all ${useGlobalStats ? 'bg-blue-600 text-white shadow-lg' : 'text-gray-500 hover:text-gray-300'}`}
            >
              {language === 'zh' ? '项目全集' : 'Global (All)'}
            </button>
          </div>
          <div className="px-2 py-1 rounded bg-emerald-500/10 border border-emerald-500/20 text-[8px] font-black text-emerald-400 uppercase tracking-tighter">Live Engine</div>
          {onClose && (
            <button onClick={onClose} className="p-1.5 hover:bg-white/5 rounded-lg text-gray-500 hover:text-white transition-colors">
              <X size={18} />
            </button>
          )}
        </div>
          </div>

      <div className="flex-1 overflow-y-auto p-6 space-y-6 custom-scrollbar relative z-10">
        {/* KPI Grid */}
        <div className="grid grid-cols-4 gap-4">
          {[
            { label: language === 'zh' ? '平均置信度' : 'AVG CONFIDENCE', val: statistics.avgConfidence.toFixed(1) + '%', icon: Target, color: 'text-blue-400', bg: 'bg-blue-500/10' },
            { label: language === 'zh' ? '高危比例' : 'HIGH RISK RATE', val: ((statistics.highRiskCount / statistics.total) * 100).toFixed(1) + '%', icon: ShieldAlert, color: 'text-red-400', bg: 'bg-red-500/10' },
            { label: language === 'zh' ? '病理 T4 占比' : 'pT4 PREVALENCE', val: ((statistics.t4Count / statistics.total) * 100).toFixed(1) + '%', icon: Microscope, color: 'text-amber-400', bg: 'bg-amber-500/10' },
            { label: language === 'zh' ? '淋巴结转移' : 'NODAL METS', val: ((statistics.hasMetastasisCount / statistics.total) * 100).toFixed(1) + '%', icon: Activity, color: 'text-purple-400', bg: 'bg-purple-500/10' },
          ].map((kpi, i) => (
            <div key={i} className="bg-white/[0.03] border border-white/10 p-4 rounded-2xl group hover:border-white/20 transition-all relative overflow-hidden">
               <div className={`absolute top-0 left-0 w-1 h-full ${kpi.bg}`}></div>
               <div className="flex items-center justify-between mb-2">
                  <div className={`p-1.5 rounded-lg ${kpi.bg} ${kpi.color}`}>
                    <kpi.icon size={14} />
                  </div>
                  <ChevronRight size={10} className="text-gray-700 group-hover:text-gray-500" />
            </div>
               <div className="text-[9px] font-black text-gray-500 uppercase tracking-wider mb-1">{kpi.label}</div>
               <div className="text-xl font-black text-gray-100 font-mono tracking-tighter">{kpi.val}</div>
            </div>
          ))}
        </div>

        <div className="grid grid-cols-2 gap-6">
          {/* T-Stage Chart */}
          <div className="bg-white/[0.02] border border-white/5 rounded-2xl p-6 relative overflow-hidden">
            <div className="absolute top-0 right-0 p-4 opacity-5 pointer-events-none">
              <Microscope size={80} className="text-white" />
            </div>
            <div className="flex justify-between items-center mb-6">
               <div className="flex items-center gap-2">
                  <div className="w-1.5 h-1.5 bg-blue-500 rounded-full"></div>
                  <span className="text-[10px] font-black text-gray-400 uppercase tracking-[0.2em]">{language === 'zh' ? 'T 分期构成' : 'T-STAGE COMPOSITION'}</span>
               </div>
               <span className="text-[9px] font-mono text-gray-600 uppercase tracking-widest">Digital Pathology</span>
          </div>
            <div className="h-[240px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={tStageChartData} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="rgba(255,255,255,0.03)" />
              <XAxis 
                dataKey="stage" 
                    axisLine={false}
                    tickLine={false}
                    tick={{ fill: '#666', fontSize: 10, fontWeight: 700 }}
              />
              <YAxis 
                    axisLine={false}
                    tickLine={false}
                    tick={{ fill: '#444', fontSize: 9 }}
                  />
                  <Tooltip content={<CustomTooltip />} cursor={{ fill: 'rgba(255,255,255,0.02)' }} />
                  <Bar 
                    dataKey="count" 
                    radius={[6, 6, 0, 0]}
                    barSize={32}
                  >
                    {tStageChartData.map((entry, index) => (
                      <Cell 
                        key={`cell-${index}`} 
                        fill={COLORS[entry.stage as keyof typeof COLORS] || '#3b82f6'} 
                        fillOpacity={0.8}
                      />
                    ))}
                    <LabelList 
                      dataKey="percentage" 
                      position="top" 
                      content={(props: any) => (
                        <text 
                          x={props.x + props.width / 2} 
                          y={props.y - 10} 
                          fill="#444" 
                          fontSize={9} 
                          fontWeight={900} 
                          textAnchor="middle"
                        >
                          {props.value}%
                        </text>
                      )}
                    />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
          </div>

          {/* N-Stage Chart */}
          <div className="bg-white/[0.02] border border-white/5 rounded-2xl p-6 relative overflow-hidden">
            <div className="absolute top-0 right-0 p-4 opacity-5 pointer-events-none">
              <Activity size={80} className="text-white" />
            </div>
            <div className="flex justify-between items-center mb-6">
               <div className="flex items-center gap-2">
                  <div className="w-1.5 h-1.5 bg-purple-500 rounded-full"></div>
                  <span className="text-[10px] font-black text-gray-400 uppercase tracking-[0.2em]">{language === 'zh' ? 'N 分期分布' : 'N-STAGE DISTRIBUTION'}</span>
               </div>
               <span className="text-[9px] font-mono text-gray-600 uppercase tracking-widest">Nodal Mapping</span>
            </div>
            <div className="h-[240px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={nStageChartData} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="rgba(255,255,255,0.03)" />
              <XAxis 
                dataKey="stage" 
                    axisLine={false}
                    tickLine={false}
                    tick={{ fill: '#666', fontSize: 10, fontWeight: 700 }}
              />
              <YAxis 
                    axisLine={false}
                    tickLine={false}
                    tick={{ fill: '#444', fontSize: 9 }}
                  />
                  <Tooltip content={<CustomTooltip />} cursor={{ fill: 'rgba(255,255,255,0.02)' }} />
                  <Bar 
                    dataKey="count" 
                    radius={[6, 6, 0, 0]}
                    barSize={32}
                  >
                    {nStageChartData.map((entry, index) => (
                      <Cell 
                        key={`cell-${index}`} 
                        fill={COLORS[entry.stage as keyof typeof COLORS] || '#8b5cf6'} 
                        fillOpacity={0.8}
                      />
                    ))}
                    <LabelList 
                      dataKey="percentage" 
                      position="top" 
                      content={(props: any) => (
                        <text 
                          x={props.x + props.width / 2} 
                          y={props.y - 10} 
                          fill="#444" 
                          fontSize={9} 
                          fontWeight={900} 
                          textAnchor="middle"
                        >
                          {props.value}%
                        </text>
                      )}
                    />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
          </div>
        </div>

        <div className="grid grid-cols-3 gap-6">
          {/* Risk Pie Chart */}
          <div className="bg-white/[0.02] border border-white/5 rounded-2xl p-6 flex flex-col items-center">
            <div className="w-full flex justify-between items-center mb-4">
               <div className="flex items-center gap-2">
                  <div className="w-1.5 h-1.5 bg-red-500 rounded-full"></div>
                  <span className="text-[10px] font-black text-gray-400 uppercase tracking-[0.2em]">{language === 'zh' ? '预后风险画像' : 'PROGNOSIS PROFILE'}</span>
               </div>
            </div>
            <div className="h-[200px] w-full relative">
              <ResponsiveContainer width="100%" height="100%">
            <PieChart>
              <Pie
                data={pieData}
                cx="50%"
                cy="50%"
                    innerRadius={60}
                    outerRadius={80}
                    paddingAngle={8}
                dataKey="value"
              >
                {pieData.map((entry, index) => (
                      <Cell key={`cell-${index}`} fill={entry.color} fillOpacity={0.8} />
                ))}
              </Pie>
                  <Tooltip content={<CustomTooltip />} />
            </PieChart>
          </ResponsiveContainer>
              <div className="absolute inset-0 flex flex-col items-center justify-center pointer-events-none">
                <span className="text-2xl font-black text-white font-mono tracking-tighter">{statistics.highRiskCount}</span>
                <span className="text-[8px] font-black text-gray-500 uppercase tracking-widest">{language === 'zh' ? '高危样本' : 'HIGH RISK'}</span>
          </div>
            </div>
            <div className="flex gap-4 mt-2">
               {pieData.map((item, idx) => (
                 <div key={idx} className="flex items-center gap-2">
                    <div className="w-2 h-2 rounded-full" style={{ backgroundColor: item.color }}></div>
                    <span className="text-[10px] font-black text-gray-400 uppercase tracking-tighter">{item.name}</span>
                 </div>
               ))}
            </div>
          </div>

          {/* Average Scores Radar/Area Chart Alternative */}
          <div className="col-span-2 bg-white/[0.02] border border-white/5 rounded-2xl p-6 relative overflow-hidden">
             <div className="flex justify-between items-center mb-6">
               <div className="flex items-center gap-2">
                  <div className="w-1.5 h-1.5 bg-cyan-500 rounded-full"></div>
                  <span className="text-[10px] font-black text-gray-400 uppercase tracking-[0.2em]">{language === 'zh' ? '队列评分密度' : 'COHORT SCORE DENSITY'}</span>
               </div>
               <div className="flex items-center gap-3">
                  <div className="flex items-center gap-1.5">
                    <div className="w-2 h-0.5 bg-blue-500"></div>
                    <span className="text-[8px] font-black text-gray-600 uppercase">T-Score</span>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <div className="w-2 h-0.5 bg-purple-500"></div>
                    <span className="text-[8px] font-black text-gray-600 uppercase">N-Score</span>
                  </div>
               </div>
            </div>
            
            <div className="flex items-center justify-between gap-12 mt-4">
               <div className="flex-1 space-y-6">
                  <div className="space-y-2">
                     <div className="flex justify-between items-end">
                        <span className="text-[10px] font-black text-gray-500 uppercase tracking-widest">{language === 'zh' ? '平均 T-评分密度' : 'AVG T-SCORE DENSITY'}</span>
                        <span className="text-2xl font-black text-blue-400 font-mono tracking-tighter">{statistics.avgTScore.toFixed(1)}</span>
                     </div>
                     <div className="h-2 bg-white/5 rounded-full overflow-hidden">
                        <div className="h-full bg-gradient-to-r from-blue-600 to-blue-400 shadow-[0_0_15px_rgba(59,130,246,0.5)] transition-all duration-1000" style={{ width: `${statistics.avgTScore}%` }}></div>
                     </div>
                  </div>
                  <div className="space-y-2">
                     <div className="flex justify-between items-end">
                        <span className="text-[10px] font-black text-gray-500 uppercase tracking-widest">{language === 'zh' ? '平均 N-评分密度' : 'AVG N-SCORE DENSITY'}</span>
                        <span className="text-2xl font-black text-purple-400 font-mono tracking-tighter">{statistics.avgNScore.toFixed(1)}</span>
                     </div>
                     <div className="h-2 bg-white/5 rounded-full overflow-hidden">
                        <div className="h-full bg-gradient-to-r from-purple-600 to-purple-400 shadow-[0_0_15px_rgba(168,85,247,0.5)] transition-all duration-1000" style={{ width: `${statistics.avgNScore}%` }}></div>
                     </div>
                  </div>
               </div>
               
               <div className="w-48 h-48 bg-white/[0.03] border border-white/5 rounded-full flex flex-col items-center justify-center text-center p-4">
                  <Info size={16} className="text-gray-600 mb-2" />
                  <p className="text-[9px] text-gray-500 leading-tight font-medium">
                    {language === 'zh' 
                      ? 'T/N 评分密度由 AI 综合病理亚型、浸润深度及结节回声特征计算得出，用于量化全队列的平均进展风险。' 
                      : 'T/N Score density is computed by AI based on pathology subtypes, invasion depth, and nodal echo features.'}
                  </p>
               </div>
            </div>
          </div>
        </div>

        {/* Detailed Statistics Table - Modernized */}
        <div className="bg-white/[0.02] border border-white/5 rounded-2xl overflow-hidden shadow-2xl">
          <div className="px-6 py-3 border-b border-white/5 bg-white/[0.01] flex items-center justify-between">
            <span className="text-[10px] font-black text-gray-400 uppercase tracking-widest">{language === 'zh' ? '队列数值摘要' : 'COHORT NUMERICAL SUMMARY'}</span>
            <button className="text-[9px] font-black text-blue-500 uppercase tracking-widest hover:text-blue-400 transition-colors">Export CSV</button>
          </div>
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-white/5">
                <th className="px-6 py-3 text-[9px] font-black text-gray-600 uppercase tracking-widest">Metric Parameter</th>
                <th className="px-6 py-3 text-[9px] font-black text-gray-600 uppercase tracking-widest">Value</th>
                <th className="px-6 py-3 text-[9px] font-black text-gray-600 uppercase tracking-widest">Target Range</th>
                <th className="px-6 py-3 text-[9px] font-black text-gray-600 uppercase tracking-widest">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/[0.03]">
              {[
                { name: language === 'zh' ? '总样本量 (N)' : 'Total Samples (N)', val: statistics.total, target: '--', status: 'COMPLETE' },
                { name: language === 'zh' ? '平均推理置信度' : 'Mean AI Confidence', val: statistics.avgConfidence.toFixed(2) + '%', target: '>85%', status: statistics.avgConfidence > 85 ? 'OPTIMAL' : 'VALID' },
                { name: language === 'zh' ? 'T4 晚期比例' : 'Advanced T4 Ratio', val: ((statistics.t4Count / statistics.total) * 100).toFixed(1) + '%', target: '<30%', status: 'MONITOR' },
                { name: language === 'zh' ? '临床淋巴结阳性' : 'Clinical Nodal Positive', val: ((statistics.hasMetastasisCount / statistics.total) * 100).toFixed(1) + '%', target: '--', status: 'MONITOR' },
              ].map((row, i) => (
                <tr key={i} className="hover:bg-white/[0.01] transition-colors">
                  <td className="px-6 py-3 text-[11px] font-bold text-gray-400">{row.name}</td>
                  <td className="px-6 py-3 text-[11px] font-black text-gray-200 font-mono tracking-tighter">{row.val}</td>
                  <td className="px-6 py-3 text-[11px] font-bold text-gray-600 font-mono">{row.target}</td>
                  <td className="px-6 py-3">
                    <span className={`px-2 py-0.5 rounded text-[8px] font-black tracking-tighter ${
                      row.status === 'OPTIMAL' ? 'bg-emerald-500/10 text-emerald-400' :
                      row.status === 'MONITOR' ? 'bg-amber-500/10 text-amber-400' :
                      'bg-blue-500/10 text-blue-400'
                    }`}>{row.status}</span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
