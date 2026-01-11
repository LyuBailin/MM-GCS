"use client";

import { useSettings } from '@/contexts/SettingsContext';
import { CONCEPT_CONFIGS, getConceptBarGradient } from '@/lib/medical-config';
import { ConceptState } from '@/types';
import { Activity, ChevronDown, ChevronUp, RotateCcw, ShieldAlert, Sliders } from 'lucide-react';
import React, { useCallback } from 'react';
import { RadarChart } from './RadarChart';

interface ConceptReasoningProps {
  state: ConceptState;
  onChange: (key: keyof ConceptState, value: number) => void;
  onReset?: () => void;
}

export const ConceptReasoning: React.FC<ConceptReasoningProps> = React.memo(({ state, onChange, onReset }) => {
  const { t, language } = useSettings();
  const [showTME, setShowTME] = React.useState(false);
  
  // 快速调节按钮
  const quickAdjust = useCallback((key: keyof ConceptState, delta: number) => {
    const current = state[key] ?? 50;
    const newVal = Math.max(0, Math.min(100, current + delta));
    onChange(key, newVal);
  }, [state, onChange]);
  
  const renderSlider = (key: keyof ConceptState) => {
    const config = CONCEPT_CONFIGS[key as string];
    if (!config) return null;

    const val = state[key] ?? 50;
    const barGradient = getConceptBarGradient(val, config.thresholds);
    
    // 判断是否超过阈值
    const isHigh = val > config.thresholds.warning;
    const isDanger = val > config.thresholds.danger;

    return (
      <div className="group py-1.5 px-2 rounded-lg hover:bg-white/5 transition-colors">
        <div className="flex justify-between items-center mb-1">
          <span className="text-[10px] font-black text-gray-400 group-hover:text-gray-200 transition-colors uppercase tracking-widest">
            {config.label[language as 'zh' | 'en']}
          </span>
          <div className="flex items-center gap-2">
            {/* 快速调节按钮 */}
            <div className="flex items-center gap-0.5 opacity-0 group-hover:opacity-100 transition-all duration-300 transform translate-x-2 group-hover:translate-x-0">
              <button 
                onClick={() => quickAdjust(key, -10)}
                className="w-5 h-5 flex items-center justify-center text-gray-500 hover:text-white hover:bg-white/10 rounded-full text-xs font-bold transition-all"
              >
                -
              </button>
              <button 
                onClick={() => quickAdjust(key, 10)}
                className="w-5 h-5 flex items-center justify-center text-gray-500 hover:text-white hover:bg-white/10 rounded-full text-xs font-bold transition-all"
              >
                +
              </button>
            </div>
            {/* 数值显示 */}
            <div className="flex items-baseline gap-0.5">
                <span className={`text-xs font-mono font-black min-w-[3ch] text-right ${
                isDanger ? 'text-red-500 drop-shadow-[0_0_8px_rgba(239,68,68,0.4)]' : isHigh ? 'text-amber-500' : 'text-blue-400'
                }`}>
                {val}
                </span>
                <span className="text-[8px] text-gray-600 font-bold">%</span>
            </div>
          </div>
        </div>
        
        {/* 滑块轨道 */}
        <div className="relative h-4 flex items-center select-none group/track">
          <input 
            type="range" 
            min="0" 
            max="100" 
            value={val}
            onChange={(e) => onChange(key, parseInt(e.target.value))}
            className="absolute inset-0 w-full h-full opacity-0 cursor-pointer z-20"
          />
          
          {/* 轨道背景 */}
          <div className="w-full h-1 bg-[#1a1a1a] rounded-full overflow-hidden relative shadow-inner border border-white/5">
            {/* 填充条 */}
            <div 
              className={`h-full bg-gradient-to-r ${barGradient} transition-all duration-150 ease-out shadow-[0_0_10px_currentColor]`} 
              style={{ width: `${val}%` }}
            />
          </div>
          
          {/* 滑块手柄 */}
          <div 
            className={`absolute h-2.5 w-2.5 rounded-full shadow-2xl border pointer-events-none transition-all duration-75 ease-out ${
              isDanger ? 'bg-red-500 border-red-300' : 
              isHigh ? 'bg-amber-500 border-amber-300' : 
              'bg-blue-500 border-blue-200'
            } group-hover/track:scale-125`}
            style={{ left: `calc(${val}% - 5px)` }}
          />
        </div>
      </div>
    );
  };

  const renderSelect = (
    key: keyof ConceptState,
    label: string,
    options: { value: number; label: string }[]
  ) => {
    const val = state[key] ?? options[0]?.value ?? 0;

    return (
      <div className="py-2 px-2 rounded-lg hover:bg-white/5 transition-colors">
        <div className="text-[11px] font-bold text-gray-300 mb-2 uppercase tracking-tight">{label}</div>
        <div className="flex flex-wrap gap-1">
          {options.map((opt) => (
            <button
              key={opt.value}
              onClick={() => onChange(key, opt.value)}
              className={`text-[10px] py-1.5 px-2.5 rounded-lg border transition-all ${
                val === opt.value
                  ? "bg-blue-500/20 text-blue-400 border-blue-500/40 shadow-[0_0_10px_rgba(59,130,246,0.15)]"
                  : "bg-white/5 text-gray-500 border-white/5 hover:border-white/20 hover:bg-white/10 hover:text-gray-300"
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>
    );
  };

  const renderToggle = (key: keyof ConceptState, label: string) => {
    const val = state[key] ?? 0;

    return (
      <div className="py-2 px-2 flex items-center justify-between rounded-lg hover:bg-white/5 transition-colors">
        <span className="text-[11px] font-bold text-gray-300 uppercase tracking-tight">{label}</span>
        <div className="flex bg-black/40 rounded-lg p-0.5 border border-white/5">
          <button
            onClick={() => onChange(key, 0)}
            className={`px-4 py-1.5 rounded-md text-[10px] font-bold transition-all ${
              val === 0
                ? "bg-gray-700 text-gray-200 shadow-sm"
                : "text-gray-600 hover:text-gray-400"
            }`}
          >
            {language === 'zh' ? '无' : 'NO'}
          </button>
          <button
            onClick={() => onChange(key, 1)}
            className={`px-4 py-1.5 rounded-md text-[10px] font-bold transition-all ${
              val === 1
                ? "bg-red-500/80 text-white shadow-[0_0_10px_rgba(239,68,68,0.3)]"
                : "text-gray-600 hover:text-gray-400"
            }`}
          >
            {language === 'zh' ? '有' : 'YES'}
          </button>
        </div>
      </div>
    );
  };

  return (
    <div className="flex flex-col h-full w-full bg-panel-bg">
      {/* Header */}
      <div className="h-11 shrink-0 border-b border-white/5 flex items-center justify-between px-4 bg-panel-bg">
        <span className="flex items-center gap-2 text-xs font-bold text-gray-300 uppercase tracking-widest">
          <Sliders size={14} className="text-blue-500" /> 
          {language === 'zh' ? '病理特征' : 'Pathology Features'}
        </span>
        <button 
          onClick={onReset} 
          className="flex items-center gap-1.5 text-xs text-gray-600 hover:text-white transition-colors px-2.5 py-1.5 rounded hover:bg-white/10"
          title="Reset"
        >
          <RotateCcw size={12} />
          <span className="hidden sm:inline">{language === 'zh' ? '重置' : 'Reset'}</span>
        </button>
      </div>
      
      <div className="flex-1 overflow-y-auto min-h-0 custom-scrollbar">
        {/* Radar Chart - 增强版 */}
        <div className="p-4 border-b border-white/5 bg-black/10 relative overflow-hidden">
          <div className="absolute inset-0 grid-bg opacity-10"></div>
          <div className="flex flex-col gap-4 relative z-10">
            <div className="w-full flex justify-center">
              <div className="w-[180px] h-[180px] shrink-0">
                <RadarChart 
                  data={[
                    state.c1 ?? 50, state.c2 ?? 50, state.c3 ?? 50, state.c4 ?? 50,
                    state.c5 ?? 50, state.c6 ?? 50, state.c7 ?? 50
                  ]} 
                  labels={[
                    CONCEPT_CONFIGS.c1.label[language as 'zh' | 'en'], 
                    CONCEPT_CONFIGS.c2.label[language as 'zh' | 'en'], 
                    CONCEPT_CONFIGS.c3.label[language as 'zh' | 'en'], 
                    CONCEPT_CONFIGS.c4.label[language as 'zh' | 'en'],
                    CONCEPT_CONFIGS.c5.label[language as 'zh' | 'en'],
                    CONCEPT_CONFIGS.c6.label[language as 'zh' | 'en'],
                    CONCEPT_CONFIGS.c7.label[language as 'zh' | 'en']
                  ]}
                  color={(state.c1 ?? 50) > CONCEPT_CONFIGS.c1.thresholds.danger ? '#ef4444' : '#3b82f6'}
                />
              </div>
            </div>
            
            <div className="grid grid-cols-2 gap-2">
              <div className="p-2 rounded-xl bg-white/5 border border-white/5 flex flex-col justify-center">
                <div className="text-[7px] font-black text-gray-500 uppercase tracking-widest mb-1">{language === 'zh' ? '增殖活性' : 'Proliferation'}</div>
                <div className={`text-xs font-black ${state.c1 > 50 ? 'text-red-400' : 'text-emerald-400'}`}>{state.c1 > 50 ? (language === 'zh' ? '显著增强' : 'HIGH') : (language === 'zh' ? '常规水平' : 'LOW')}</div>
              </div>
              
              <div className="p-2 rounded-xl bg-blue-500/5 border border-blue-500/10 flex flex-col justify-center text-center">
                <div className="text-[7px] font-black text-blue-400/60 uppercase tracking-widest mb-0.5">Complexity Index</div>
                <div className="text-sm font-black text-blue-400 font-mono tracking-tighter">0.742</div>
              </div>
            </div>
          </div>
        </div>

        {/* IHC Markers - 主要指标 */}
        <div className="p-2">
          <div className="flex items-center gap-1.5 px-2 mb-2 text-xs font-bold text-blue-400/80 uppercase tracking-wider">
            <Activity size={12} />
            {language === 'zh' ? '免疫组化' : 'IHC Markers'}
          </div>
          {renderSlider('c1')}
          {renderSlider('c2')}
          {renderSlider('c3')}
          {renderSlider('c4')}
        </div>

        {/* TME Markers - 可折叠 */}
        <div className="border-t border-white/5">
          <button 
            onClick={() => setShowTME(!showTME)}
            className="w-full flex items-center justify-between px-4 py-3 text-xs font-bold text-emerald-400/80 uppercase tracking-wider hover:bg-white/5 transition-colors group"
          >
            <div className="flex items-center gap-2">
              <Activity size={14} className="text-emerald-500 group-hover:animate-pulse" />
              <div className="flex flex-col items-start">
                <span>{language === 'zh' ? '免疫微环境 (TME)' : 'TME Status'}</span>
                <span className="text-[7px] text-gray-600 font-black tracking-widest leading-none mt-1">PROFILING_CELL_DENSITY</span>
              </div>
            </div>
            <div className="flex items-center gap-3">
              <div className="flex gap-1 h-3 items-end">
                <div className="w-1 bg-emerald-500/20 rounded-full" style={{ height: `${(state.c5 ?? 50) / 2}%` }}></div>
                <div className="w-1 bg-emerald-500/40 rounded-full" style={{ height: `${(state.c6 ?? 50) / 2}%` }}></div>
                <div className="w-1 bg-emerald-500/60 rounded-full" style={{ height: `${(state.c7 ?? 50) / 2}%` }}></div>
              </div>
              {showTME ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
            </div>
          </button>
          {showTME && (
            <div className="p-2 pt-0 animate-in slide-in-from-top-2 duration-200">
              {renderSlider('c5')}
              {renderSlider('c6')}
              {renderSlider('c7')}
            </div>
          )}
        </div>

        <div className="p-3 border-t border-white/5 bg-gradient-to-b from-transparent to-purple-500/[0.02]">
          <div className="flex items-center justify-between px-2 mb-3">
            <div className="flex items-center gap-2 text-xs font-black text-purple-400/80 uppercase tracking-widest">
              <ShieldAlert size={14} className="text-purple-500" />
              {language === 'zh' ? '侵袭性评估' : 'Invasiveness'}
            </div>
            <div className="px-2 py-0.5 rounded-full bg-purple-500/10 border border-purple-500/20 text-[7px] font-black text-purple-400 uppercase tracking-tighter">
              {language === 'zh' ? '高风险因素' : 'High Risk Profile'}
            </div>
          </div>
          
          <div className="space-y-4">
            {renderSelect("differentiation", language === 'zh' ? "分化程度" : "Differentiation", [
              { value: 1, label: language === 'zh' ? "高分化" : "Well" },
              { value: 2, label: language === 'zh' ? "中分化" : "Mod" },
              { value: 3, label: language === 'zh' ? "中-低" : "Mod-Poor" },
              { value: 4, label: language === 'zh' ? "低分化" : "Poor" },
            ])}

            {renderSelect("lauren", "Lauren", [
              { value: 1, label: language === 'zh' ? "肠型" : "Intestinal" },
              { value: 0, label: language === 'zh' ? "弥漫型" : "Diffuse" },
              { value: 4, label: language === 'zh' ? "混合" : "Mixed" },
            ])}

            <div className="pt-2 border-t border-white/5 grid grid-cols-2 gap-2">
              {renderToggle("vascularInvasion", language === 'zh' ? "脉管" : "LVI")}
              {renderToggle("neuralInvasion", language === 'zh' ? "神经" : "PNI")}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
});

ConceptReasoning.displayName = 'ConceptReasoning';
