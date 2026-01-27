"use client";

import { ConceptReasoning } from '@/components/ConceptReasoning';
import { DiagnosisPanel } from '@/components/DiagnosisPanel';
import { DifferenceAlert } from '@/components/DifferenceAlert';
import { Header } from '@/components/Header';
import { PatientList } from '@/components/PatientList';
import { Skeleton } from '@/components/Skeleton';
import { UltrasoundViewer } from '@/components/UltrasoundViewer';
import { useSettings } from '@/contexts/SettingsContext';
import { getConceptStateFromPatient } from '@/lib/patient-utils';
import { ConceptState, DEFAULT_STATE, Patient } from '@/types';
import { ChevronLeft, ChevronRight } from 'lucide-react';
import dynamic from 'next/dynamic';
import React, { useCallback, useMemo, useState } from 'react';

// 动态导入重型组件以减少初始加载体积
const StatisticsPanel = dynamic(
  () => import('@/components/StatisticsPanel').then(mod => ({ default: mod.StatisticsPanel })),
  {
    loading: () => <Skeleton className="h-96 w-full" />,
    ssr: false  // 统计面板不需要 SSR
  }
);

const ComparePatients = dynamic(
  () => import('@/components/ComparePatients').then(mod => ({ default: mod.ComparePatients })),
  {
    loading: () => <div className="p-4 text-gray-400">Loading comparison...</div>,
    ssr: false
  }
);

const ExplainableAnalysis = dynamic(
  () => import('@/components/ExplainableAnalysis').then(mod => ({ default: mod.ExplainableAnalysis })),
  {
    loading: () => <Skeleton className="h-96 w-full" />,
    ssr: false
  }
);

export default function Home() {
  const { dataset, cohortYear, language } = useSettings();
  const [conceptState, setConceptState] = useState<ConceptState>(DEFAULT_STATE);
  const [selectedPatient, setSelectedPatient] = useState<Patient | null>(null);
  const [sidebarWidth, setSidebarWidth] = useState(300);
  const [isSidebarOpen, setIsSidebarOpen] = useState(true);
  const [isReportExpanded, setIsReportExpanded] = useState(false);
  const [showStatistics, setShowStatistics] = useState(false);
  const [showDifferenceAlert, setShowDifferenceAlert] = useState(false);
  const [showExplainableAnalysis, setShowExplainableAnalysis] = useState(false);
  const [compareList, setCompareList] = useState<Patient[]>([]);
  const [allPatients, setAllPatients] = useState<Patient[]>([]);
  const [patientConceptStates, setPatientConceptStates] = useState<Map<string, ConceptState>>(new Map());

  // 获取同一患者的所有图片
  const siblingImages = useMemo(() => {
    if (!selectedPatient || !allPatients.length) return [];
    const patientId = selectedPatient.patient_id;
    return allPatients.filter(p => p.patient_id === patientId);
  }, [selectedPatient, allPatients]);

  const handleStateChange = useCallback((key: keyof ConceptState, value: number) => {
    setConceptState(prev => {
      const newState = {
        ...prev,
        [key]: value
      };
      // 更新当前患者的概念状态
      if (selectedPatient) {
        setPatientConceptStates(prevMap => {
          const newMap = new Map(prevMap);
          newMap.set(selectedPatient.id, newState);
          return newMap;
        });
      }
      return newState;
    });
  }, [selectedPatient]);

  // 当选择新患者时，加载或使用默认状态
  React.useEffect(() => {
    if (selectedPatient) {
      const savedState = patientConceptStates.get(selectedPatient.id);
      if (savedState) {
        setConceptState(savedState);
      } else {
        // 尝试从患者临床数据中加载
        const fromPatient = getConceptStateFromPatient(selectedPatient);
        setConceptState(fromPatient);
        // 保存到状态中
        setPatientConceptStates(prevMap => {
          const newMap = new Map(prevMap);
          newMap.set(selectedPatient.id, fromPatient);
          return newMap;
        });
      }
    }
  }, [selectedPatient, patientConceptStates]);

  return (
    <main className="flex h-screen w-screen flex-col bg-[#000000] text-gray-200 overflow-hidden selection:bg-blue-500/30">
      {/* Header: Fixed Height */}
      <div className="h-16 shrink-0 border-b border-white/10 z-50">
        <Header onShowStatistics={() => setShowStatistics(true)} />
      </div>

      {/* Main Layout: Flex Row */}
      <div className="flex flex-1 min-h-0 overflow-hidden relative">
        
        {/* Left: Patient List (Collapsible) */}
        <div 
            className={`shrink-0 border-r border-white/5 bg-[#08080a] flex flex-col min-h-0 z-40 transition-all duration-300 ease-in-out relative ${
                isSidebarOpen ? 'translate-x-0' : '-translate-x-full opacity-0 border-none'
            }`}
            style={{ width: isSidebarOpen ? `${sidebarWidth}px` : '0px' }}
        >
          <div className="flex-1 min-h-0 overflow-hidden">
            <PatientList 
              key={`${dataset}-${cohortYear}`} 
              onSelect={setSelectedPatient} 
              onCompare={setCompareList}
              selectedId={selectedPatient?.id || null}
              onPatientsLoaded={setAllPatients}
            />
          </div>

          {/* Sidebar Footer: Status & Issues */}
          <div className="shrink-0 p-3 border-t border-white/5 bg-black/40 flex items-center justify-between">
            <button 
              onClick={() => setShowDifferenceAlert(true)}
              className="flex items-center gap-2 px-3 py-1.5 bg-amber-500/10 hover:bg-amber-500/20 border border-amber-500/20 rounded-full transition-all group"
            >
              <div className="w-5 h-5 rounded-full bg-amber-500 flex items-center justify-center text-[10px] font-black text-white shadow-[0_0_10px_rgba(245,158,11,0.5)] group-hover:scale-110 transition-transform">N</div>
              <span className="text-[10px] font-black text-amber-400 uppercase tracking-widest">{language === 'zh' ? '1条 差异预警' : '1 Issue Found'}</span>
            </button>
            <div className="flex items-center gap-3">
               <div className="h-1.5 w-1.5 rounded-full bg-emerald-500 animate-pulse"></div>
               <span className="text-[8px] font-black text-gray-500 uppercase tracking-widest">PACS: {language === 'zh' ? '已连接' : 'ONLINE'}</span>
            </div>
          </div>
          
          {/* Resize Handle */}
          {isSidebarOpen && (
            <div 
              className="absolute right-0 top-0 w-1 h-full cursor-col-resize hover:bg-blue-500/30 transition-colors z-50"
              onMouseDown={(e) => {
                const startX = e.clientX;
                const startWidth = sidebarWidth;
                const onMouseMove = (e: MouseEvent) => {
                  const newWidth = Math.min(Math.max(240, startWidth + (e.clientX - startX)), 450);
                  setSidebarWidth(newWidth);
                };
                const onMouseUp = () => {
                  document.removeEventListener('mousemove', onMouseMove);
                  document.removeEventListener('mouseup', onMouseUp);
                };
                document.addEventListener('mousemove', onMouseMove);
                document.addEventListener('mouseup', onMouseUp);
              }}
            />
          )}
        </div>

        {/* Sidebar Toggle Button (Floating) */}
        {!isReportExpanded && (
          <button 
              onClick={() => setIsSidebarOpen(!isSidebarOpen)}
              className={`absolute top-6 z-40 bg-[#111114]/80 backdrop-blur-md border border-white/10 text-gray-500 hover:text-white p-1.5 rounded-full shadow-2xl transition-all duration-300 hover:bg-blue-600 hover:border-blue-500 ${
                  isSidebarOpen ? 'left-[285px]' : 'left-4'
              }`}
              style={{ left: isSidebarOpen ? `${sidebarWidth - 12}px` : '16px' }}
          >
              {isSidebarOpen ? <ChevronLeft size={14} /> : <ChevronRight size={14} />}
          </button>
        )}

        {/* Middle: Viewer (Flexible, Darkest Background) */}
        <div className="flex-1 flex flex-col min-h-0 bg-black relative min-w-0 shadow-[inset_0_0_20px_rgba(0,0,0,0.5)]">
          <UltrasoundViewer 
            key={selectedPatient?.id} 
            patient={selectedPatient} 
            siblingImages={siblingImages}
            onSelectSibling={setSelectedPatient}
            candidates={allPatients}
            onShowAnalysis={() => setShowExplainableAnalysis(true)}
          />
        </div>

        {/* Right: Analysis (Fixed Width, Split Vertically) */}
        <div className="w-[420px] shrink-0 border-l border-white/10 bg-panel-bg flex flex-col min-h-0 z-40 transition-all duration-300">
          
          {/* Top Right: Reasoning (35% Height) - Reduced from 45% to give more space to diagnosis */}
          <div className="h-[35%] shrink-0 border-b border-white/10 flex flex-col min-h-0 bg-panel-bg">
             <ConceptReasoning state={conceptState} onChange={handleStateChange} onReset={() => setConceptState(DEFAULT_STATE)} />
          </div>
          
          <div className="flex-1 flex flex-col min-h-0 bg-bg-dark relative">
             <DiagnosisPanel 
               state={conceptState} 
               patient={selectedPatient} 
               candidates={allPatients}
               onSelectPatient={setSelectedPatient}
               onExpandedChange={setIsReportExpanded} 
             />
          </div>
          
        </div>

        {/* Statistics Panel Modal */}
        {showStatistics && (
          <div className="fixed inset-0 bg-black/40 backdrop-blur-sm z-[100] flex items-center justify-center p-8 animate-in fade-in duration-300">
            <div className="bg-[#050507] border border-white/15 rounded-3xl w-full max-w-5xl h-[90vh] flex flex-col shadow-[0_30px_100px_rgba(0,0,0,0.8)] overflow-hidden">
              <StatisticsPanel 
                patients={allPatients} 
                conceptStates={patientConceptStates} 
                onClose={() => setShowStatistics(false)}
              />
            </div>
          </div>
        )}

        {/* Difference Alert Panel */}
        <DifferenceAlert 
          isOpen={showDifferenceAlert} 
          onClose={() => setShowDifferenceAlert(false)} 
          patients={allPatients}
          language={language}
        />

        {/* Case Comparison View */}
        {compareList.length === 2 && (
          <ComparePatients 
            patients={compareList}
            conceptStates={patientConceptStates}
            onClose={() => setCompareList([])}
            language={language}
          />
        )}

        {/* Explainable Analysis Modal */}
        <ExplainableAnalysis
          patient={selectedPatient}
          isOpen={showExplainableAnalysis}
          onClose={() => setShowExplainableAnalysis(false)}
        />

      </div>
    </main>
  );
}
