"use client";

import React from 'react';
import { Patient, ConceptState } from '@/types';
import { X, ArrowLeftRight, Microscope, Cpu, User } from 'lucide-react';
import { UltrasoundViewer } from './UltrasoundViewer';
import { DiagnosisPanel } from './DiagnosisPanel';

interface ComparePatientsProps {
  patients: Patient[];
  conceptStates: Map<string, ConceptState>;
  onClose: () => void;
  language: string;
}

export const ComparePatients: React.FC<ComparePatientsProps> = ({ patients, conceptStates, onClose, language }) => {
  if (patients.length < 2) return null;

  return (
    <div className="fixed inset-0 z-[100] bg-[#050507] flex flex-col animate-in fade-in duration-500">
      {/* Header */}
      <div className="h-16 shrink-0 border-b border-white/10 flex items-center justify-between px-6 bg-black/40">
         <div className="flex items-center gap-4">
            <div className="w-10 h-10 rounded-xl bg-indigo-500/20 border border-indigo-500/30 flex items-center justify-center text-indigo-400 shadow-2xl">
               <ArrowLeftRight size={20} />
            </div>
            <div>
               <div className="text-sm font-black text-gray-100 uppercase tracking-widest">{language === 'zh' ? '科研病例对比' : 'CASE COMPARISON'}</div>
               <div className="text-[10px] text-gray-500 font-bold uppercase tracking-tighter">Dual-Case Differential Analysis</div>
            </div>
         </div>
         <button onClick={onClose} className="p-2 hover:bg-white/5 rounded-lg text-gray-500 hover:text-white transition-colors border border-white/10">
            <X size={20} />
         </button>
      </div>

      {/* Comparison Grid */}
      <div className="flex-1 overflow-hidden flex divide-x divide-white/10">
         {patients.map((p, idx) => (
            <div key={p.id} className="flex-1 flex flex-col min-w-0 bg-black">
               {/* Patient Identity Bar */}
               <div className="h-14 shrink-0 px-6 border-b border-white/5 bg-white/[0.02] flex items-center justify-between">
                  <div className="flex items-center gap-3">
                     <div className="w-7 h-7 rounded-full bg-blue-500/10 border border-blue-500/20 flex items-center justify-center text-blue-400">
                        <User size={14} />
                     </div>
                     <span className="text-xs font-black text-gray-200 font-mono tracking-tighter uppercase">{p.id_short}</span>
                  </div>
                  <div className="flex gap-4">
                     <span className="text-[10px] font-black text-gray-500 uppercase">{p.clinical?.sex} / {p.clinical?.age}{language === 'zh' ? '岁' : 'y'}</span>
                     <span className="text-[10px] font-black text-emerald-500 uppercase tracking-widest">{p.clinical?.pathology.pT ? `pT${p.clinical.pathology.pT}` : 'Unknown pT'}</span>
                  </div>
               </div>

               {/* Viewers Container */}
               <div className="flex-1 flex flex-col min-h-0 divide-y divide-white/5">
                  <div className="flex-1 relative">
                     <UltrasoundViewer 
                        patient={p} 
                        siblingImages={[]} // Simplified for comparison
                     />
                  </div>
                  <div className="h-[40%] bg-panel-bg overflow-hidden relative">
                     <DiagnosisPanel 
                        state={conceptStates.get(p.id) || {} as ConceptState} 
                        patient={p} 
                     />
                  </div>
               </div>
            </div>
         ))}
      </div>
      
      {/* Footer / Summary Stats */}
      <div className="h-12 shrink-0 border-t border-white/10 bg-black/80 flex items-center justify-center">
         <div className="flex gap-12 text-[10px] font-black text-gray-500 uppercase tracking-[0.2em]">
            <div className="flex items-center gap-2"><div className="w-2 h-2 rounded-full bg-blue-500"></div> {language === 'zh' ? '分化程度对比' : 'DIFF_DIFFERENTIATION'}</div>
            <div className="flex items-center gap-2"><div className="w-2 h-2 rounded-full bg-purple-500"></div> {language === 'zh' ? '淋巴结转移风险' : 'DIFF_NODAL_RISK'}</div>
            <div className="flex items-center gap-2"><div className="w-2 h-2 rounded-full bg-amber-500"></div> {language === 'zh' ? '临床生化指标' : 'DIFF_BIOMARKERS'}</div>
         </div>
      </div>
    </div>
  );
};

