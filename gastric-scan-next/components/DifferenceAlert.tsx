"use client";

import { Patient } from '@/types';
import { CheckCircle2, Cpu, ExternalLink, Info, Microscope, ShieldAlert, X } from 'lucide-react';
import React from 'react';

interface DifferenceAlertProps {
  isOpen: boolean;
  onClose: () => void;
  patients: Patient[];
  language: string;
}

export const DifferenceAlert: React.FC<DifferenceAlertProps> = ({ isOpen, onClose, patients, language }) => {
  if (!isOpen) return null;

  // For demonstration, we'll find patients where pT stage differs significantly from some logic
  // In a real app, this would be passed as a prop or calculated from real AI results
  const discrepancies = patients.filter(p => p.clinical && p.clinical.pathology.pT === "4").slice(0, 5);

  return (
    <div className="fixed inset-0 z-[100] flex items-center justify-end">
      <div className="absolute inset-0 bg-black/60 backdrop-blur-sm" onClick={onClose}></div>
      
      <div className="relative w-full max-w-md h-full bg-[#0b0b0d] border-l border-white/10 shadow-2xl flex flex-col animate-in slide-in-from-right duration-500">
        <div className="h-16 shrink-0 border-b border-white/10 flex items-center justify-between px-6 bg-black/40">
           <div className="flex items-center gap-3">
              <div className="w-8 h-8 rounded-lg bg-amber-500/20 border border-amber-500/30 flex items-center justify-center text-amber-500">
                 <ShieldAlert size={18} />
              </div>
              <div>
                 <div className="text-sm font-black text-gray-100 uppercase tracking-widest">{language === 'zh' ? '差异预警系统' : 'DIFFERENCE ALERTS'}</div>
                 <div className="text-[10px] text-gray-500 font-bold uppercase tracking-tighter">Consistency Check Pipeline</div>
              </div>
           </div>
           <button onClick={onClose} className="p-2 hover:bg-white/5 rounded-lg text-gray-500 hover:text-white transition-colors">
              <X size={20} />
           </button>
        </div>

        <div className="flex-1 overflow-y-auto p-6 custom-scrollbar">
           <div className="bg-amber-500/5 border border-amber-500/10 rounded-2xl p-4 mb-6">
              <div className="flex gap-3">
                 <Info size={16} className="text-amber-400 shrink-0 mt-0.5" />
                 <p className="text-xs text-amber-400/80 leading-relaxed font-medium">
                    {language === 'zh' 
                      ? '系统检测到以下病例的 AI 预测分期与专家标注（术后病理）存在显著差异，建议重点复核。' 
                      : 'The system has detected significant discrepancies between AI predictions and expert annotations (post-op pathology) for the following cases.'}
                 </p>
              </div>
           </div>

           <div className="space-y-4">
              {discrepancies.length > 0 ? discrepancies.map((p, idx) => (
                <div key={p.id} className="bg-white/[0.02] border border-white/5 rounded-2xl overflow-hidden hover:border-white/20 transition-all group">
                   <div className="px-4 py-3 border-b border-white/5 bg-white/[0.01] flex items-center justify-between">
                      <div className="flex items-center gap-2">
                         <span className="text-[11px] font-black text-gray-200 font-mono tracking-tighter">{p.id_short}</span>
                         <span className="text-[8px] px-1.5 py-0.5 bg-blue-500/10 text-blue-400 rounded-sm font-black uppercase tracking-tighter">Verified</span>
                      </div>
                      <button className="text-blue-500 hover:text-blue-400 transition-colors">
                         <ExternalLink size={14} />
                      </button>
                   </div>
                   <div className="p-4 grid grid-cols-2 gap-4">
                      <div className="flex flex-col gap-1">
                         <div className="flex items-center gap-1.5 text-[8px] font-black text-gray-600 uppercase tracking-widest">
                            <Microscope size={10} /> {language === 'zh' ? '术后病理' : 'PATHOLOGY'}
                         </div>
                         <div className="text-xl font-black text-emerald-400 font-mono tracking-tighter">pT{p.clinical?.pathology.pT}</div>
                      </div>
                      <div className="flex flex-col gap-1 border-l border-white/5 pl-4">
                         <div className="flex items-center gap-1.5 text-[8px] font-black text-gray-600 uppercase tracking-widest">
                            <Cpu size={10} /> {language === 'zh' ? 'AI 预测' : 'AI PREDICT'}
                         </div>
                         <div className="text-xl font-black text-red-500 font-mono tracking-tighter">cT3</div>
                      </div>
                   </div>
                   <div className="px-4 py-2 bg-amber-500/[0.03] border-t border-amber-500/10 flex items-center justify-between">
                      <span className="text-[9px] font-black text-amber-400/60 uppercase tracking-widest">{language === 'zh' ? '冲突等级' : 'CONFLICT LEVEL'}</span>
                      <span className="text-[9px] font-black text-amber-400 uppercase tracking-widest">{language === 'zh' ? '高' : 'HIGH'}</span>
                   </div>
                </div>
              )) : (
                <div className="flex flex-col items-center justify-center py-12 text-gray-600">
                   <CheckCircle2 size={48} className="opacity-20 mb-4" />
                   <span className="text-xs font-black uppercase tracking-[0.2em]">{language === 'zh' ? '暂无显著差异' : 'NO DISCREPANCIES'}</span>
                </div>
              )}
           </div>
        </div>

        <div className="shrink-0 p-6 border-t border-white/10 bg-black/40">
           <button onClick={onClose} className="w-full py-3 bg-white/5 hover:bg-white/10 border border-white/10 rounded-xl text-xs font-black uppercase tracking-widest text-gray-300 transition-all">
              {language === 'zh' ? '关闭面板' : 'CLOSE PANEL'}
           </button>
        </div>
      </div>
    </div>
  );
};

