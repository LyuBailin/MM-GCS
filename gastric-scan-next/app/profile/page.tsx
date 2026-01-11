"use client";

import React, { useEffect, useState } from 'react';
import { Header } from '@/components/Header';
import { User, Mail, Phone, MapPin, Award, BookOpen, Calendar, Activity, ChevronRight, ShieldCheck, Zap, BarChart3, Clock } from 'lucide-react';
import { useSettings } from '@/contexts/SettingsContext';

export default function ProfilePage() {
  const { t, dataset, language } = useSettings();
  const [stats, setStats] = useState({ totalCases: 0 });

  useEffect(() => {
    fetch(`/api/patients?dataset=${dataset}`)
      .then(res => res.json())
      .then(data => {
        if (Array.isArray(data)) {
           setStats(s => ({ ...s, totalCases: data.length }));
        }
      })
      .catch(console.error);
  }, [dataset]);

  // Profile data (can be moved to a separate file or context in a real app)
  const profileInfo = {
    name: language === 'zh' ? '林医生' : 'Dr. Lin',
    role: language === 'zh' ? '主任医师' : 'Chief Physician',
    email: 'dr.lin@hospital.edu.cn',
    phone: '+86 591 8888 8888',
    department: language === 'zh' ? '合作医院超声科' : 'Collaborating Hospital Ultrasound',
    joined: '2018-03-15',
    specialty: language === 'zh' ? '胃肠道超声、肿瘤分期 AI 辅助诊断' : 'GI Ultrasound, AI-aided Tumor Staging'
  };

  return (
    <main className="flex h-screen w-screen flex-col bg-[#050507] text-gray-200 overflow-hidden relative">
      {/* Background Atmosphere - Simplified to Deep Blues/Slates */}
      <div className="absolute top-0 left-0 w-full h-full pointer-events-none overflow-hidden z-0">
        <div className="absolute -top-[20%] -left-[10%] w-[60%] h-[60%] bg-blue-900/10 blur-[150px] rounded-full"></div>
        <div className="absolute top-[40%] -right-[10%] w-[50%] h-[50%] bg-emerald-900/5 blur-[150px] rounded-full"></div>
        <div className="absolute inset-0 medical-grid opacity-15"></div>
      </div>

      <div className="h-16 shrink-0 border-b border-white/10 z-50 bg-[#08090a]/80 backdrop-blur-md">
        <Header />
      </div>

      <div className="flex-1 overflow-y-auto p-8 custom-scrollbar relative z-10">
        <div className="max-w-6xl mx-auto space-y-8 animate-in fade-in slide-in-from-bottom-4 duration-700">
          
          {/* Profile Section */}
          <div className="flex flex-col lg:flex-row gap-8 items-start">
            
            {/* Left: Identity Card - More Industrial/Medical */}
            <div className="w-full lg:w-[380px] shrink-0 bg-[#0d0d0f]/90 backdrop-blur-xl border border-white/10 rounded-3xl p-8 shadow-2xl relative overflow-hidden group">
              <div className="absolute top-0 left-0 w-full h-1 bg-blue-600"></div>
              
              <div className="flex flex-col items-center text-center">
                <div className="relative mb-6">
                  <div className="w-32 h-32 rounded-3xl bg-slate-800 p-1 shadow-[0_0_30px_rgba(59,130,246,0.2)] group-hover:scale-105 transition-transform duration-500 border border-white/10">
                    <div className="w-full h-full rounded-[22px] bg-[#0d0d0f] flex items-center justify-center text-4xl font-black text-blue-500">
                      DR
                    </div>
                  </div>
                  <div className="absolute -bottom-2 -right-2 w-10 h-10 rounded-2xl bg-blue-600 border-4 border-[#0d0d0f] flex items-center justify-center text-white shadow-lg">
                    <ShieldCheck size={20} />
                  </div>
                </div>

                <h1 className="text-2xl font-black text-white tracking-tight mb-1">{profileInfo.name}</h1>
                <div className="px-3 py-1 rounded-full bg-blue-500/10 border border-blue-500/20 text-blue-400 text-[10px] font-black uppercase tracking-widest mb-6">
                  {profileInfo.role}
                </div>

                <div className="w-full space-y-3">
                  <div className="flex items-center gap-4 p-3.5 bg-white/[0.02] hover:bg-white/[0.05] rounded-2xl border border-white/5 transition-all text-left group/item">
                    <div className="w-10 h-10 rounded-xl bg-white/5 flex items-center justify-center text-gray-500 group-hover/item:text-blue-400 group-hover/item:bg-blue-500/10 transition-colors">
                      <Mail size={18} />
                    </div>
                    <div className="flex flex-col min-w-0">
                      <span className="text-[8px] font-black text-gray-600 uppercase tracking-widest">Digital ID</span>
                      <span className="text-xs font-medium text-gray-400 truncate font-mono">{profileInfo.email}</span>
                    </div>
                  </div>

                  <div className="flex items-center gap-4 p-3.5 bg-white/[0.02] hover:bg-white/[0.05] rounded-2xl border border-white/5 transition-all text-left group/item">
                    <div className="w-10 h-10 rounded-xl bg-white/5 flex items-center justify-center text-gray-500 group-hover/item:text-blue-400 group-hover/item:bg-blue-500/10 transition-colors">
                      <MapPin size={18} />
                    </div>
                    <div className="flex flex-col">
                      <span className="text-[8px] font-black text-gray-600 uppercase tracking-widest">Affiliation</span>
                      <span className="text-xs font-medium text-gray-400">{profileInfo.department}</span>
                    </div>
                  </div>

                  {/* Research Impact - PhD Style */}
                  <div className="pt-4 mt-4 border-t border-white/5 w-full">
                    <div className="grid grid-cols-2 gap-2">
                      <div className="bg-white/[0.02] p-3 rounded-2xl border border-white/5 text-left">
                        <span className="text-[8px] font-black text-gray-600 uppercase">H-Index</span>
                        <div className="text-lg font-black text-blue-400 font-mono">24</div>
                      </div>
                      <div className="bg-white/[0.02] p-3 rounded-2xl border border-white/5 text-left">
                        <span className="text-[8px] font-black text-gray-600 uppercase">Citations</span>
                        <div className="text-lg font-black text-blue-400 font-mono">1.2k+</div>
                      </div>
                    </div>
                  </div>
                </div>
              </div>
            </div>

            {/* Right: Dashboard Analytics */}
            <div className="flex-1 space-y-8">
              
              {/* Top Row: Quick Stats - Blue/Cyan/Emerald */}
              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                <div className="bg-[#0d0d0f]/60 backdrop-blur-md border border-blue-500/20 p-6 rounded-3xl shadow-xl hover:border-blue-500/40 transition-all relative overflow-hidden group">
                  <div className="absolute -right-4 -bottom-4 opacity-[0.02] group-hover:scale-110 transition-transform duration-700">
                    <BookOpen size={120} className="text-blue-500" />
                  </div>
                  <div className="flex items-center gap-3 mb-4">
                    <div className="w-8 h-8 rounded-lg bg-blue-500/10 flex items-center justify-center text-blue-400">
                      <BarChart3 size={18} />
                    </div>
                    <span className="text-[10px] font-black text-gray-500 uppercase tracking-[0.2em]">{language === 'zh' ? '总病例数' : 'Total Cases'}</span>
                  </div>
                  <div className="text-4xl font-black text-white font-mono tracking-tighter mb-1">{stats.totalCases}</div>
                  <div className="flex items-center gap-2 text-[10px] text-emerald-500 font-bold">
                    <Zap size={12} /> +12 {language === 'zh' ? '本周新增' : 'this week'}
                  </div>
                </div>

                <div className="bg-[#0d0d0f]/60 backdrop-blur-md border border-cyan-500/20 p-6 rounded-3xl shadow-xl hover:border-cyan-500/40 transition-all relative overflow-hidden group">
                  <div className="absolute -right-4 -bottom-4 opacity-[0.02] group-hover:scale-110 transition-transform duration-700">
                    <ShieldCheck size={120} className="text-cyan-500" />
                  </div>
                  <div className="flex items-center gap-3 mb-4">
                    <div className="w-8 h-8 rounded-lg bg-cyan-500/10 flex items-center justify-center text-cyan-400">
                      <ShieldCheck size={18} />
                    </div>
                    <span className="text-[10px] font-black text-gray-500 uppercase tracking-[0.2em]">{language === 'zh' ? '诊断准确率' : 'Accuracy'}</span>
                  </div>
                  <div className="text-4xl font-black text-white font-mono tracking-tighter mb-1">94.2%</div>
                  <div className="text-[10px] text-gray-500 font-bold uppercase tracking-widest">v4.2 Stable Engine</div>
                </div>

                <div className="bg-[#0d0d0f]/60 backdrop-blur-md border border-emerald-500/20 p-6 rounded-3xl shadow-xl hover:border-emerald-500/40 transition-all relative overflow-hidden group">
                  <div className="absolute -right-4 -bottom-4 opacity-[0.02] group-hover:scale-110 transition-transform duration-700">
                    <Activity size={120} className="text-emerald-500" />
                  </div>
                  <div className="flex items-center gap-3 mb-4">
                    <div className="w-8 h-8 rounded-lg bg-emerald-500/10 flex items-center justify-center text-emerald-400">
                      <Clock size={18} />
                    </div>
                    <span className="text-[10px] font-black text-gray-500 uppercase tracking-[0.2em]">{language === 'zh' ? '平均诊断用时' : 'Avg. Time'}</span>
                  </div>
                  <div className="text-4xl font-black text-white font-mono tracking-tighter mb-1">4.5<span className="text-sm font-bold text-gray-500 ml-1">m</span></div>
                  <div className="text-[10px] text-gray-500 font-bold uppercase tracking-widest">{language === 'zh' ? '单病例推理耗时' : 'Real-time inference'}</div>
                </div>
              </div>

              {/* Research Specialties & Publications */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                <div className="bg-[#0d0d0f]/40 backdrop-blur-sm border border-white/5 rounded-3xl p-6">
                  <div className="flex items-center gap-3 mb-6">
                    <div className="w-1.5 h-4 bg-blue-500 rounded-full"></div>
                    <h3 className="text-sm font-black text-gray-200 uppercase tracking-[0.2em]">{language === 'zh' ? '研究领域与特长' : 'Research Specialties'}</h3>
                  </div>
                  <div className="flex flex-wrap gap-2.5">
                    {profileInfo.specialty.split('、').map((spec, i) => (
                      <div key={i} className="px-3.5 py-1.5 bg-blue-500/5 border border-blue-500/10 rounded-xl text-[11px] font-bold text-gray-400 hover:text-blue-400 hover:border-blue-500/30 transition-all cursor-default">
                        {spec}
                      </div>
                    ))}
                    <div className="px-3.5 py-1.5 bg-emerald-500/5 border border-emerald-500/10 rounded-xl text-[11px] font-bold text-gray-400 hover:text-emerald-400 hover:border-emerald-500/30 transition-all cursor-default">
                      Deep Learning
                    </div>
                    <div className="px-3.5 py-1.5 bg-slate-500/5 border border-slate-500/10 rounded-xl text-[11px] font-bold text-gray-400 hover:text-white transition-all cursor-default">
                      Radiomics
                    </div>
                  </div>
                </div>

                <div className="bg-[#0d0d0f]/40 backdrop-blur-sm border border-white/5 rounded-3xl p-6">
                  <div className="flex items-center gap-3 mb-6">
                    <div className="w-1.5 h-4 bg-blue-500 rounded-full"></div>
                    <h3 className="text-sm font-black text-gray-200 uppercase tracking-[0.2em]">{language === 'zh' ? '核心论文成果' : 'Core Publications'}</h3>
                  </div>
                  <div className="space-y-3">
                    {[
                      'Nature Medicine (2024) - AI in Gastric Staging',
                      'Radiology (2023) - Multi-modal Fusion',
                      'IEEE TMI (2022) - Explainable Features'
                    ].map((pub, i) => (
                      <div key={i} className="flex items-center gap-3 text-[11px] text-gray-500 font-medium">
                        <div className="w-1 h-1 rounded-full bg-blue-500/40"></div>
                        <span className="truncate italic">{pub}</span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>

              {/* Recent Activity - Terminal/Log Style */}
              <div className="bg-[#0d0d0f]/80 backdrop-blur-xl border border-white/10 rounded-3xl overflow-hidden shadow-2xl flex flex-col">
                <div className="px-8 py-5 border-b border-white/5 bg-white/[0.01] flex items-center justify-between">
                  <div className="flex items-center gap-3">
                    <div className="w-8 h-8 rounded-lg bg-blue-500/10 flex items-center justify-center text-blue-400">
                      <Activity size={18} />
                    </div>
                    <span className="font-black text-xs text-gray-200 uppercase tracking-widest">{language === 'zh' ? '工作流日志' : 'Workflow Engine Log'}</span>
                  </div>
                  <div className="flex items-center gap-4">
                    <div className="flex items-center gap-1.5">
                      <div className="w-1.5 h-1.5 rounded-full bg-emerald-500 animate-pulse"></div>
                      <span className="text-[8px] font-black text-gray-600 uppercase">Engine Ready</span>
                    </div>
                    <button className="text-[10px] font-black text-blue-500 uppercase tracking-tighter hover:text-blue-400 transition-colors">
                      {language === 'zh' ? '导出日志' : 'Export Logs'}
                    </button>
                  </div>
                </div>
                <div className="divide-y divide-white/[0.02] max-h-[350px] overflow-y-auto custom-scrollbar font-mono">
                  {[1,2,3,4,5,6,7,8].map((i) => (
                    <div key={i} className="px-8 py-3.5 flex justify-between items-center hover:bg-blue-500/[0.02] transition-colors group cursor-pointer border-l-2 border-transparent hover:border-blue-500/40">
                       <div className="flex items-center gap-4">
                          <span className="text-[10px] text-gray-700 font-bold">0{i}</span>
                          <div className="flex flex-col">
                            <span className="text-[11px] font-bold text-gray-400 group-hover:text-blue-400 transition-colors">
                              {language === 'zh' ? '病例推理' : 'INFERENCE_TASK'} :: <span className="text-gray-200">1MC_142471{i}</span>
                            </span>
                            <div className="flex gap-3 mt-0.5">
                              <span className="text-[9px] text-gray-600 uppercase font-bold">Status: [SUCCESS]</span>
                              <span className="text-[9px] text-gray-600 uppercase font-bold">Latency: 142ms</span>
                            </div>
                          </div>
                       </div>
                       <div className="flex items-center gap-4">
                         <span className="text-[10px] text-gray-600 font-bold">2023-11-19 14:3{i}</span>
                         <ChevronRight size={14} className="text-gray-800 group-hover:text-blue-500 transition-all transform group-hover:translate-x-1" />
                       </div>
                    </div>
                  ))}
                </div>
              </div>

            </div>
          </div>

        </div>
      </div>
    </main>
  );
}

