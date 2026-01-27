"use client";

import React, { useState, useRef, useEffect } from 'react';
import { useSettings } from '@/contexts/SettingsContext';
import { Activity, ChevronRight, Building2, Globe, User, Settings, LogOut, FileText, BarChart2 } from 'lucide-react';
import { useRouter } from 'next/navigation';
import { OptimizedImage } from '@/components/OptimizedImage';

interface HeaderProps {
  onShowStatistics?: () => void;
}

export const Header: React.FC<HeaderProps> = ({ onShowStatistics }) => {
  const { language, setLanguage, dataset, setDataset, cohortYear, setCohortYear, treatmentType, setTreatmentType, t } = useSettings();
  const [showUserMenu, setShowUserMenu] = useState(false);
  const menuRef = useRef<HTMLDivElement>(null);
  const router = useRouter();

  // Close menu when clicking outside
  useEffect(() => {
    const handleClickOutside = (event: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(event.target as Node)) {
        setShowUserMenu(false);
      }
    };
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, []);

  const handleNavigate = (path: string) => {
      router.push(path);
      setShowUserMenu(false);
  };

  return (
    <header className="h-full w-full flex items-center justify-between px-5 bg-[#08090a] border-b border-white/10 shadow-[0_4px_20px_rgba(0,0,0,0.4)] z-50 relative">
      {/* Background Glow */}
      <div className="absolute top-[-50%] left-[-10%] w-[40%] h-[200%] bg-blue-500/5 blur-[120px] pointer-events-none overflow-hidden"></div>
      
      <div className="flex items-center gap-6 relative z-10">
        {/* Logo Block */}
        <div 
            className="flex items-center gap-3.5 group cursor-pointer select-none"
            onClick={() => router.push('/')}
        >
          <div className="relative w-11 h-11 rounded-xl overflow-hidden border border-white/10 shadow-2xl group-hover:border-blue-500/50 transition-all duration-500">
            <OptimizedImage
              src="/image.png"
              alt="Collaborating Hospital Logo"
              className="w-full h-full object-contain bg-white/5 p-1.5 group-hover:scale-110 transition-transform duration-700"
              width={44}
              height={44}
            />
          </div>
          <div className="flex flex-col justify-center gap-0.5">
            <h1 className="font-black text-sm tracking-[0.1em] text-gray-100 leading-none uppercase">
              {t.title}
            </h1>
            <div className="flex items-center gap-2">
              <span className="text-[9px] font-black text-blue-500/80 uppercase tracking-[0.2em] flex items-center gap-1.5">
                {t.hospital}
              </span>
              <span className="w-1 h-px bg-white/10"></span>
              <span className="text-[9px] font-bold text-gray-600 tracking-widest uppercase">{t.subtitle}</span>
            </div>
          </div>
        </div>

        <div className="h-8 w-px bg-white/10 hidden md:block"></div>

        {/* Controls: Language, Cohort & Dataset */}
        <div className="hidden lg:flex items-center gap-3">
            {/* Language Switcher */}
            <button 
                onClick={() => setLanguage(language === 'en' ? 'zh' : 'en')}
                className="flex items-center gap-2 text-[10px] font-black text-gray-500 hover:text-blue-400 transition-all bg-white/[0.03] hover:bg-white/[0.08] px-3 py-1.5 rounded-lg border border-white/5 hover:border-blue-500/30"
            >
                <Globe size={12} />
                {language === 'en' ? 'EN' : 'ZH'}
            </button>

            {/* Cohort Year Switcher */}
            <div className="flex items-center gap-1 bg-white/[0.02] p-1 rounded-xl border border-white/5">
                {(['2025', '2024', '2019'] as const).map((year) => (
                    <button 
                        key={year}
                        onClick={() => setCohortYear(year)}
                        className={`px-3 py-1 text-[10px] font-black rounded-lg transition-all ${
                          cohortYear === year 
                            ? 'bg-blue-600 text-white shadow-[0_0_15px_rgba(37,99,235,0.4)]' 
                            : 'text-gray-500 hover:text-gray-300 hover:bg-white/5'
                        }`}
                    >
                        {year}
                    </button>
                ))}
            </div>

            {/* Dataset Switcher */}
            <div className="flex items-center gap-1 bg-white/[0.02] p-1 rounded-xl border border-white/5">
                <button 
                    onClick={() => setDataset('original')}
                    className={`px-3 py-1 text-[10px] font-black rounded-lg transition-all ${
                      dataset === 'original' 
                        ? 'bg-slate-700 text-white shadow-lg' 
                        : 'text-gray-500 hover:text-gray-300 hover:bg-white/5'
                    }`}
                >
                    ORIGINAL
                </button>
                <button 
                    onClick={() => setDataset('cropped')}
                    className={`px-3 py-1 text-[10px] font-black rounded-lg transition-all ${
                      dataset === 'cropped' 
                        ? 'bg-amber-700 text-white shadow-lg' 
                        : 'text-gray-500 hover:text-gray-300 hover:bg-white/5'
                    }`}
                >
                    CROPPED
                </button>
            </div>
        </div>
      </div>

      {/* Right Status & User Menu */}
      <div className="flex items-center gap-6 relative z-10">
        {/* Statistics Button */}
        {onShowStatistics && (
          <button
            onClick={onShowStatistics}
            className="flex items-center gap-2 bg-purple-500/5 px-3 py-1.5 rounded-xl border border-purple-500/20 hover:border-purple-500/50 hover:bg-purple-500/10 transition-all text-purple-400 group"
            title={language === 'zh' ? '队列统计分析' : 'View Cohort Statistics'}
          >
            <BarChart2 size={14} className="group-hover:rotate-12 transition-transform" />
            <span className="text-[10px] font-black uppercase tracking-widest">{language === 'zh' ? '统计分析' : 'Stats'}</span>
          </button>
        )}
        
        <div className="hidden md:flex items-center gap-2.5 bg-emerald-500/5 px-3 py-1.5 rounded-xl border border-emerald-500/10 shadow-inner">
            <div className="relative flex h-1.5 w-1.5">
              <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75"></span>
              <span className="relative inline-flex rounded-full h-1.5 w-1.5 bg-emerald-500"></span>
            </div>
            <span className="text-emerald-500/90 text-[10px] font-black tracking-[0.2em] uppercase">{t.status.online}</span>
        </div>
        
        {/* User Avatar Menu */}
        <div className="relative" ref={menuRef}>
            <button 
                onClick={() => setShowUserMenu(!showUserMenu)}
                className={`w-9 h-9 rounded-xl border flex items-center justify-center text-xs font-black transition-all duration-300 shadow-2xl relative group ${
                    showUserMenu 
                    ? 'bg-blue-600 border-blue-400 text-white ring-4 ring-blue-500/20' 
                    : 'bg-gradient-to-tr from-[#1a1a1e] to-[#2a2a30] border-white/10 text-gray-400 hover:border-blue-500/50 hover:text-white'
                }`}
            >
              DR
              <div className="absolute -bottom-0.5 -right-0.5 w-2.5 h-2.5 bg-emerald-500 rounded-full border-2 border-[#08090a] z-10"></div>
            </button>

            {/* Dropdown Menu */}
            {showUserMenu && (
                <div className="absolute right-0 top-full mt-2 w-64 bg-[#0d0d0f]/95 backdrop-blur-2xl border border-white/10 rounded-2xl shadow-[0_20px_50px_rgba(0,0,0,0.5)] py-2 flex flex-col z-[1000] animate-in fade-in zoom-in-95 duration-200 origin-top-right">
                    <div className="px-4 py-4 border-b border-white/5 bg-white/[0.02] mb-1">
                        <div className="flex items-center gap-3">
                            <div className="w-10 h-10 rounded-xl bg-blue-600 flex items-center justify-center text-sm font-black text-white shadow-lg">DR</div>
                            <div className="flex flex-col">
                                <div className="text-sm font-black text-gray-100 tracking-tight">{t.userMenu.name}</div>
                                <div className="text-[10px] font-bold text-blue-500 uppercase tracking-widest mt-0.5">{t.userMenu.role}</div>
                            </div>
                        </div>
                    </div>
                    
                    <div className="px-2 space-y-0.5">
                        <button 
                            onClick={() => handleNavigate('/profile')}
                            className="w-full flex items-center justify-between px-3 py-2.5 text-[11px] font-black uppercase tracking-widest text-gray-400 hover:text-white hover:bg-blue-600/10 rounded-xl transition-all group/item"
                        >
                            <div className="flex items-center gap-3">
                                <div className="w-7 h-7 rounded-lg bg-white/5 flex items-center justify-center group-hover/item:bg-blue-500/20 group-hover/item:text-blue-400 transition-colors">
                                    <User size={14} />
                                </div>
                                {t.userMenu.profile}
                            </div>
                            <ChevronRight size={12} className="opacity-0 group-hover/item:opacity-100 -translate-x-2 group-hover/item:translate-x-0 transition-all" />
                        </button>

                        <button 
                            onClick={() => handleNavigate('/reports')}
                            className="w-full flex items-center justify-between px-3 py-2.5 text-[11px] font-black uppercase tracking-widest text-gray-400 hover:text-white hover:bg-emerald-600/10 rounded-xl transition-all group/item"
                        >
                            <div className="flex items-center gap-3">
                                <div className="w-7 h-7 rounded-lg bg-white/5 flex items-center justify-center group-hover/item:bg-emerald-500/20 group-hover/item:text-emerald-400 transition-colors">
                                    <FileText size={14} />
                                </div>
                                {t.userMenu.reports}
                            </div>
                            <ChevronRight size={12} className="opacity-0 group-hover/item:opacity-100 -translate-x-2 group-hover/item:translate-x-0 transition-all" />
                        </button>

                        <button 
                            className="w-full flex items-center justify-between px-3 py-2.5 text-[11px] font-black uppercase tracking-widest text-gray-400 hover:text-white hover:bg-purple-600/10 rounded-xl transition-all group/item"
                        >
                            <div className="flex items-center gap-3">
                                <div className="w-7 h-7 rounded-lg bg-white/5 flex items-center justify-center group-hover/item:bg-purple-500/20 group-hover/item:text-purple-400 transition-colors">
                                    <Settings size={14} />
                                </div>
                                {language === 'zh' ? '系统设置' : 'SETTINGS'}
                            </div>
                            <ChevronRight size={12} className="opacity-0 group-hover/item:opacity-100 -translate-x-2 group-hover/item:translate-x-0 transition-all" />
                        </button>
                    </div>
                    
                    <div className="h-px bg-white/5 my-2 mx-4"></div>
                    
                    <div className="px-2">
                        <button className="w-full flex items-center gap-3 px-3 py-2.5 text-[11px] font-black uppercase tracking-widest text-red-400 hover:text-red-300 hover:bg-red-500/10 rounded-xl transition-all group/item">
                            <div className="w-7 h-7 rounded-lg bg-red-500/10 flex items-center justify-center group-hover/item:bg-red-500/20 transition-colors">
                                <LogOut size={14} />
                            </div>
                            {t.userMenu.signout}
                        </button>
                    </div>
                </div>
            )}
        </div>
      </div>
    </header>
  );
};
