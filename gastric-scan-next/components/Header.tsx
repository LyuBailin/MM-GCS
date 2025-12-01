"use client";

import React, { useState, useRef, useEffect } from 'react';
import { useSettings } from '@/contexts/SettingsContext';
import { Activity, ChevronRight, Building2, Globe, User, Settings, LogOut, FileText, BarChart2 } from 'lucide-react';
import { useRouter } from 'next/navigation';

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
    <header className="h-full w-full flex items-center justify-between px-5 bg-[#08090a] border-b border-white/10 shadow-md z-50 relative">
      <div className="flex items-center gap-6">
        {/* Logo Block */}
        <div 
            className="flex items-center gap-3.5 group cursor-pointer select-none"
            onClick={() => router.push('/')}
        >
          <div className="relative w-12 h-12 rounded-xl overflow-hidden border border-white/10 shadow-lg group-hover:border-white/20 transition-all duration-500">
            <img 
              src="/image.png" 
              alt="Union Hospital Logo" 
              className="w-full h-full object-contain bg-white/5 p-1.5"
            />
          </div>
          <div className="flex flex-col justify-center gap-0.5">
            <h1 className="font-bold text-base tracking-tight text-gray-100 leading-none">
              {t.title}
            </h1>
            <div className="flex items-center gap-2">
              <span className="text-[10px] font-bold text-blue-400 uppercase tracking-widest flex items-center gap-1.5">
                {t.hospital}
              </span>
              <span className="w-0.5 h-0.5 bg-gray-600 rounded-full"></span>
              <span className="text-[10px] font-medium text-gray-500 tracking-wide">{t.subtitle}</span>
            </div>
          </div>
        </div>

        <div className="h-8 w-px bg-white/5 hidden md:block"></div>

        {/* Controls: Language, Cohort & Dataset */}
        <div className="hidden lg:flex items-center gap-4">
            {/* Language Switcher */}
            <button 
                onClick={() => setLanguage(language === 'en' ? 'zh' : 'en')}
                className="flex items-center gap-2 text-xs font-mono text-gray-400 hover:text-gray-200 transition-colors bg-[#111] px-3 py-1.5 rounded-lg border border-white/5 hover:border-white/10"
            >
                <Globe size={12} />
                {language === 'en' ? 'EN' : '中文'}
            </button>

            {/* Cohort Year Switcher */}
            <div className="flex items-center gap-1 bg-[#111] p-1 rounded-lg border border-white/5">
                <button 
                    onClick={() => setCohortYear('2025')}
                    className={`px-3 py-1 text-xs font-bold rounded-md transition-colors ${cohortYear === '2025' ? 'bg-emerald-600 text-white' : 'text-gray-500 hover:text-gray-300'}`}
                >
                    2025
                </button>
                <button 
                    onClick={() => setCohortYear('2024')}
                    className={`px-3 py-1 text-xs font-bold rounded-md transition-colors ${cohortYear === '2024' ? 'bg-cyan-600 text-white' : 'text-gray-500 hover:text-gray-300'}`}
                >
                    2024
                </button>
                <button 
                    onClick={() => setCohortYear('2019')}
                    className={`px-3 py-1 text-xs font-bold rounded-md transition-colors ${cohortYear === '2019' ? 'bg-purple-600 text-white' : 'text-gray-500 hover:text-gray-300'}`}
                >
                    2019
                </button>
            </div>

            {/* Dataset Switcher */}
            <div className="flex items-center gap-1 bg-[#111] p-1 rounded-lg border border-white/5">
                <button 
                    onClick={() => setDataset('original')}
                    className={`px-3 py-1 text-xs font-bold rounded-md transition-colors ${dataset === 'original' ? 'bg-blue-600 text-white' : 'text-gray-500 hover:text-gray-300'}`}
                >
                    ORIGINAL
                </button>
                <button 
                    onClick={() => setDataset('cropped')}
                    className={`px-3 py-1 text-xs font-bold rounded-md transition-colors ${dataset === 'cropped' ? 'bg-amber-600 text-white' : 'text-gray-500 hover:text-gray-300'}`}
                >
                    CROPPED
                </button>
            </div>
        </div>
      </div>

      {/* Right Status & User Menu */}
      <div className="flex items-center gap-6 text-xs font-mono text-gray-500">
        {/* Statistics Button */}
        {onShowStatistics && (
          <button
            onClick={onShowStatistics}
            className="flex items-center gap-2 bg-[#111] px-3 py-1.5 rounded-lg border border-white/5 hover:border-purple-500/50 hover:bg-purple-500/10 transition-colors text-purple-400 hover:text-purple-300"
            title={language === 'zh' ? '查看统计' : 'View Statistics'}
          >
            <BarChart2 size={14} />
            <span className="text-xs font-semibold">{language === 'zh' ? '统计' : 'Stats'}</span>
          </button>
        )}
        
        <div className="hidden md:flex items-center gap-2 bg-[#111] px-3 py-1.5 rounded-lg border border-white/5 shadow-inner">
            <div className="relative flex h-2 w-2">
              <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75"></span>
              <span className="relative inline-flex rounded-full h-2 w-2 bg-emerald-500"></span>
            </div>
            <span className="text-emerald-400 font-semibold tracking-wider">{t.status.online}</span>
        </div>
        
        {/* User Avatar Menu */}
        <div className="relative" ref={menuRef}>
            <button 
                onClick={() => setShowUserMenu(!showUserMenu)}
                className="w-8 h-8 rounded-full bg-gradient-to-tr from-gray-800 to-gray-700 border border-white/10 flex items-center justify-center text-xs font-bold text-gray-300 shadow-lg hover:border-blue-500/50 transition-colors"
            >
              DR
            </button>

            {/* Dropdown Menu */}
            {showUserMenu && (
                <div className="absolute right-0 top-11 w-52 bg-[#111] border border-white/10 rounded-xl shadow-2xl py-1 flex flex-col z-50 backdrop-blur-xl">
                    <div className="px-4 py-3 border-b border-white/5">
                        <div className="text-sm font-bold text-white">{t.userMenu.name}</div>
                        <div className="text-xs text-gray-500">{t.userMenu.role}</div>
                    </div>
                    
                    <button 
                        onClick={() => handleNavigate('/profile')}
                        className="flex items-center gap-3 px-4 py-2.5 text-xs text-gray-400 hover:text-white hover:bg-white/5 transition-colors text-left"
                    >
                        <User size={14} /> {t.userMenu.profile}
                    </button>
                    <button 
                        onClick={() => handleNavigate('/reports')}
                        className="flex items-center gap-3 px-4 py-2.5 text-xs text-gray-400 hover:text-white hover:bg-white/5 transition-colors text-left"
                    >
                        <FileText size={14} /> {t.userMenu.reports}
                    </button>
                    
                    <div className="h-px bg-white/5 my-1"></div>
                    
                    <button className="flex items-center gap-3 px-4 py-2.5 text-xs text-red-400 hover:text-red-300 hover:bg-red-500/10 transition-colors text-left">
                        <LogOut size={14} /> {t.userMenu.signout}
                    </button>
                </div>
            )}
        </div>
      </div>
    </header>
  );
};
