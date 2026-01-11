"use client";

import { useSettings } from '@/contexts/SettingsContext';
import { Patient } from '@/types';
import { ChevronDown, ChevronRight, Database, FileImage, Folder, Search } from 'lucide-react';
import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import toast from 'react-hot-toast';
import { AdvancedFilters } from './AdvancedFilters';
import { PatientListGroupSkeleton } from './Skeleton';

// 从文件名解析 “扫描批次/月份桶” (1M..7M, 4MC 等)
// 注意：这里的 “M” 是数据批次/月份桶，不是 T 分期！
const parseScanBucketFromId = (id: string): string | null => {
  // 2025 常见格式: Surgery_7M_1516578 (2).jpg / Chemo_1MC_1410481 (1).jpg
  const match = id.match(/_(\d)M(C)?_/i);
  if (match) {
    return match[2] ? `${match[1]}MC` : `${match[1]}M`;
  }
  return null;
};

// 从临床数据里解析 T 分期（仅允许 T1-T4），否则返回 null
const parseTStageFromClinical = (p?: Patient | null): string | null => {
  const raw = p?.clinical?.pathology?.pT;
  if (!raw) return null;
  // raw 可能是 "4a", "3", "2", "1a" 等
  const m = raw.toString().match(/^(\d)/);
  if (!m) return null;
  const n = Number(m[1]);
  if (n >= 1 && n <= 4) return `T${n}`;
  return null;
};

// 获取 T 分期的风险等级颜色
const getTStageColor = (tStage: string | null) => {
  if (!tStage) return { bg: 'bg-gray-500/20', text: 'text-gray-400', border: 'border-gray-500/30' };
  if (tStage === 'T4') return { bg: 'bg-red-500/20', text: 'text-red-400', border: 'border-red-500/30' };
  if (tStage === 'T3') return { bg: 'bg-amber-500/20', text: 'text-amber-400', border: 'border-amber-500/30' };
  if (tStage === 'T2') return { bg: 'bg-yellow-500/20', text: 'text-yellow-400', border: 'border-yellow-500/30' };
  if (tStage === 'T1') return { bg: 'bg-emerald-500/20', text: 'text-emerald-400', border: 'border-emerald-500/30' };
  // 其它一律当作未知，避免出现 T7 这种不可能的标签
  return { bg: 'bg-gray-500/20', text: 'text-gray-400', border: 'border-gray-500/30' };
};

interface PatientListProps {
  onSelect: (patient: Patient) => void;
  onCompare?: (patients: Patient[]) => void;
  selectedId: string | null;
  onPatientsLoaded?: (patients: Patient[]) => void;
}

// Helper type for grouped patients
interface PatientGroup {
  baseId: string; // e.g., 1MC_1424711
  groupType: string; // Chemo/Surgery
  items: Patient[];
}

export const PatientList: React.FC<PatientListProps> = ({ onSelect, onCompare, selectedId, onPatientsLoaded }) => {
  const { dataset, cohortYear, t, language } = useSettings();
  const [patients, setPatients] = useState<Patient[]>([]);
  const [filteredPatients, setFilteredPatients] = useState<Patient[]>([]);
  const [loading, setLoading] = useState(true);
  const [searchTerm, setSearchTerm] = useState('');
  const [expandedGroups, setExpandedGroups] = useState<Set<string>>(new Set());
  const [displayLimit, setDisplayLimit] = useState(50);
  const [filtersOpen, setFiltersOpen] = useState(false);
  const [selectedForCompare, setSelectedForCompare] = useState<Set<string>>(new Set());
  const scrollContainerRef = useRef<HTMLDivElement>(null);
  const isLoadingMore = useRef(false);

  const toggleCompare = (e: React.MouseEvent, id: string) => {
    e.stopPropagation();
    setSelectedForCompare(prev => {
      const newSet = new Set(prev);
      if (newSet.has(id)) {
        newSet.delete(id);
      } else {
        if (newSet.size >= 2) {
          toast.error(language === 'zh' ? '最多只能对比两个病例' : 'Select at most 2 cases for comparison');
          return prev;
        }
        newSet.add(id);
      }
      return newSet;
    });
  };

  useEffect(() => {
    if (selectedForCompare.size === 2 && onCompare) {
      const compareList = patients.filter(p => selectedForCompare.has(p.id));
      onCompare(compareList);
    } else if (onCompare) {
      onCompare([]);
    }
  }, [selectedForCompare, onCompare, patients]);

  useEffect(() => {
    let isMounted = true;

    const safeFetchPatients = async (treatment: 'surgery' | 'nac'): Promise<Patient[]> => {
      try {
        const response = await fetch(`/api/patients?dataset=${dataset}&cohort=${cohortYear}&treatment=${treatment}`);
        if (!response.ok) {
          console.warn(`Fetch ${treatment} patients failed (${response.status})`);
          return [];
        }
        const data = await response.json();
        if (!Array.isArray(data)) {
          console.warn(`Unexpected ${treatment} payload`, data);
          return [];
        }
        return data;
      } catch (error) {
        console.error(`Failed to load ${treatment} data`, error);
        toast.error(`Failed to load ${treatment} patient data`);
        return [];
      }
    };

    const loadPatients = async () => {
      setLoading(true);
      setDisplayLimit(50);

      const [surgeryData, nacData] = await Promise.all([
        safeFetchPatients('surgery'),
        safeFetchPatients('nac')
      ]);

      if (!isMounted) return;

      // Merge both datasets (nacData might be empty for years without NAC)
      const allData = [...surgeryData, ...nacData];
      const seen = new Set<string>();
      const merged = allData.filter(p => {
        if (seen.has(p.id)) {
          console.warn(`Duplicate patient ID found: ${p.id}, skipping duplicate`);
          return false;
        }
        seen.add(p.id);
        return true;
      });

      setPatients(merged);
      setFilteredPatients(merged);
      setLoading(false);
      onPatientsLoaded?.(merged);

      // Auto-expand the group of the selected patient if exists
      if (selectedId) {
          const p = merged.find((x: Patient) => x.id === selectedId);
          if (p) {
              const patientId = p.patient_id || p.id_short.split('(')[0].trim();
              const isNAC = p.group === 'NAC' || p.id.startsWith('NAC_');
              const treatmentType = isNAC ? 'NAC' : 'Surgery';
              const groupKey = `${patientId}_${treatmentType}`;
              setExpandedGroups(new Set([groupKey]));
          }
      } else if (merged.length > 0) {
          onSelect(merged[0]);
          const patientId = merged[0].patient_id || merged[0].id_short.split('(')[0].trim();
          const isNAC = merged[0].group === 'NAC' || merged[0].id.startsWith('NAC_');
          const treatmentType = isNAC ? 'NAC' : 'Surgery';
          const groupKey = `${patientId}_${treatmentType}`;
          setExpandedGroups(new Set([groupKey]));
      }
    };

    loadPatients().catch(error => {
      console.error('Failed to load patients', error);
      if (isMounted) {
        setLoading(false);
        toast.error('Failed to load patient list. Please refresh the page.');
      }
    });

    return () => {
      isMounted = false;
    };
  }, [dataset, cohortYear, onSelect, selectedId]); // Removed treatmentType dependency

  // Grouping Logic - Group by patient_id and treatment type
  // Use filteredPatients instead of patients for grouping
  const groupedPatients = useMemo(() => {
    const groups: Record<string, PatientGroup> = {};
    
    filteredPatients.forEach(p => {
        // Use patient_id for grouping (this is the actual patient ID from Excel)
        // For 2019: patient_id is extracted from filename (e.g., "127" from "1-127-3")
        // For 2025: patient_id is the numeric ID (e.g., "1424711")
        const patientId = p.patient_id || p.id_short.split('(')[0].trim();
        
        // Determine treatment type: NAC files start with "NAC_", Surgery files start with "Surgery_"
        const isNAC = p.group === 'NAC' || p.id.startsWith('NAC_');
        const treatmentType = isNAC ? 'NAC' : 'Surgery';
        
        // Create a unique key: patientId + treatmentType (so same patient can have both Surgery and NAC)
        const baseId = `${patientId}_${treatmentType}`;
        
        if (!groups[baseId]) {
            groups[baseId] = {
                baseId: patientId, // Display patient ID (without treatment suffix)
                groupType: treatmentType, // 'NAC' or 'Surgery'
                items: []
            };
        }
        groups[baseId].items.push(p);
    });

    // Sort groups: first by clinical data presence (any item in group has clinical), then by patient_id, then by treatment type
    const sortedGroups = Object.values(groups).sort((a, b) => {
        // 1. Clinical data presence
        const hasClinicalA = a.items.some(i => i.clinical);
        const hasClinicalB = b.items.some(i => i.clinical);

        if (hasClinicalA && !hasClinicalB) return -1;
        if (!hasClinicalA && hasClinicalB) return 1;

        // Extract patient ID from baseId (remove treatment suffix if exists)
        const aPatientId = a.baseId.split('_')[0];
        const bPatientId = b.baseId.split('_')[0];
        
        // Use natural sort for alphanumeric IDs
        return aPatientId.localeCompare(bPatientId, undefined, { numeric: true, sensitivity: 'base' });
    });

    // Filter groups based on search
    const term = searchTerm.toLowerCase();
    const result = sortedGroups.filter(g => 
        g.baseId.toLowerCase().includes(term) || 
        g.items.some(i => i.id.toLowerCase().includes(term) || i.patient_id?.toLowerCase().includes(term))
    );

    return result;
  }, [filteredPatients, searchTerm]);

  const visibleGroups = groupedPatients.slice(0, displayLimit);

  const toggleGroup = useCallback((groupKey: string) => {
    setExpandedGroups(prev => {
      const newSet = new Set(prev);
      if (newSet.has(groupKey)) {
        newSet.delete(groupKey);
      } else {
        newSet.add(groupKey);
      }
      return newSet;
    });
  }, []);

  // 滚动到底部自动加载更多
  const handleScroll = useCallback((e: React.UIEvent<HTMLDivElement>) => {
    const target = e.currentTarget;
    const scrollBottom = target.scrollHeight - target.scrollTop - target.clientHeight;
    
    // 当距离底部小于 100px 时，自动加载更多
    if (scrollBottom < 100 && !isLoadingMore.current && displayLimit < groupedPatients.length) {
      isLoadingMore.current = true;
      setDisplayLimit(prev => {
        const newLimit = prev + 50;
        setTimeout(() => {
          isLoadingMore.current = false;
        }, 500);
        return newLimit;
      });
    }
  }, [displayLimit, groupedPatients.length]);

  return (
    <div className="flex flex-col h-full w-full bg-[#0b0b0d]">
      {/* Sidebar Header */}
      <div className="h-11 shrink-0 border-b border-white/5 flex items-center justify-between px-3 bg-[#0b0b0d]">
        <span className="flex items-center gap-2 text-xs font-bold text-gray-300 uppercase tracking-widest">
          <Database size={14} className="text-blue-500" /> 
          {t.cohort.title}
        </span>
        <span className="text-[10px] font-mono text-gray-500 bg-white/5 px-2 py-0.5 rounded">
          {groupedPatients.length}
        </span>
      </div>

      {/* Search */}
      <div className="p-3 border-b border-white/5 bg-[#0b0b0d]">
        <div className="relative group">
          <Search className="absolute left-3 top-1/2 -translate-y-1/2 text-gray-600 group-focus-within:text-blue-500 transition-colors" size={14} />
          <input 
            type="text" 
            placeholder={t.cohort.search} 
            className="w-full bg-[#18181b] border border-border-col text-gray-200 text-sm rounded-lg pl-9 pr-3 py-2 focus:outline-none focus:border-blue-500/50 focus:bg-[#202024] transition-all placeholder:text-gray-600 font-mono"
            value={searchTerm}
            onChange={e => setSearchTerm(e.target.value)}
          />
        </div>
      </div>

      {/* Advanced Filters */}
      <AdvancedFilters
        patients={patients}
        onFilterChange={setFilteredPatients}
        isOpen={filtersOpen}
        onToggle={() => setFiltersOpen(!filtersOpen)}
      />

      {/* Grouped List */}
      <div 
        ref={scrollContainerRef}
        className="flex-1 overflow-y-auto min-h-0 scrollbar-none pb-4"
        onScroll={handleScroll}
      >
        <style jsx>{`
          div::-webkit-scrollbar { display: none; }
        `}</style>
        {loading ? (
          <div className="divide-y divide-white/5">
            {[...Array(5)].map((_, i) => (
              <PatientListGroupSkeleton key={i} />
            ))}
          </div>
        ) : (
          <div className="divide-y divide-white/5">
            {visibleGroups.map(group => {
              // Create unique key for this group (patientId + treatmentType)
              const groupKey = `${group.baseId}_${group.groupType}`;
              const isExpanded = expandedGroups.has(groupKey);
              const isGroupSelected = group.items.some(i => i.id === selectedId);
              
              // 获取该组的主要 T 分期：优先从临床数据（pT）解析；否则不显示 T 标签
              const firstItem = group.items.find(x => x.clinical) || group.items[0];
              const groupTStage = parseTStageFromClinical(firstItem);
              const groupStageColors = getTStageColor(groupTStage);
              
              // 模拟差异预警：如果 pT 与 AI 预测不一致 (这里由于是前端展示，我们简单模拟逻辑)
              // 实际生产中应从后端或预计算好的字段获取
              const hasDiscrepancy = firstItem.clinical && firstItem.clinical.pathology.pT === "4"; // 仅为示例演示
              
              return (
                <div key={groupKey} className="bg-transparent">
                  {/* Group Header */}
                  <div 
                    onClick={() => toggleGroup(groupKey)}
                    className={`
                        flex items-center justify-between px-3 py-2 cursor-pointer select-none transition-all duration-300
                        ${isGroupSelected ? 'bg-blue-500/10 shadow-[inset_0_0_20px_rgba(59,130,246,0.05)]' : 'hover:bg-white/[0.02]'}
                    `}
                  >
                    <div className="flex items-center gap-2 overflow-hidden">
                        {isExpanded ? <ChevronDown size={12} className="text-gray-600" /> : <ChevronRight size={12} className="text-gray-600" />}
                        <div className={`p-1 rounded-md ${isGroupSelected ? 'bg-blue-500/20' : 'bg-white/5'} relative`}>
                            <Folder size={12} className={isGroupSelected ? "text-blue-400" : "text-gray-500"} />
                            {hasDiscrepancy && <div className="absolute -top-0.5 -right-0.5 w-2 h-2 bg-amber-500 rounded-full border border-black animate-pulse"></div>}
                        </div>
                        <span className={`text-[11px] font-mono tracking-tighter truncate ${isGroupSelected ? 'text-gray-100 font-bold' : 'text-gray-500'}`}>
                            {cohortYear === '2019' ? `P-${group.baseId}` : group.baseId}
                        </span>
                    </div>
                    <div className="flex items-center gap-1">
                        {groupTStage && (
                          <span className={`text-[8px] font-black px-1 rounded-sm border ${groupStageColors.bg} ${groupStageColors.text} ${groupStageColors.border}`}>
                            {groupTStage}
                          </span>
                        )}
                        <span className={`
                            text-[8px] font-black px-1 py-0.5 rounded-sm uppercase tracking-tighter
                            ${group.groupType === 'NAC' ? 'text-pink-500 bg-pink-500/10' : 'text-blue-500 bg-blue-500/10'}
                        `}>
                            {group.groupType === 'NAC' ? 'NAC' : 'SURG'}
                        </span>
                    </div>
                  </div>

                  {/* Group Items (Images) */}
                  {isExpanded && (
                    <div className="bg-black/40 border-y border-white/[0.02]">
                        {group.items.map((p, index) => {
                            const isSelected = selectedId === p.id;
                            const uniqueKey = `${groupKey}_${index}_${p.id}`;
                            
                            return (
                                <div 
                                    key={uniqueKey}
                                    onClick={() => onSelect(p)}
                                    className={`
                                        flex items-center gap-2.5 pl-8 pr-3 py-1.5 cursor-pointer transition-all relative group/item
                                        ${isSelected 
                                            ? 'text-blue-400 font-bold bg-blue-500/[0.03]' 
                                            : 'text-gray-600 hover:text-gray-400 hover:bg-white/[0.01]'}
                                    `}
                                >
                                    {isSelected && <div className="absolute left-0 top-0 w-0.5 h-full bg-blue-500 shadow-[0_0_8px_#3b82f6]"></div>}
                                    
                                    {/* Compare Checkbox */}
                                    <div 
                                      onClick={(e) => toggleCompare(e, p.id)}
                                      className={`
                                        shrink-0 w-3 h-3 rounded border transition-all flex items-center justify-center
                                        ${selectedForCompare.has(p.id) 
                                          ? 'bg-blue-600 border-blue-500 shadow-[0_0_8px_rgba(59,130,246,0.5)]' 
                                          : 'border-white/10 bg-white/5 opacity-0 group-hover/item:opacity-100'}
                                      `}
                                    >
                                      {selectedForCompare.has(p.id) && <div className="w-1.5 h-1.5 bg-white rounded-full"></div>}
                                    </div>

                                    <FileImage size={10} className={`shrink-0 ${isSelected ? 'text-blue-500' : 'opacity-40'}`} />
                                    <span className="text-[10px] font-mono truncate tracking-tighter">
                                        {p.id_short}
                                    </span>
                                    {isSelected && <div className="ml-auto w-1 h-1 rounded-full bg-blue-500 animate-pulse"></div>}
                                </div>
                            )
                        })}
                    </div>
                  )}
                </div>
              );
            })}
            
            {/* Load More Trigger - 显示剩余数量，但自动加载 */}
            {groupedPatients.length > displayLimit && (
                <div className="w-full py-3 text-center">
                    <span className="text-[9px] text-gray-600 font-mono">
                        {groupedPatients.length - displayLimit} more available (scroll to load)
                    </span>
                </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
