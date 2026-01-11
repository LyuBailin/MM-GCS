"use client";

"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { notFound } from "next/navigation";
import { Header } from "@/components/Header";
import { ChevronLeft, Download, FileText, Microscope, Cpu, AlertCircle, Activity } from "lucide-react";
import { useSettings } from "@/contexts/SettingsContext";
import { Patient, ConceptState } from "@/types";
import {
  reportData,
  getStatusLabel,
  stageBadgeClass,
  statusDotClass
} from "@/app/reports/report-data";
import { calculateDiagnosis, generateSummaryPoints } from "@/lib/diagnosis";

interface ReportDetailPageProps {
  params: Promise<{
    reportId: string;
  }>;
}

export default function ReportDetailPage({ params }: ReportDetailPageProps) {
  const { reportId } = React.use(params);
  const { language, dataset } = useSettings();
  const [patient, setPatient] = useState<Patient | null>(null);
  const [loading, setLoading] = useState(true);

  const report = reportData.find(item => item.id === reportId);
  
  useEffect(() => {
    if (report) {
      setLoading(true);
      fetch(`/api/patients?dataset=${dataset}`)
        .then(res => res.json())
        .then(data => {
          if (Array.isArray(data)) {
            const p = data.find(p => p.id_short === report.patient || p.patient_id === report.patient);
            if (p) setPatient(p);
          }
        })
        .finally(() => setLoading(false));
    }
  }, [report, dataset]);

  if (!report) {
    notFound();
  }

  // Generate mock concept state for demonstration if patient exists
  const conceptState: ConceptState = {
    c1: patient?.clinical?.biomarkers?.cea_positive ? 75 : 25, // Ki-67 proxy
    c2: patient?.clinical?.biomarkers?.cea ?? 5, // CPS proxy
    c3: 40, // PD-1
    c4: 30, // FoxP3
    c5: 20,
    c6: 45,
    c7: 35,
    vascularInvasion: patient?.clinical?.pathology?.pT === "4" ? 1 : 0,
    neuralInvasion: 0,
    differentiation: patient?.clinical?.pathology?.differentiation?.includes("低") ? 4 : 2,
    lauren: 1
  };

  const diagnosis = calculateDiagnosis(conceptState, patient, language as 'zh' | 'en');
  const summaryPoints = generateSummaryPoints(conceptState, diagnosis, patient, language as 'zh' | 'en');

  const structuredSections = [
    {
      label: language === "zh" ? "AI 影像发现" : "AI Imaging Findings",
      icon: <Cpu size={14} className="text-blue-400" />,
      value: language === "zh"
        ? `基于深度学习模型分析，胃壁层次结构${diagnosis.flags.isT4 ? '受损严重，突破浆膜层' : '显示受压，未见明显穿透'}。`
        : `Deep learning analysis shows gastric wall layers ${diagnosis.flags.isT4 ? 'severely compromised, breaching serosa' : 'compressed but intact'}.`
    },
    {
      label: language === "zh" ? "术后病理金标准" : "Gold Standard Pathology",
      icon: <Microscope size={14} className="text-emerald-400" />,
      value: patient?.clinical?.pathology 
        ? (language === "zh" 
            ? `病理分级：pT${patient.clinical.pathology.pT}N${patient.clinical.pathology.pN}。分化程度：${patient.clinical.pathology.differentiation}。`
            : `Stage: pT${patient.clinical.pathology.pT}N${patient.clinical.pathology.pN}. Differentiation: ${patient.clinical.pathology.differentiation}.`)
        : (language === "zh" ? "暂无术后病理数据录入。" : "No post-op pathology data recorded.")
    },
    {
      label: language === "zh" ? "临床决策建议" : "Clinical Action Plan",
      icon: <AlertCircle size={14} className="text-amber-400" />,
      value: diagnosis.reasoning.clinicalSuggestions[0] || "Standard monitoring protocol."
    }
  ];

  return (
    <main className="flex h-screen w-screen flex-col bg-[#050507] text-gray-200 overflow-hidden relative">
      {/* Background Glow */}
      <div className="absolute top-0 left-0 w-full h-full pointer-events-none overflow-hidden z-0">
        <div className="absolute top-[-10%] right-[-10%] w-[40%] h-[40%] bg-blue-600/5 blur-[120px] rounded-full"></div>
      </div>

      <div className="h-16 shrink-0 border-b border-white/10 z-50 bg-[#08090a]/80 backdrop-blur-md">
        <Header />
      </div>

      <div className="flex-1 overflow-y-auto p-8 custom-scrollbar relative z-10">
        <div className="max-w-5xl mx-auto space-y-6 animate-in fade-in slide-in-from-bottom-4 duration-700">
          <Link
            href="/reports"
            className="inline-flex items-center gap-2 text-[10px] font-black uppercase tracking-widest text-blue-400 hover:text-blue-300 transition-all group"
          >
            <ChevronLeft size={14} className="group-hover:-translate-x-1 transition-transform" />
            {language === "zh" ? "返回报告列表" : "BACK TO REPORTS"}
          </Link>

          <div className="bg-[#0d0d0f]/80 backdrop-blur-2xl border border-white/10 rounded-3xl p-8 shadow-2xl space-y-8 relative overflow-hidden">
            <div className="absolute top-0 left-0 w-full h-1 bg-gradient-to-r from-blue-600 to-emerald-600"></div>

            <div className="flex items-start justify-between">
              <div className="flex items-center gap-6">
                 <div className="w-16 h-16 rounded-2xl bg-white/5 border border-white/10 flex items-center justify-center text-blue-500 shadow-inner">
                    <FileText size={32} />
                 </div>
                 <div>
                    <div className="flex items-center gap-3 mb-1">
                       <span className="text-[10px] font-black text-blue-500 uppercase tracking-[0.2em]">{language === "zh" ? "数字化诊断报告" : "DIGITAL DIAGNOSIS REPORT"}</span>
                       <span className="px-2 py-0.5 rounded-sm bg-blue-500/10 text-blue-400 text-[8px] font-black border border-blue-500/20 uppercase">V4.2 Stable</span>
                    </div>
                    <div className="text-4xl font-black text-white font-mono tracking-tighter">{report.id}</div>
                    <div className="flex items-center gap-4 mt-2">
                       <span className="text-xs font-bold text-gray-500 uppercase">{report.patient}</span>
                       <div className="w-1 h-1 rounded-full bg-white/10"></div>
                       <span className="text-xs font-bold text-gray-500 uppercase font-mono tracking-tight">{report.date}</span>
                    </div>
                 </div>
              </div>
              <button className="px-5 py-2.5 rounded-xl bg-white/5 border border-white/10 text-[10px] font-black uppercase tracking-widest text-gray-300 flex items-center gap-3 hover:bg-blue-600 hover:border-blue-500 hover:text-white transition-all shadow-lg group">
                <Download size={16} className="group-hover:translate-y-0.5 transition-transform" />
                {language === "zh" ? "导出科研 PDF" : "EXPORT RESEARCH PDF"}
              </button>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
              <div className="bg-white/[0.02] border border-white/5 rounded-2xl p-6 relative overflow-hidden group">
                <div className="absolute -right-4 -bottom-4 opacity-5 group-hover:scale-110 transition-transform duration-700">
                   <Cpu size={80} className="text-emerald-500" />
                </div>
                <div className="text-[10px] font-black text-gray-500 uppercase tracking-widest mb-3">{language === "zh" ? "AI 预测分期" : "AI STAGE PREDICT"}</div>
                <div className="text-5xl font-black text-emerald-400 font-mono tracking-tighter mb-2">c{diagnosis.tStage}</div>
                <div className="flex items-center gap-2">
                  <span className={`w-2 h-2 rounded-full ${statusDotClass(report.status)} shadow-[0_0_8px_currentColor]`}></span>
                  <span className="text-[10px] font-black uppercase text-gray-400">{getStatusLabel(report.status, language as any)}</span>
                </div>
              </div>

              <div className="bg-white/[0.02] border border-white/5 rounded-2xl p-6 relative overflow-hidden group">
                <div className="absolute -right-4 -bottom-4 opacity-5 group-hover:scale-110 transition-transform duration-700">
                   <Activity size={80} className="text-blue-500" />
                </div>
                <div className="text-[10px] font-black text-gray-500 uppercase tracking-widest mb-3">{language === "zh" ? "综合置信度" : "AI CONFIDENCE"}</div>
                <div className="text-5xl font-black text-blue-400 font-mono tracking-tighter mb-2">{diagnosis.confidence.overall}%</div>
                <div className="text-[10px] font-bold text-gray-500 uppercase tracking-widest">{language === "zh" ? "基于多维特征融合" : "MULTI-FEATURE FUSION"}</div>
              </div>

              <div className="bg-white/[0.02] border border-white/5 rounded-2xl p-6 relative overflow-hidden group">
                <div className="absolute -right-4 -bottom-4 opacity-5 group-hover:scale-110 transition-transform duration-700">
                   <AlertCircle size={80} className="text-amber-500" />
                </div>
                <div className="text-[10px] font-black text-gray-500 uppercase tracking-widest mb-3">{language === "zh" ? "转移风险提示" : "NODAL RISK"}</div>
                <div className={`text-2xl font-black font-mono mt-4 flex items-center gap-3 ${diagnosis.flags.hasMetastasis ? 'text-amber-400' : 'text-emerald-400'}`}>
                   {diagnosis.nStage}
                   <span className="text-[10px] px-2 py-0.5 rounded bg-white/5 border border-white/10">
                      {diagnosis.flags.hasMetastasis ? (language === 'zh' ? '高度可疑' : 'SUSPICIOUS') : (language === 'zh' ? '暂未发现' : 'NEGATIVE')}
                   </span>
                </div>
              </div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
              {structuredSections.map(section => (
                <div key={section.label} className="bg-[#0d0d0f] border border-white/5 rounded-2xl p-5 hover:border-white/20 transition-all flex flex-col gap-3">
                  <div className="flex items-center gap-2">
                     <div className="w-6 h-6 rounded-lg bg-white/5 flex items-center justify-center">
                        {section.icon}
                     </div>
                     <span className="text-[10px] font-black uppercase tracking-widest text-gray-500">{section.label}</span>
                  </div>
                  <p className="text-xs text-gray-300 leading-relaxed font-medium">{section.value}</p>
                </div>
              ))}
            </div>

            <div className="bg-blue-600/5 border border-blue-500/20 rounded-3xl p-6 relative overflow-hidden">
              <div className="absolute top-0 right-0 p-4 opacity-10">
                 <Cpu size={120} className="text-blue-500" />
              </div>
              <div className="flex items-center gap-2 mb-5">
                 <div className="w-1.5 h-4 bg-blue-500 rounded-full"></div>
                 <span className="text-[10px] font-black uppercase tracking-[0.2em] text-blue-400">Smart Narrative Summary</span>
              </div>
              <ul className="space-y-4">
                {summaryPoints.map((item, index) => (
                  <li key={index} className="flex gap-4 items-start group">
                    <div className="w-5 h-5 rounded-full bg-blue-500/10 border border-blue-500/20 flex items-center justify-center shrink-0 mt-0.5 group-hover:bg-blue-500 group-hover:text-white transition-all">
                       <span className="text-[10px] font-black font-mono">{index + 1}</span>
                    </div>
                    <span className="text-sm text-gray-200 leading-relaxed font-medium">{item}</span>
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </div>
      </div>
    </main>
  );
}

