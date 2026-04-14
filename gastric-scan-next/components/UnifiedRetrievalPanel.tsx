'use client';

import { API_RAG_URL, API_REPORT_URL } from '@/lib/api-config';
import {
  isCpsPositive,
  type PhysicsParams,
} from '@/lib/similarity';
import { ClinicalData, Patient, SimilarityBreakdown, UnifiedMatchResult, UnifiedRetrievalResponse } from '@/types';
import {
  AlertTriangle,
  Brain,
  ChevronDown,
  ChevronUp,
  FileText,
  Loader2,
  Microscope,
  ScanLine,
  Search,
  ThumbsDown,
  ThumbsUp,
  ToggleLeft,
  ToggleRight,
  X,
  Zap,
} from 'lucide-react';
import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { createPortal } from 'react-dom';
import { OptimizedImage } from './OptimizedImage';

// ============ Config ============

const UNIFIED_ENDPOINT = `${API_RAG_URL}/rag/unified-retrieve`;
const RAG_STATUS_ENDPOINT = `${API_RAG_URL}/rag/vector-db-status`;
const RAG_BUILD_ENDPOINT = `${API_RAG_URL}/rag/build-vector-db`;
const REPORT_ENDPOINT = `${API_REPORT_URL}/agent/generate-report`;
const DEFAULT_K = 5;

// ============ Props ============

interface UnifiedRetrievalPanelProps {
  patient: Patient;
  language: 'zh' | 'en';
  candidates: Patient[];
  layout?: 'full' | 'compact';
  diagnosis?: Record<string, unknown>;
  morphology?: Record<string, unknown>;
  clinicalData?: ClinicalData;
}

// ============ RAG Reasoning Display (from RAGRetrievalPanel) ============

function stripThinkBlocks(text: string): string {
  if (!text) return '';
  return text.replace(/נקוד[\s\S]*?<\/think>/g, '').trim();
}

function parseRAGReasoning(reasoning: string): { structured: Record<string, unknown> | null; text: string } {
  if (!reasoning?.trim()) return { structured: null, text: '' };
  const cleaned = stripThinkBlocks(reasoning);
  try {
    const jsonMatch = cleaned.match(/\{[\s\S]*\}/);
    if (jsonMatch) {
      const parsed = JSON.parse(jsonMatch[0]);
      if (parsed.recommended_t_stage || parsed.reasoning || parsed.confidence !== undefined) {
        return { structured: parsed, text: cleaned };
      }
    }
  } catch { /* JSON parse failed, use plain text */ }
  if (cleaned) return { structured: null, text: cleaned };
  return { structured: null, text: reasoning };
}

function RAGReasoningDisplay({ reasoning, recommendedStage, language }: { reasoning: string; recommendedStage?: string; language: 'zh' | 'en' }) {
  const { structured, text } = parseRAGReasoning(reasoning);

  // 从 recommendedStage 提取 TNM 分期（优先级更高）
  const extractStagesFromRecommendedStage = (stageString: string) => {
    const stages: Record<string, string> = {};
    
    // 正则表达式提取 T、N、M 分期
    const tMatch = stageString.match(/T\d[a-z]*/);
    const nMatch = stageString.match(/N\d[a-z]*/);
    const mMatch = stageString.match(/M\d[a-z]*/);
    
    if (tMatch) stages.recommended_t_stage = tMatch[0];
    if (nMatch) stages.recommended_n_stage = nMatch[0];
    if (mMatch) stages.recommended_m_stage = mMatch[0];
    
    return stages;
  };

  let displayData: Record<string, unknown> = {};
  
  // 首先尝试从 recommendedStage 提取
  if (recommendedStage) {
    displayData = extractStagesFromRecommendedStage(recommendedStage);
  }
  
  // 如果从 recommendedStage 提取失败，使用从 rag_reasoning 解析的结果
  if (structured) {
    const s = structured as Record<string, unknown>;
    // 只填充 displayData 中缺失的字段
    Object.keys(s).forEach(key => {
      if (!(key in displayData)) {
        displayData[key] = s[key];
      }
    });
  }

  if (!structured && Object.keys(displayData).length === 0) {
    if (!text?.trim()) {
      return (
        <div className="bg-yellow-900/30 border border-yellow-500/20 p-3 rounded-lg text-xs text-yellow-300">
          <p className="font-medium mb-1">{language === 'zh' ? 'RAG 推理未能生成有效内容' : 'RAG reasoning returned empty'}</p>
          <p className="text-yellow-400/70">{language === 'zh' ? '请检查 LLM 服务是否运行' : 'Check if LLM service is running'}</p>
        </div>
      );
    }
    return <p className="text-xs text-gray-300 whitespace-pre-wrap leading-relaxed">{text}</p>;
  }

  return (
    <div className="space-y-3">
      {!!displayData.recommended_t_stage && (
        <div className="bg-amber-900/20 border border-amber-500/20 p-3 rounded-lg">
          <div className="text-[10px] font-bold text-gray-400 mb-1.5 uppercase">{language === 'zh' ? '推荐分期' : 'Recommended Stage'}</div>
          <div className="grid grid-cols-4 gap-2 text-center">
            {['recommended_t_stage', 'recommended_n_stage', 'recommended_m_stage', 'recommended_p_stage'].map(key => (
              <div key={key}>
                <div className="text-sm font-bold text-amber-400">{String(displayData[key] || '—')}</div>
                <div className="text-[8px] text-gray-500">{key.split('_')[1]?.toUpperCase()}</div>
              </div>
            ))}
          </div>
        </div>
      )}
      {displayData.confidence !== undefined && (
        <div className="flex items-center gap-2">
          <span className="text-[10px] text-gray-500">{language === 'zh' ? '置信度' : 'Confidence'}</span>
          <div className="flex-1 h-1.5 bg-white/5 rounded-full overflow-hidden">
            <div className="h-full bg-blue-500 rounded-full" style={{ width: `${Math.round(Number(displayData.confidence) * 100)}%` }} />
          </div>
          <span className="text-xs font-bold text-blue-400">{Math.round(Number(displayData.confidence) * 100)}%</span>
        </div>
      )}
      {!!displayData.reasoning && (
        <div className="text-xs text-gray-400 leading-relaxed">{String(displayData.reasoning)}</div>
      )}
      {Array.isArray(displayData.unique_features) && (displayData.unique_features as unknown[]).length > 0 && (
        <div className="flex flex-wrap gap-1.5">
          {(displayData.unique_features as string[]).map((f, i) => (
            <span key={i} className="text-[10px] px-2 py-0.5 bg-purple-500/10 border border-purple-500/20 text-purple-300 rounded">{f}</span>
          ))}
        </div>
      )}
      {Array.isArray(displayData.uncertainty_flags) && (displayData.uncertainty_flags as unknown[]).length > 0 && (
        <div className="space-y-1">
          {(displayData.uncertainty_flags as string[]).map((f, i) => (
            <div key={i} className="flex items-start gap-1 text-[10px] text-red-400">
              <AlertTriangle size={10} className="mt-0.5 flex-shrink-0" /> {f}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

// ============ Case Detail Modal (from RAGRetrievalPanel, adapted for dark theme) ============

function CaseDetailModal({
  match,
  currentPhysics,
  isOpen,
  onClose,
  language,
}: {
  match: UnifiedMatchResult | null;
  currentPhysics: PhysicsParams | null;
  isOpen: boolean;
  onClose: () => void;
  language: 'zh' | 'en';
}) {
  const [patientData, setPatientData] = useState<Record<string, unknown> | null>(null);
  const [loading, setLoading] = useState(false);
  const [showPathText, setShowPathText] = useState(false);

  useEffect(() => {
    if (!isOpen || !match) return;
    let cancelled = false;
    setLoading(true);
    setShowPathText(false);
    (async () => {
      try {
        const res = await fetch(`/api/clinical-data?patient_id=${encodeURIComponent(match.patient_id)}`);
        if (!res.ok) throw new Error(`${res.status}`);
        const data = await res.json();
        if (!cancelled) setPatientData(data[match.patient_id] ?? null);
      } catch {
        if (!cancelled) setPatientData(null);
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => { cancelled = true; };
  }, [isOpen, match]);

  useEffect(() => {
    if (!isOpen) return;
    const handleKey = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose(); };
    window.addEventListener('keydown', handleKey);
    return () => window.removeEventListener('keydown', handleKey);
  }, [isOpen, onClose]);

  if (!isOpen || !match) return null;

  // Merge data sources for clinical info
  const cli = match.patient?.clinical;
  const meta = match.clinical_metadata ?? {};
  const pd = patientData as Record<string, unknown> | null;
  const cf = cli?.concept_features ?? (pd?.concept_features as Record<string, string> | undefined);
  const pathologyText = (meta.pathology_text as string) || cli?.pathology?.type || '';

  return createPortal(
    <div className="fixed inset-0 z-[9999] bg-black/70 backdrop-blur-sm flex items-center justify-center p-6">
      <div className="w-full max-w-5xl bg-[#0b0b0d] border border-white/10 rounded-xl shadow-2xl overflow-hidden max-h-[90vh] flex flex-col">
        <div className="h-12 border-b border-white/10 flex items-center justify-between px-4 shrink-0 bg-[#0b0b0d] z-10">
          <div className="text-sm font-bold text-gray-200">
            {language === 'zh' ? '相似病例详情' : 'Case Details'} · {match.patient?.id_short || match.patient_id}
          </div>
          <button onClick={onClose} className="p-2 hover:bg-white/10 rounded-lg text-gray-400 hover:text-white">
            <X size={18} />
          </button>
        </div>
        <div className="p-4 grid grid-cols-2 gap-4 overflow-y-auto custom-scrollbar">
          {/* Left: image + similarity */}
          <div className="space-y-3">
            <div className="bg-black rounded-lg border border-white/10 overflow-hidden h-72">
              {match.patient?.image_url ? (
                <OptimizedImage src={match.patient.image_url} alt={match.patient_id} className="w-full h-full object-contain" />
              ) : (
                <div className="w-full h-full flex items-center justify-center text-gray-600 text-sm">{language === 'zh' ? '无图像' : 'No image'}</div>
              )}
            </div>

            {/* Similarity breakdown */}
            <div className="bg-black/40 border border-white/10 rounded-lg p-3">
              <div className="text-xs font-bold text-gray-300 mb-2">{language === 'zh' ? '相似度分解' : 'Similarity'}</div>
              <div className="grid grid-cols-3 gap-2">
                <SimilarityBar label={language === 'zh' ? '向量' : 'Vector'} score={match.similarity.vector} color="bg-cyan-500" />
                <SimilarityBar label={language === 'zh' ? '纹理' : 'Texture'} score={match.similarity.texture} color="bg-blue-500" />
                <SimilarityBar label={language === 'zh' ? '语义' : 'Semantic'} score={match.similarity.semantic} color="bg-amber-500" />
                <SimilarityBar label={language === 'zh' ? '形态' : 'Morph'} score={match.similarity.morphology} color="bg-emerald-500" />
                <SimilarityBar label={language === 'zh' ? '物理' : 'Phys'} score={match.similarity.physical} color="bg-indigo-500" />
              </div>
              <div className="mt-2 text-sm font-bold text-purple-300">Total: {match.similarity.total}%</div>
            </div>

            {/* Physics comparison */}
            {(currentPhysics || match.physics) && (
              <div className="bg-black/40 border border-white/10 rounded-lg p-3">
                <div className="text-xs font-bold text-gray-300 mb-2">{language === 'zh' ? '物理参数对比' : 'Physics Comparison'}</div>
                <div className="grid grid-cols-2 gap-2 text-[11px] font-mono text-gray-400">
                  <div>Query DR: <span className="text-white">{currentPhysics?.DR ?? '—'}</span></div>
                  <div>Case DR: <span className="text-white">{match.physics?.DR ?? '—'}</span></div>
                  <div>Query Gn: <span className="text-white">{currentPhysics?.Gain ?? '—'}</span></div>
                  <div>Case Gn: <span className="text-white">{match.physics?.Gain ?? '—'}</span></div>
                  <div>Query Fr: <span className="text-white">{currentPhysics?.Freq ?? '—'}</span></div>
                  <div>Case Fr: <span className="text-white">{match.physics?.Freq ?? '—'}</span></div>
                  <div>Query MI: <span className="text-white">{currentPhysics?.MI ?? '—'}</span></div>
                  <div>Case MI: <span className="text-white">{match.physics?.MI ?? '—'}</span></div>
                </div>
              </div>
            )}
          </div>

          {/* Right: clinical details */}
          <div className="space-y-3">
            {/* Clinical metadata - expanded */}
            <div className="bg-black/40 border border-white/10 rounded-lg p-3">
              <div className="text-xs font-bold text-gray-300 mb-2">{language === 'zh' ? '临床信息' : 'Clinical Info'}</div>
              {loading ? (
                <div className="flex items-center gap-2 text-xs text-gray-500"><Loader2 size={12} className="animate-spin" /> Loading...</div>
              ) : (
                <div className="grid grid-cols-3 gap-1.5 text-[11px] text-gray-400">
                  <div>{language === 'zh' ? '年龄' : 'Age'}: <span className="text-gray-200">{String(match.age ?? pd?.age ?? '—')}</span></div>
                  <div>{language === 'zh' ? '性别' : 'Sex'}: <span className="text-gray-200">{match.gender ?? '—'}</span></div>
                  <div>{language === 'zh' ? '位置' : 'Location'}: <span className="text-gray-200">{String(meta.location ?? cli?.location ?? '—')}</span></div>
                  <div>T{language === 'zh' ? '分期' : ' Stage'}: <span className="text-gray-200">{match.rag_stage ?? cli?.pathology?.pT ?? '—'}</span></div>
                  <div>N{language === 'zh' ? '分期' : ' Stage'}: <span className="text-gray-200">{match.rag_n_stage ?? cli?.pathology?.pN ?? '—'}</span></div>
                  <div>p{language === 'zh' ? '总分期' : 'Stage'}: <span className="text-gray-200">{String(cli?.pathology?.pStage ?? '—')}</span></div>
                  <div>Lauren: <span className="text-gray-200">{String(meta.lauren ?? cli?.pathology?.lauren ?? '—')}</span></div>
                  <div>{language === 'zh' ? '分化' : 'Diff'}: <span className="text-gray-200">{String(meta.differentiation ?? cli?.pathology?.differentiation ?? '—')}</span></div>
                  <div>{language === 'zh' ? '长径' : 'Length'}: <span className="text-gray-200">{meta.tumor_length != null ? `${meta.tumor_length}cm` : (cli?.tumorSize?.length ? `${cli.tumorSize.length}cm` : '—')}</span></div>
                  <div>{language === 'zh' ? '厚径' : 'Thickness'}: <span className="text-gray-200">{meta.tumor_thickness != null ? `${meta.tumor_thickness}cm` : (cli?.tumorSize?.thickness ? `${cli.tumorSize.thickness}cm` : '—')}</span></div>
                  <div>CEA: <span className="text-gray-200">{meta.cea != null ? (Number(meta.cea) === 1 ? (language === 'zh' ? '阳性' : 'Pos') : (language === 'zh' ? '阴性' : 'Neg')) : (cli?.biomarkers?.cea_positive != null ? (cli.biomarkers.cea_positive ? (language === 'zh' ? '阳性' : 'Pos') : (language === 'zh' ? '阴性' : 'Neg')) : '—')}</span></div>
                  <div>CA19-9: <span className="text-gray-200">{meta.ca199 != null ? (Number(meta.ca199) === 1 ? (language === 'zh' ? '阳性' : 'Pos') : (language === 'zh' ? '阴性' : 'Neg')) : (cli?.biomarkers?.ca199_positive != null ? (cli.biomarkers.ca199_positive ? (language === 'zh' ? '阳性' : 'Pos') : (language === 'zh' ? '阴性' : 'Neg')) : '—')}</span></div>
                </div>
              )}
            </div>

            {/* Immunohistochemistry panel */}
            {cf && (
              <div className="bg-black/40 border border-white/10 rounded-lg p-3">
                <div className="text-xs font-bold text-gray-300 mb-2">{language === 'zh' ? '免疫组化' : 'Immunohistochemistry'}</div>
                <div className="grid grid-cols-2 gap-1.5 text-[11px] text-gray-400">
                  {cf.ki67 && <div>Ki-67: <span className="text-gray-200">{cf.ki67}</span></div>}
                  {cf.cps && <div>PD-L1(CPS): <span className={isCpsPositive(cf.cps) ? 'text-red-300 font-medium' : 'text-gray-200'}>{cf.cps}</span></div>}
                  {cf.pd1 && <div>PD-1: <span className="text-gray-200">{cf.pd1}</span></div>}
                  {cf.foxp3 && <div>FoxP3: <span className="text-gray-200">{cf.foxp3}</span></div>}
                  {cf.cd3 && <div>CD3: <span className="text-gray-200">{cf.cd3}</span></div>}
                  {cf.cd4 && <div>CD4: <span className="text-gray-200">{cf.cd4}</span></div>}
                  {cf.cd8 && <div>CD8: <span className="text-gray-200">{cf.cd8}</span></div>}
                  {cf.vascular && <div>{language === 'zh' ? '脉管侵犯' : 'Vascular'}: <span className={cf.vascular.includes('阳') || cf.vascular.includes('+') ? 'text-red-300 font-medium' : 'text-gray-200'}>{cf.vascular}</span></div>}
                  {cf.neural && <div>{language === 'zh' ? '神经侵犯' : 'Neural'}: <span className={cf.neural.includes('阳') || cf.neural.includes('+') ? 'text-red-300 font-medium' : 'text-gray-200'}>{cf.neural}</span></div>}
                </div>
              </div>
            )}

            {/* Pathology tags */}
            <div className="bg-black/40 border border-white/10 rounded-lg p-3">
              <div className="text-xs font-bold text-gray-300 mb-2">{language === 'zh' ? '病理标签' : 'Pathology Tags'}</div>
              <div className="flex flex-wrap gap-1.5">
                <PathologyTag label={`Lauren: ${cli?.pathology?.lauren ?? (meta.lauren as string) ?? '—'}`}
                  highlight={(cli?.pathology?.lauren || (meta.lauren as string) || '').toString().includes('弥漫')} />
                <PathologyTag label={`pT: ${cli?.pathology?.pT ?? match.rag_stage ?? '—'}`} />
                <PathologyTag label={`pN: ${cli?.pathology?.pN ?? match.rag_n_stage ?? '—'}`} />
                <PathologyTag label={`CPS: ${cf?.cps ?? '—'}`} highlight={isCpsPositive(cf?.cps)} />
                <PathologyTag label={`Ki67: ${cf?.ki67 ?? '—'}`} />
                {cf?.vascular && <PathologyTag label={`${language === 'zh' ? '脉管' : 'Vasc'}: ${cf.vascular}`} highlight={cf.vascular.includes('阳') || cf.vascular.includes('+')} />}
                {cf?.neural && <PathologyTag label={`${language === 'zh' ? '神经' : 'Neur'}: ${cf.neural}`} highlight={cf.neural.includes('阳') || cf.neural.includes('+')} />}
              </div>
            </div>

            {/* Full pathology text (collapsible) */}
            {pathologyText && (
              <div className="bg-black/40 border border-white/10 rounded-lg p-3">
                <button
                  onClick={() => setShowPathText(prev => !prev)}
                  className="flex items-center gap-2 text-xs font-bold text-gray-300 hover:text-white w-full"
                >
                  {language === 'zh' ? '病理全文' : 'Full Pathology'}
                  {showPathText ? <ChevronUp size={12} /> : <ChevronDown size={12} />}
                </button>
                {showPathText && (
                  <p className="mt-2 text-[11px] text-gray-400 leading-relaxed whitespace-pre-wrap max-h-48 overflow-y-auto custom-scrollbar">
                    {pathologyText}
                  </p>
                )}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>,
    document.body
  );
}

// ============ Sub-components ============

const SimilarityBar = ({ label, score, color, loading }: { label: string; score?: number; color: string; loading?: boolean }) => (
  <div className="flex flex-col gap-1">
    <div className="flex justify-between text-[10px] text-gray-400">
      <span className="font-medium">{label}</span>
      <span className="font-mono">{loading ? '...' : (typeof score === 'number' ? `${score}%` : '—')}</span>
    </div>
    <div className="w-full h-1 bg-white/5 rounded-full overflow-hidden">
      <div
        className={`h-full rounded-full transition-all duration-1000 ease-out ${color} shadow-[0_0_8px_rgba(0,0,0,0.5)]`}
        style={{
          width: `${typeof score === 'number' ? score : 0}%`,
          opacity: typeof score === 'number' ? 0.4 + (score / 100) * 0.6 : 0.2,
        }}
      />
    </div>
  </div>
);

const PathologyTag = ({ label, highlight = false }: { label: string; highlight?: boolean }) => (
  <span className={`text-[10px] px-2 py-0.5 rounded border cursor-pointer transition-colors ${
    highlight
      ? 'bg-red-500/10 border-red-500/30 text-red-300 hover:bg-red-500/20'
      : 'bg-white/5 border-white/10 text-gray-400 hover:bg-white/10'
  }`}>
    {label}
  </span>
);

// ============ Main Component ============

export const UnifiedRetrievalPanel: React.FC<UnifiedRetrievalPanelProps> = ({
  patient,
  language,
  candidates,
  layout = 'full',
  diagnosis,
  morphology,
  clinicalData,
}) => {
  // --- State ---
  const [backendAvailable, setBackendAvailable] = useState<boolean | null>(null);
  const [dbPatientCount, setDbPatientCount] = useState<number | null>(null);
  const [isBuilding, setIsBuilding] = useState(false);
  const [ragResponse, setRagResponse] = useState<UnifiedRetrievalResponse | null>(null);
  const [ragLoading, setRagLoading] = useState(false);
  const [ragError, setRagError] = useState<string | null>(null);

  const [physicsMode, setPhysicsMode] = useState<'raw' | 'intrinsic'>('raw');

  const [excludedIds, setExcludedIds] = useState<Set<string>>(new Set());
  const [selectedMatch, setSelectedMatch] = useState<UnifiedMatchResult | null>(null);
  const [showReasoning, setShowReasoning] = useState(false);
  const [reportOutput, setReportOutput] = useState<Record<string, unknown> | null>(null);
  const [reportLoading, setReportLoading] = useState(false);
  const [reportError, setReportError] = useState<string | null>(null);
  const [showReport, setShowReport] = useState(false);

  // --- Vector DB status check ---
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const res = await fetch(RAG_STATUS_ENDPOINT);
        if (!res.ok) { if (!cancelled) setBackendAvailable(false); return; }
        const data = await res.json();
        if (!cancelled) {
          setBackendAvailable(true);
          setDbPatientCount(data.patient_count ?? null);
        }
      } catch {
        if (!cancelled) setBackendAvailable(false);
      }
    })();
    return () => { cancelled = true; };
  }, []);

  // Frontend no longer computes client-side texture/semantic/shape/physics similarity.
  // Physics comparison UI is kept, but defaults to unavailable unless explicitly provided.
  const currentPhysics: PhysicsParams | null = null;

  // --- Build vector DB ---
  const handleBuildVectorDB = async () => {
    setIsBuilding(true);
    setRagError(null);
    try {
      const res = await fetch(RAG_BUILD_ENDPOINT, { method: 'POST' });
      if (!res.ok) throw new Error(`Build failed: ${res.status}`);
      const statusRes = await fetch(RAG_STATUS_ENDPOINT);
      if (statusRes.ok) {
        const data = await statusRes.json();
        setDbPatientCount(data.patient_count ?? null);
      }
    } catch (e) { setRagError(e instanceof Error ? e.message : 'Build failed'); }
    finally { setIsBuilding(false); }
  };

  // --- Backend RAG retrieval ---
  const handleRetrieve = useCallback(async () => {
    setRagLoading(true);
    setRagError(null);
    try {
      const candidatePatientIds = Array.from(
        new Set((candidates || []).map(p => p?.patient_id).filter((x): x is string => !!x && String(x).trim() !== ''))
      );
      const body = {
        // Use the normalized numeric patient_id for backend retrieval / clinical table alignment.
        patient_id: patient.patient_id,
        concept_features: diagnosis || {},
        morphology: morphology || {},
        clinical_data: clinicalData || undefined,
        k: DEFAULT_K,
        // Restrict backend retrieval to current frontend cohort/dataset so similar-case images can be resolved.
        candidate_patient_ids: candidatePatientIds,
      };
      const res = await fetch(UNIFIED_ENDPOINT, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error((errData as Record<string, string>).detail || `API ${res.status}`);
      }
      const data: UnifiedRetrievalResponse = await res.json();
      setRagResponse(data);
    } catch (e) {
      setRagError(e instanceof Error ? e.message : 'Retrieval failed');
    } finally { setRagLoading(false); }
  }, [patient.patient_id, diagnosis, morphology, clinicalData, candidates]);

  // --- Report generation ---
  const handleGenerateReport = useCallback(async () => {
    if (!ragResponse) {
      setReportError('RAG response is required for report generation');
      return;
    }
    
    setReportLoading(true);
    setReportError(null);
    try {
      const body = {
        patient_id: patient.id_short,
        rag_report: {
          query_patient_id: ragResponse?.query_patient_id || patient.id_short,
          rag_reasoning: ragResponse?.rag_reasoning || '',
          recommendation: {
            recommended_t_stage: ragResponse?.recommended_stage?.split('N')[0] || 'TBD',
            recommended_n_stage: ragResponse?.recommended_stage?.includes('N') ? ragResponse?.recommended_stage?.split('T')[1] || 'N0' : 'N0'
          },
          confidence: ragResponse?.confidence || 0
        },
        clinical_data: clinicalData || undefined,
      };
      const response = await fetch(REPORT_ENDPOINT, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      if (!response.ok) {
        const errData = await response.json().catch(() => ({}));
        throw new Error((errData as Record<string, string>).detail || `Error: ${response.statusText}`);
      }
      const data = await response.json();
      setReportOutput(data);
      setShowReport(true);
    } catch (err) {
      setReportError(err instanceof Error ? err.message : 'Unknown error');
    } finally {
      setReportLoading(false);
    }
  }, [patient, diagnosis, morphology, clinicalData, ragResponse]);

  // --- Patient lookup map ---
  const candidateMap = useMemo(() => {
    const stripLeadingZeros = (s: string) => (s || '').replace(/^0+/, '') || '0';
    const m = new Map<string, Patient>();
    for (const p of candidates) {
      // Use if-not-has to preserve the first match (patients are sorted with
      // clinical-data-bearing ones first), avoiding overwrites from duplicate
      // patient_ids (multiple images per patient).
      if (!m.has(p.patient_id)) m.set(p.patient_id, p);
      // Also index by normalized numeric forms (backend clinical keys usually have no leading zeros).
      if (/^\d+$/.test(p.patient_id)) {
        const normalized = stripLeadingZeros(p.patient_id);
        if (!m.has(normalized)) m.set(normalized, p);
        if (normalized.length <= 3) {
          const padded3 = normalized.padStart(3, '0');
          if (!m.has(padded3)) m.set(padded3, p);
        }
      }
      if (!m.has(p.id_short)) m.set(p.id_short, p);
      if (!m.has(p.id)) m.set(p.id, p);

      // Also index by "best-effort" numeric ID extracted from id_short (mirrors backend extraction).
      const gc = p.id_short.match(/GC\d{4}-(\d+)/i);
      if (gc?.[1]) {
        const raw = gc[1];
        if (!m.has(raw)) m.set(raw, p);
        const normalized = stripLeadingZeros(raw);
        if (!m.has(normalized)) m.set(normalized, p);
      } else {
        const numericParts = p.id_short.match(/\d+/g);
        if (numericParts?.length) {
          const filtered = numericParts.filter(x => !['2019', '2024', '2025', '2026'].includes(x));
          const picked = (filtered.length ? filtered : numericParts).reduce((a, b) => (a.length >= b.length ? a : b));
          if (picked) {
            if (!m.has(picked)) m.set(picked, p);
            const normalized = stripLeadingZeros(picked);
            if (!m.has(normalized)) m.set(normalized, p);
          }
        }
      }
    }
    return m;
  }, [candidates]);

  const resolvePatient = useCallback((pid: string): Patient | null => {
    const found = candidateMap.get(pid) || null;
    if (!found && pid) {
      console.warn(`[UnifiedRetrieval] Could not resolve patient "${pid}" from ${candidateMap.size} candidates`);
    }
    return found;
  }, [candidateMap]);

  // --- Unified match results ---
  const matches: UnifiedMatchResult[] = useMemo(() => {
    if (!ragResponse || ragResponse.similar_cases.length === 0) return [];
    return ragResponse.similar_cases
      .filter(c => !excludedIds.has(c.patient_id))
      .map(c => {
        const p = resolvePatient(c.patient_id);
        const bd = (c.metadata?.similarity_breakdown || {}) as SimilarityBreakdown;
        const final01 = typeof bd.final === 'number' ? bd.final : (typeof c.similarity === 'number' ? c.similarity : 0);
        const vec01 = typeof bd.vector === 'number' ? bd.vector : 0;
        const sem01 = typeof bd.semantic === 'number' ? bd.semantic : undefined;
        const tex01 = typeof bd.texture === 'number' ? bd.texture : undefined;
        const morph01 = typeof bd.morphology === 'number' ? bd.morphology : undefined;
        const phys01 = typeof bd.physical === 'number' ? bd.physical : undefined;

        return {
          patient: p,
          patient_id: c.patient_id,
          similarity: {
            total: Math.round(final01 * 100),
            vector: Math.round(vec01 * 100),
            semantic: typeof sem01 === 'number' ? Math.round(sem01 * 100) : undefined,
            texture: typeof tex01 === 'number' ? Math.round(tex01 * 100) : undefined,
            morphology: typeof morph01 === 'number' ? Math.round(morph01 * 100) : undefined,
            physical: typeof phys01 === 'number' ? Math.round(phys01 * 100) : undefined,
          },
          clinical_metadata: c.metadata,
          rag_stage: c.metadata.t_stage as string | undefined,
          rag_n_stage: c.metadata.n_stage as string | undefined,
          age: c.metadata.age as number | undefined,
          gender: c.metadata.gender as string | undefined,
          physics: null,
        } as UnifiedMatchResult;
      })
      .sort((a, b) => b.similarity.total - a.similarity.total);
  }, [ragResponse, excludedIds, resolvePatient]);

  const toggleExclude = (id: string) => {
    setExcludedIds(prev => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id); else next.add(id);
      return next;
    });
  };

  const isBackendMode = ragResponse && ragResponse.similar_cases.length > 0;

  // ==================== RENDER ====================

  if (layout === 'compact') {
    return renderCompactLayout();
  }
  return renderFullLayout();

  // --- Full layout (UltrasoundViewer) ---
  function renderFullLayout() {
    return (
      <div className="w-full h-full flex flex-row bg-black text-gray-200 overflow-hidden relative">
        {/* Left: Query patient */}
        <div className="flex-1 flex flex-col border-r border-white/10 p-4 relative">
          <div className="flex justify-between items-center mb-4">
            <div className="flex items-center gap-2">
              <ScanLine className="text-blue-400" size={20} />
              <h3 className="font-bold text-lg text-blue-100">
                {language === 'zh' ? '当前患者 (Query)' : 'Current Patient'}
              </h3>
            </div>
            <div className="flex items-center gap-3">
              {/* Backend status */}
              <div className="flex items-center gap-1.5 text-[10px]">
                <span className={`inline-block w-2 h-2 rounded-full ${backendAvailable === null ? 'bg-gray-500' : backendAvailable ? 'bg-green-500' : 'bg-red-500'}`} />
                <span className="text-gray-500">
                  {backendAvailable ? `RAG (${dbPatientCount ?? '?'})` : 'RAG offline'}
                </span>
              </div>
              {/* Physics toggle */}
              <div
                className="flex items-center gap-2 bg-[#1a1a1a] px-3 py-1.5 rounded-full border border-white/10 cursor-pointer hover:border-blue-500/50 transition-colors"
                onClick={() => setPhysicsMode(prev => prev === 'raw' ? 'intrinsic' : 'raw')}
              >
                <span className={`text-xs font-mono ${physicsMode === 'raw' ? 'text-gray-400' : 'text-emerald-400'}`}>
                  {physicsMode === 'raw' ? 'RAW' : 'INTRINSIC'}
                </span>
                {physicsMode === 'raw' ? <ToggleLeft size={24} className="text-gray-500" /> : <ToggleRight size={24} className="text-emerald-500" />}
                <Zap size={14} className={physicsMode === 'intrinsic' ? 'text-emerald-400 fill-emerald-400' : 'text-gray-600'} />
              </div>
            </div>
          </div>

          {/* Image */}
          <div className="flex-1 relative bg-black rounded-xl overflow-hidden border border-white/10 shadow-inner">
            <OptimizedImage
              src={patient.image_url}
              alt="Current Patient"
              className={`w-full h-full object-contain transition-all duration-500 ${physicsMode === 'intrinsic' ? 'contrast-125 brightness-110 saturate-0' : ''}`}
            />
            {/* Physics overlay */}
            <div className="absolute bottom-4 left-4 bg-black/60 backdrop-blur border border-white/10 rounded-lg p-2 text-[10px] font-mono text-gray-400">
              <div className="grid grid-cols-2 gap-x-4 gap-y-1">
                <span>DR: <span className="text-white">{currentPhysics?.DR ?? '—'}</span></span>
                <span>Gn: <span className="text-white">{currentPhysics?.Gain ?? '—'}</span></span>
                <span>Fr: <span className="text-white">{currentPhysics?.Freq ?? '—'}</span></span>
                <span>MI: <span className="text-white">{currentPhysics?.MI ?? '—'}</span></span>
              </div>
            </div>
          </div>

          {/* Retrieve button */}
          {backendAvailable && !ragResponse && (
            <button
              onClick={handleRetrieve}
              disabled={ragLoading || dbPatientCount === 0}
              className="mt-3 w-full py-2 bg-green-600 hover:bg-green-700 disabled:opacity-50 disabled:cursor-not-allowed text-white rounded-lg font-medium text-sm flex items-center justify-center gap-2 transition-colors"
            >
              {ragLoading ? <><Loader2 size={14} className="animate-spin" />{language === 'zh' ? 'RAG 检索中...' : 'Retrieving...'}</> :
                <><Search size={14} />{language === 'zh' ? 'RAG 多模态检索' : 'RAG Multimodal Retrieve'}</>}
            </button>
          )}
          {backendAvailable && (dbPatientCount === 0 || dbPatientCount === null) && !ragResponse && (
            <button onClick={handleBuildVectorDB} disabled={isBuilding}
              className="mt-2 w-full py-1.5 bg-amber-600 hover:bg-amber-700 disabled:opacity-50 text-white rounded-lg text-xs font-medium transition-colors">
              {isBuilding ? (language === 'zh' ? '构建中...' : 'Building...') : (language === 'zh' ? '初始化向量库' : 'Init DB')}
            </button>
          )}
        </div>

        {/* Right: Gallery */}
        <div className="w-[450px] flex flex-col bg-[#0b0b0d] p-4 overflow-y-auto custom-scrollbar">
          <div className="flex items-center justify-between mb-4">
            <div className="flex items-center gap-2">
              <Microscope className="text-purple-400" size={20} />
              <h3 className="font-bold text-lg text-purple-100">
                {language === 'zh' ? '相似病例' : 'Similar Cases'}
                {isBackendMode && <span className="ml-1.5 text-[10px] bg-green-500/20 text-green-400 px-1.5 py-0.5 rounded">RAG</span>}
              </h3>
            </div>
            <span className="text-xs text-gray-500 bg-white/5 px-2 py-1 rounded">
              {isBackendMode ? `K=${ragResponse!.similar_cases.length}` : `N=${Math.max(0, candidates.length - 1)}`}
            </span>
          </div>

          {ragError && (
            <div className="mb-3 bg-red-900/20 border border-red-500/20 text-red-300 px-3 py-2 rounded-lg text-xs">
              {ragError}
            </div>
          )}

          {/* Match cards */}
          <div className="flex flex-col gap-4">
            {matches.length === 0 ? (
              <div className="text-sm text-gray-500 p-4 bg-white/5 rounded-lg border border-white/10">
                {ragLoading ? (language === 'zh' ? '正在检索...' : 'Retrieving...') :
                  (language === 'zh' ? '暂无匹配结果。点击左侧按钮启动检索。' : 'No matches yet. Click retrieve to start.')}
              </div>
            ) : matches.map((match, idx) => (
              <MatchCard
                key={match.patient_id + idx}
                match={match}
                idx={idx}
                language={language}
                physicsMode={physicsMode}
                onSelect={() => setSelectedMatch(match)}
                onExclude={() => toggleExclude(match.patient?.id || match.patient_id)}
              />
            ))}
          </div>

          {/* RAG Reasoning collapsible */}
          {isBackendMode && ragResponse!.rag_reasoning && (
            <div className="mt-4 border-t border-white/10 pt-3">
              <button
                onClick={() => setShowReasoning(prev => !prev)}
                className="flex items-center gap-2 text-xs text-blue-400 hover:text-blue-300 w-full"
              >
                <Brain size={14} />
                <span className="font-bold uppercase tracking-wider">{language === 'zh' ? 'RAG 推理依据' : 'RAG Reasoning'}</span>
                {showReasoning ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
                {ragResponse!.confidence > 0 && (
                  <span className="ml-auto text-[10px] text-gray-500">{Math.round(ragResponse!.confidence * 100)}% conf</span>
                )}
              </button>
              {showReasoning && (
                <div className="mt-3 bg-blue-900/10 border border-blue-500/10 rounded-lg p-3">
                  <RAGReasoningDisplay reasoning={ragResponse!.rag_reasoning} recommendedStage={ragResponse!.recommended_stage} language={language} />
                </div>
              )}
            </div>
          )}

          {/* Report Generation */}
          {isBackendMode && ragResponse && (
            <div className="mt-4 border-t border-white/10 pt-3">
              <div className="flex items-center justify-between mb-2">
                <button
                  onClick={handleGenerateReport}
                  disabled={reportLoading}
                  className="flex items-center gap-2 text-xs text-green-400 hover:text-green-300 font-medium transition-colors"
                >
                  {reportLoading ? <Loader2 size={14} className="animate-spin" /> : null}
                  <span>{language === 'zh' ? '生成报告' : 'Generate Report'}</span>
                </button>
              </div>
              {reportError && (
                <div className="mb-3 bg-red-900/20 border border-red-500/20 text-red-300 px-3 py-2 rounded-lg text-xs">
                  {reportError}
                </div>
              )}
              {reportOutput && (
                <div className="mt-3">
                  <button
                    onClick={() => setShowReport(prev => !prev)}
                    className="flex items-center gap-2 text-xs text-purple-400 hover:text-purple-300 w-full"
                  >
                    <FileText size={14} />
                    <span className="font-bold uppercase tracking-wider">{language === 'zh' ? '诊断报告' : 'Diagnosis Report'}</span>
                    {showReport ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
                  </button>
                  {showReport && (
                    <div className="mt-3 bg-purple-900/10 border border-purple-500/10 rounded-lg p-3 space-y-3">
                      <div>
                        <h4 className="text-xs font-bold text-purple-300 mb-1">{language === 'zh' ? '治疗建议' : 'Treatment Recommendation'}</h4>
                        <div className="text-sm text-gray-300 whitespace-pre-wrap">{String((reportOutput?.['treatment_recommendation'] ?? reportOutput?.['Treatment_Recommendation'] ?? '—') as unknown)}</div>
                      </div>
                      <div>
                        <h4 className="text-xs font-bold text-purple-300 mb-1">{language === 'zh' ? '患者基本情况' : 'Patient Summary'}</h4>
                        <div className="text-sm text-gray-300 whitespace-pre-wrap">{String((reportOutput?.['summary'] ?? reportOutput?.['Summary'] ?? reportOutput?.['SUMMARY'] ?? '—') as unknown)}</div>
                      </div>
                      <div>
                        <h4 className="text-xs font-bold text-purple-300 mb-1">{language === 'zh' ? '预后评估' : 'Prognosis'}</h4>
                        <div className="text-sm text-gray-300 whitespace-pre-wrap">{String((reportOutput?.['prognosis'] ?? reportOutput?.['Prognosis'] ?? reportOutput?.['PROGNOSIS'] ?? '—') as unknown)}</div>
                      </div>
                      <div>
                        <h4 className="text-xs font-bold text-purple-300 mb-1">{language === 'zh' ? '随访建议' : 'Follow Up'}</h4>
                        <div className="text-sm text-gray-300 whitespace-pre-wrap">{String((reportOutput?.['follow_up'] ?? reportOutput?.['FollowUp'] ?? reportOutput?.['FOLLOW_UP'] ?? '—') as unknown)}</div>
                      </div>
                      <div>
                        <h4 className="text-xs font-bold text-purple-300 mb-1">{language === 'zh' ? '注意事项' : 'Notes'}</h4>
                        <div className="text-sm text-gray-300 whitespace-pre-wrap">{String((reportOutput?.['notes'] ?? reportOutput?.['Notes'] ?? reportOutput?.['NOTES'] ?? '—') as unknown)}</div>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Detail modal */}
        <CaseDetailModal
          match={selectedMatch}
          currentPhysics={currentPhysics}
          isOpen={selectedMatch !== null}
          onClose={() => setSelectedMatch(null)}
          language={language}
        />
      </div>
    );
  }

  // --- Compact layout (DiagnosisPanel) ---
  function renderCompactLayout() {
    return (
      <div className="space-y-3">
        {/* Vector DB status + Retrieve button */}
        <div className="flex items-center gap-3 flex-wrap">
          <div className="flex items-center gap-1.5 text-xs text-gray-500">
            <span className={`inline-block w-2 h-2 rounded-full ${backendAvailable === null ? 'bg-gray-400' : backendAvailable ? (dbPatientCount && dbPatientCount > 0 ? 'bg-green-500' : 'bg-yellow-500 animate-pulse') : 'bg-red-500'}`} />
            {backendAvailable === false ? (language === 'zh' ? 'RAG 后端离线' : 'RAG offline') :
              dbPatientCount === null ? (language === 'zh' ? '向量库状态未知' : 'DB status unknown') :
                dbPatientCount > 0 ? `${language === 'zh' ? '向量库就绪' : 'DB ready'} (${dbPatientCount})` :
                  (language === 'zh' ? '向量库为空' : 'DB empty')}
          </div>
          {backendAvailable && (dbPatientCount === 0 || dbPatientCount === null) && (
            <button onClick={handleBuildVectorDB} disabled={isBuilding}
              className="px-3 py-1 text-xs bg-amber-600 text-white rounded-md hover:bg-amber-700 disabled:opacity-50 font-medium transition-colors">
              {isBuilding ? (language === 'zh' ? '构建中...' : 'Building...') : (language === 'zh' ? '初始化向量库' : 'Init DB')}
            </button>
          )}
        </div>

        {/* Retrieve button */}
        <button
          onClick={handleRetrieve}
          disabled={ragLoading || !backendAvailable || dbPatientCount === 0}
          className="w-full px-4 py-2 bg-green-600 text-white rounded-lg hover:bg-green-700 disabled:opacity-50 disabled:cursor-not-allowed transition-colors font-medium text-sm flex items-center justify-center gap-2"
        >
          {ragLoading ? <><Loader2 size={14} className="animate-spin" />{language === 'zh' ? '检索中...' : 'Retrieving...'}</> :
            <><Search size={14} />{language === 'zh' ? '多模态融合检索' : 'Multimodal Retrieve'}</>}
        </button>

        {ragError && (
          <div className="bg-red-900/20 border border-red-500/20 text-red-300 px-3 py-2 rounded-lg text-xs">{ragError}</div>
        )}

        {/* Results */}
        {matches.length > 0 && (
          <div className="space-y-2">
            {/* Summary */}
            {isBackendMode && (
              <div className="bg-green-900/20 border border-green-500/20 p-3 rounded-lg">
                <div className="flex items-center justify-between text-xs">
                  <span className="text-gray-400">{language === 'zh' ? 'RAG 推荐' : 'RAG Rec.'}</span>
                  <span className="font-bold text-green-400">{ragResponse!.recommended_stage}</span>
                </div>
                <div className="flex items-center gap-3 mt-1 text-[10px] text-gray-500">
                  <span>{language === 'zh' ? '置信度' : 'Conf.'}: {Math.round(ragResponse!.confidence * 100)}%</span>
                  <span>{language === 'zh' ? '一致性' : 'Agree.'}: {Math.round(ragResponse!.case_agreement_score * 100)}%</span>
                </div>
              </div>
            )}

            {/* Match list */}
            {matches.map((match, idx) => (
              <div key={match.patient_id + idx}
                className="border border-white/10 rounded-lg p-3 bg-[#151517] hover:border-purple-500/30 transition-all cursor-pointer"
                onClick={() => setSelectedMatch(match)}
              >
                <div className="flex items-center justify-between">
                  <span className="text-xs font-medium text-gray-300">
                    <span className="bg-purple-500/20 text-purple-300 px-1.5 py-0.5 rounded text-[10px] mr-1.5">#{idx + 1}</span>
                    {match.patient?.id_short || match.patient_id}
                  </span>
                  <div className="flex items-center gap-2 text-xs">
                    <span className="font-bold text-purple-400">{match.similarity.total}%</span>
                    {match.rag_stage && <span className="text-gray-500">{match.rag_stage}{match.rag_n_stage}</span>}
                    {match.age && <span className="text-gray-600">{match.age}{language === 'zh' ? '岁' : 'y'}</span>}
                  </div>
                </div>
                {/* Compact similarity bars */}
                <div className="grid grid-cols-5 gap-1.5 mt-2">
                  <SimilarityBar label={language === 'zh' ? '向量' : 'Vec'} score={match.similarity.vector} color="bg-cyan-500" />
                  <SimilarityBar label={language === 'zh' ? '纹理' : 'Tex'} score={match.similarity.texture} color="bg-blue-500" />
                  <SimilarityBar label={language === 'zh' ? '语义' : 'Sem'} score={match.similarity.semantic} color="bg-amber-500" />
                  <SimilarityBar label={language === 'zh' ? '形态' : 'Mor'} score={match.similarity.morphology} color="bg-emerald-500" />
                  <SimilarityBar label={language === 'zh' ? '物理' : 'Phy'} score={match.similarity.physical} color="bg-indigo-500" />
                </div>
              </div>
            ))}

            {/* RAG Reasoning */}
            {isBackendMode && ragResponse!.rag_reasoning && (
              <div className="border-t border-white/10 pt-3 mt-2">
                <button onClick={() => setShowReasoning(prev => !prev)}
                  className="flex items-center gap-2 text-xs text-blue-400 hover:text-blue-300 w-full">
                  <Brain size={12} />
                  <span className="font-bold">{language === 'zh' ? 'RAG 推理' : 'RAG Reasoning'}</span>
                  {showReasoning ? <ChevronUp size={12} /> : <ChevronDown size={12} />}
                </button>
                {showReasoning && (
                  <div className="mt-2 bg-blue-900/10 border border-blue-500/10 rounded-lg p-3">
                    <RAGReasoningDisplay reasoning={ragResponse!.rag_reasoning} recommendedStage={ragResponse!.recommended_stage} language={language} />
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {/* Fallback notice */}
        {!isBackendMode && matches.length > 0 && (
          <div className="text-[10px] text-gray-600 text-center">
            {language === 'zh' ? '(客户端模式 - 基于图像纹理+临床特征匹配)' : '(Client-only mode - image texture + clinical feature matching)'}
          </div>
        )}

        {/* Detail modal */}
        {selectedMatch && (
          <CaseDetailModal
            match={selectedMatch}
            currentPhysics={currentPhysics}
            isOpen={selectedMatch !== null}
            onClose={() => setSelectedMatch(null)}
            language={language}
          />
        )}
      </div>
    );
  }
};

// ============ Match Card (for full layout) ============

function MatchCard({
  match, idx, language, physicsMode,
  onSelect, onExclude,
}: {
  match: UnifiedMatchResult;
  idx: number;
  language: 'zh' | 'en';
  physicsMode: 'raw' | 'intrinsic';
  onSelect: () => void;
  onExclude: () => void;
}) {
  const isBackend = match.similarity.vector > 0;

  return (
    <div
      className="bg-[#151517] border border-white/10 rounded-xl p-3 hover:border-purple-500/30 transition-all group/card cursor-pointer"
      onClick={onSelect}
    >
      {/* Top: title + total score */}
      <div className="flex justify-between items-start mb-2">
        <div className="flex flex-col">
          <span className="text-sm font-bold text-gray-200 flex items-center gap-2">
            <span className="bg-purple-500/20 text-purple-300 px-1.5 py-0.5 rounded text-xs">#{idx + 1}</span>
            {match.patient?.id_short || match.patient_id}
            {isBackend && <span className="text-[8px] bg-green-500/20 text-green-400 px-1 py-0.5 rounded">RAG</span>}
          </span>
          <span className="text-[10px] text-gray-500 mt-0.5">
            {match.rag_stage && `${match.rag_stage}${match.rag_n_stage || ''}`}
            {match.age ? ` · ${match.age}${language === 'zh' ? '岁' : 'y'}` : ''}
            {match.gender ? ` · ${match.gender}` : ''}
          </span>
        </div>
        <div className="flex flex-col items-end">
          <span className="text-lg font-bold text-purple-400">{match.similarity.total}%</span>
          <span className="text-[10px] text-gray-500">{language === 'zh' ? '相似度' : 'similarity'}</span>
        </div>
      </div>

      {/* Image thumbnail */}
      {match.patient?.image_url && (
        <div className="relative h-32 w-full bg-black rounded-lg overflow-hidden mb-3 border border-white/5">
          <OptimizedImage
            src={match.patient.image_url}
            alt={match.patient.id_short}
            className={`w-full h-full object-cover opacity-80 group-hover/card:opacity-100 transition-opacity ${physicsMode === 'intrinsic' ? 'contrast-125 brightness-110 saturate-0' : ''}`}
          />
          <div className="absolute inset-0 bg-gradient-to-r from-purple-500/0 via-purple-500/10 to-purple-500/0 opacity-0 group-hover/card:opacity-100 transition-opacity pointer-events-none" />
        </div>
      )}

      {/* Multi-dimensional similarity bars */}
      <div className="grid grid-cols-5 gap-2 mb-3">
        <SimilarityBar label={language === 'zh' ? '向量' : 'Vector'} score={match.similarity.vector} color="bg-cyan-500" />
        <SimilarityBar label={language === 'zh' ? '纹理' : 'Texture'} score={match.similarity.texture} color="bg-blue-500" />
        <SimilarityBar label={language === 'zh' ? '语义' : 'Semantic'} score={match.similarity.semantic} color="bg-amber-500" />
        <SimilarityBar label={language === 'zh' ? '形态' : 'Morph'} score={match.similarity.morphology} color="bg-emerald-500" />
        <SimilarityBar label={language === 'zh' ? '物理' : 'Phys'} score={match.similarity.physical} color="bg-indigo-500" />
      </div>

      {/* Pathology tags */}
      <div className="flex flex-wrap gap-1.5">
        <PathologyTag
          label={`Lauren: ${match.patient?.clinical?.pathology?.lauren ?? (match.clinical_metadata?.lauren as string) ?? '—'}`}
          highlight={(match.patient?.clinical?.pathology?.lauren || match.clinical_metadata?.lauren as string || '').toString().includes('弥漫')}
        />
        <PathologyTag
          label={`PD-L1(CPS): ${match.patient?.clinical?.concept_features?.cps ?? '—'}`}
          highlight={isCpsPositive(match.patient?.clinical?.concept_features?.cps)}
        />
        <PathologyTag label={`Ki67: ${match.patient?.clinical?.concept_features?.ki67 ?? '—'}`} />
        <PathologyTag label={`pT: ${match.patient?.clinical?.pathology?.pT ?? match.rag_stage ?? '—'}`} />
      </div>

      {/* Interaction buttons */}
      <div className="flex justify-end gap-2 mt-3 pt-2 border-t border-white/5 opacity-0 group-hover/card:opacity-100 transition-opacity">
        <button className="p-1.5 text-gray-400 hover:text-red-400 hover:bg-red-500/10 rounded" title={language === 'zh' ? '排除' : 'Exclude'}
          onClick={(e) => { e.stopPropagation(); onExclude(); }}>
          <ThumbsDown size={14} />
        </button>
        <button className="p-1.5 text-gray-400 hover:text-emerald-400 hover:bg-emerald-500/10 rounded" title={language === 'zh' ? '确认' : 'Confirm'}>
          <ThumbsUp size={14} />
        </button>
        <button className="px-2 py-1 bg-white/5 hover:bg-white/10 text-xs text-gray-300 rounded flex items-center gap-1">
          <Microscope size={12} /> {language === 'zh' ? '详情' : 'Detail'}
        </button>
      </div>
    </div>
  );
}
