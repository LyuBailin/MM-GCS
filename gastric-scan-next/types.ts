// Strict literal types for staging
export type TStage = 'T1' | 'T2' | 'T3' | 'T4a' | 'T4b' | 'T1/T2' | 'T4';
export type NStage = 'N0' | 'N1' | 'N2' | 'N3a' | 'N3b' | 'N3';
export type MStage = 'M0' | 'M1';
export type RiskLevel = 'low' | 'medium' | 'high';
export type Urgency = 'routine' | 'priority' | 'urgent';
export type Discrepancy = 'none' | 'minor' | 'major';
export type Impact = 'positive' | 'negative' | 'neutral';

// ============ RAG 相关类型定义 ============

/**
 * 相似病例信息
 */
export interface SimilarCase {
  patient_id: string
  similarity: number
  t_stage: string
  n_stage: string
  age: number
  gender: 'M' | 'F'
  survival_3y?: number
}

/**
 * RAG 检索报告
 */
export interface RAGReport {
  recommended_stage: string
  confidence: number
  case_agreement_score: number
  similar_cases: SimilarCase[]
  rag_reasoning: string
}


export interface ConceptState {
  c1: number; // Ki-67 proliferation index surrogate (0-100)
  c2: number; // CPS (combined positive score) surrogate (0-100)
  c3: number; // PD-1 expression surrogate (0-100)
  c4: number; // FoxP3 / immune regulation surrogate (0-100)
  c5: number; // CD3 density (0-100)
  c6: number; // CD4 density (0-100)
  c7: number; // CD8 density (0-100)
  differentiation: number; // 1=Well, 2=Mod, 3=Mod-Poor, 4=Poor, 5=Unknown
  lauren: number; // 1=Intestinal, 0=Diffuse, 4=Unknown
  vascularInvasion: number; // 0=No, 1=Yes
  neuralInvasion: number; // 0=No, 1=Yes
}

export const DEFAULT_STATE: ConceptState = {
  // Ki-67 通常在 20-80% 之间，胃癌中位数常在 40-60%
  c1: 45, 
  // CPS 评分通常在 0-100 之间，但大多数阴性或低表达（<10），阳性（>1）有临床意义
  c2: 5, 
  // PD-1 表达通常较低，除非富集淋巴细胞浸润
  c3: 10, 
  // FoxP3 代表 Treg，通常在肿瘤浸润淋巴细胞中占比不高（5-20%）
  c4: 15, 
  // CD3 是总 T 细胞，通常密度中等
  c5: 40, 
  // CD4/CD8
  c6: 30, 
  c7: 25, 
  // 分化程度：最常见的是中分化或低分化
  differentiation: 3, // 3: Mod-Poor
  // Lauren 分型：肠型略多于弥漫型，或各半
  lauren: 1, // 1: Intestinal
  vascularInvasion: 0,
  neuralInvasion: 0
};

export interface ConceptFeatures {
  ki67?: string;
  cps?: string;
  pd1?: string;
  foxp3?: string;
  cd3?: string;
  cd4?: string;
  cd8?: string;
  vascular?: string;
  neural?: string;
  differentiation?: string;
  lauren?: string;
}

export interface ClinicalData {
  age: number | null;
  sex: string;
  tumorSize: {
    length: number | null;
    thickness: number | null;
  };
  location: string;
  biomarkers: {
    cea: number | null;
    ca199: number | null;
    cea_positive: boolean;
    ca199_positive: boolean;
  };
  pathology: {
    type: string;
    differentiation: string;
    lauren: string;
    pT: string;
    pN: string;
    pM: string;
    pStage: string;
  };
  concept_features?: ConceptFeatures;
}

export interface VideoInfo {
  url: string;
  filename: string;
  treatment: 'direct_surgery' | 'neoadjuvant' | 'clinical_inference';
  water_filled: boolean;
  is_segmented?: boolean;
}

export interface Patient {
  id: string;
  id_short: string;
  patient_id: string; // Pure numeric ID for matching
  group: string;
  phase: string;
  image_url: string;
  overlay_url: string;
  overlay_transparent_url?: string;
  json_url: string;
  clinical?: ClinicalData;
  video_urls?: VideoInfo[]; // Associated videos
}

// ============ Unified Retrieval Types ============

/**
 * Unified match result combining backend RAG + client-side enrichment
 */
export interface UnifiedMatchResult {
  patient: Patient | null;
  patient_id: string;
  similarity: {
    total: number;            // Final fused score 0-100
    vector: number;           // Backend numeric-vector similarity 0-100
    semantic?: number;        // Backend ultrasoundReport semantic similarity 0-100
    texture?: number;         // Backend texture similarity 0-100
    morphology?: number;      // Backend morphology similarity 0-100
    physical?: number;        // Backend physical similarity 0-100
  };
  clinical_metadata: Record<string, unknown>;
  rag_stage?: string;
  rag_n_stage?: string;
  age?: number;
  gender?: string;
  physics?: { DR: number | null; Gain: number | null; Freq: number | null; MI: number | null } | null;
}

export type SimilarityBreakdown = {
  vector?: number;      // 0-1
  semantic?: number;    // 0-1
  texture?: number;     // 0-1
  morphology?: number;  // 0-1
  physical?: number;    // 0-1
  final?: number;       // 0-1
};

/**
 * Unified retrieval API response from /rag/unified-retrieve
 */
export interface UnifiedRetrievalResponse {
  query_patient_id: string;
  similar_cases: Array<{
    patient_id: string;
    similarity: number;
    metadata: Record<string, unknown> & { similarity_breakdown?: SimilarityBreakdown };
  }>;
  rag_reasoning: string;
  recommended_stage: string;
  confidence: number;
  case_agreement_score: number;
}
