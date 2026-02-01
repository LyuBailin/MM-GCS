/**
 * Multimodal similarity computation utilities
 * Extracted from RetrievalDashboard.tsx and unified for use across the app
 */

import { getConceptStateFromPatient } from '@/lib/patient-utils';
import { Patient } from '@/types';

// ============ Types ============

export type PhysicsParams = {
  DR: number | null;
  Gain: number | null;
  Freq: number | null;
  MI: number | null;
  Processing?: string | null;
};

export type PhysicsResponse = {
  year: string;
  count: number;
  by_filename: Record<string, PhysicsParams>;
};

export interface DimensionScore {
  key: string;
  value: number;   // 0-1
  weight: number;
}

export interface WeightConfig {
  backend_vector: number;
  texture: number;
  semantic: number;
  shape: number;
  physics: number;
}

export const DEFAULT_WEIGHTS: WeightConfig = {
  backend_vector: 0.40,
  texture: 0.25,
  semantic: 0.15,
  shape: 0.10,
  physics: 0.10,
};

export const CLIENT_ONLY_WEIGHTS: WeightConfig = {
  backend_vector: 0,
  texture: 0.35,
  semantic: 0.35,
  shape: 0.15,
  physics: 0.15,
};

// ============ Core Utilities ============

export const clamp01 = (x: number): number => Math.max(0, Math.min(1, x));

/** Stable pseudo-random in [0,1) based on string key (reproducible) */
export const seededRand = (key: string): number => {
  let h = 2166136261;
  for (let i = 0; i < key.length; i++) {
    h ^= key.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return (h >>> 0) / 2 ** 32;
};

// ============ Image Feature Extraction (aHash + Physics) ============

export interface ImageFeatures {
  hash: string;
  physics: PhysicsParams;
}

/**
 * Extract both aHash and image-derived physics parameters from one image load.
 * Physics proxies are derived from pixel statistics of the ultrasound image:
 *   DR   = stdDev(gray)         — Dynamic Range: pixel intensity spread
 *   Gain = mean(gray)           — Gain: overall brightness level
 *   Freq = laplacianEnergy      — Frequency: high-freq content via 3x3 Laplacian
 *   MI   = DR / (Gain + 1)     — Mechanical Index proxy: contrast-to-brightness ratio
 */
export const computeImageFeatures = async (imageUrl: string): Promise<ImageFeatures> => {
  const img = new Image();
  img.crossOrigin = 'anonymous';
  img.src = imageUrl;
  await new Promise<void>((resolve, reject) => {
    img.onload = () => resolve();
    img.onerror = () => reject(new Error('image load failed'));
  });

  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('no canvas ctx');

  // --- aHash: 8x8 grayscale ---
  canvas.width = 8;
  canvas.height = 8;
  ctx.drawImage(img, 0, 0, 8, 8);
  const smallData = ctx.getImageData(0, 0, 8, 8).data;
  const smallGray: number[] = [];
  for (let i = 0; i < smallData.length; i += 4) {
    smallGray.push(0.299 * smallData[i] + 0.587 * smallData[i + 1] + 0.114 * smallData[i + 2]);
  }
  const avg = smallGray.reduce((a, b) => a + b, 0) / smallGray.length;
  const hash = smallGray.map(v => (v >= avg ? '1' : '0')).join('');

  // --- Physics: derived from downscaled image (64x64 for performance) ---
  const pw = 64;
  const ph = 64;
  canvas.width = pw;
  canvas.height = ph;
  ctx.drawImage(img, 0, 0, pw, ph);
  const fullData = ctx.getImageData(0, 0, pw, ph).data;
  const gray: number[] = [];
  for (let i = 0; i < fullData.length; i += 4) {
    gray.push(0.299 * fullData[i] + 0.587 * fullData[i + 1] + 0.114 * fullData[i + 2]);
  }

  // Gain: mean pixel intensity
  const Gain = gray.reduce((a, b) => a + b, 0) / gray.length;

  // DR: standard deviation of pixel intensities
  const variance = gray.reduce((acc, v) => acc + (v - Gain) ** 2, 0) / gray.length;
  const DR = Math.sqrt(variance);

  // Freq: Laplacian energy (3x3 kernel: [0,-1,0; -1,4,-1; 0,-1,0])
  let lapSum = 0;
  let lapCount = 0;
  for (let y = 1; y < ph - 1; y++) {
    for (let x = 1; x < pw - 1; x++) {
      const idx = y * pw + x;
      const lap = 4 * gray[idx]
        - gray[(y - 1) * pw + x]
        - gray[(y + 1) * pw + x]
        - gray[y * pw + (x - 1)]
        - gray[y * pw + (x + 1)];
      lapSum += Math.abs(lap);
      lapCount++;
    }
  }
  const Freq = lapCount > 0 ? lapSum / lapCount : 0;

  // MI: contrast-to-brightness ratio
  const MI = DR / (Gain + 1);

  return {
    hash,
    physics: { DR: Math.round(DR * 100) / 100, Gain: Math.round(Gain * 100) / 100, Freq: Math.round(Freq * 100) / 100, MI: Math.round(MI * 1000) / 1000 },
  };
};

/** Compute 64-bit average hash from image URL (backward-compatible wrapper) */
export const computeAHash = async (imageUrl: string): Promise<string> => {
  const features = await computeImageFeatures(imageUrl);
  return features.hash;
};

/** Hamming distance between two binary hash strings */
export const hammingDistance = (a: string, b: string): number => {
  let d = 0;
  for (let i = 0; i < Math.min(a.length, b.length); i++) {
    if (a[i] !== b[i]) d++;
  }
  return d + Math.abs(a.length - b.length);
};

/** Texture similarity from two aHash strings [0,1] */
export const textureSimilarity = (hashA: string, hashB: string): number => {
  return clamp01(1 - hammingDistance(hashA, hashB) / 64);
};

// ============ Semantic Similarity (Concept Features) ============

/**
 * Compare concept features between two patients.
 * Returns null if neither patient has concept_features.
 */
export const semanticSimilarity = (a: Patient, b: Patient): number | null => {
  const aHas = !!a.clinical?.concept_features;
  const bHas = !!b.clinical?.concept_features;
  if (!aHas && !bHas) return null;

  const va = getConceptStateFromPatient(a);
  const vb = getConceptStateFromPatient(b);
  const numA = [va.c1, va.c2, va.c3, va.c4, va.c5, va.c6, va.c7];
  const numB = [vb.c1, vb.c2, vb.c3, vb.c4, vb.c5, vb.c6, vb.c7];
  const dNum = numA.reduce((acc, v, i) => acc + Math.abs(v - numB[i]) / 100, 0) / numA.length;
  const dLauren = va.lauren === vb.lauren ? 0 : 1;
  const dDiff = va.differentiation === vb.differentiation ? 0 : 1;
  const d = 0.7 * dNum + 0.2 * dLauren + 0.1 * dDiff;
  return clamp01(1 - d);
};

// ============ Shape Similarity (Tumor Dimensions) ============

/**
 * Compare tumor dimensions between two patients.
 * Falls back to seeded pseudo-random if measurements are missing.
 */
export const shapeSimilarity = (a: Patient, b: Patient): number => {
  const ta = a.clinical?.tumorSize;
  const tb = b.clinical?.tumorSize;
  if (ta?.length && ta?.thickness && tb?.length && tb?.thickness) {
    const lenDiff = Math.abs(ta.length - tb.length) / Math.max(ta.length, tb.length);
    const thkDiff = Math.abs(ta.thickness - tb.thickness) / Math.max(ta.thickness, tb.thickness);
    return clamp01(1 - (0.5 * lenDiff + 0.5 * thkDiff));
  }
  const prior = 0.65 + (seededRand(`${a.id}|${b.id}|shape`) - 0.5) * 0.2;
  return clamp01(prior);
};

// ============ Physics Similarity (Image-Derived Parameters) ============

/**
 * Compare image-derived physics parameters.
 * Scale denominators tuned for pixel-statistics ranges:
 *   DR (stdDev): typical range 20-80, denominator 30
 *   Gain (mean): typical range 50-200, denominator 50
 *   Freq (laplacian): typical range 5-30, denominator 10
 *   MI (DR/Gain): typical range 0.1-1.0, denominator 0.5
 * Returns null if either set is completely missing.
 */
export const physicsSimilarity = (
  pa: PhysicsParams | null,
  pb: PhysicsParams | null
): number | null => {
  if (!pa || !pb) return null;
  const parts: number[] = [];
  if (pa.DR != null && pb.DR != null) parts.push(Math.exp(-Math.abs(pa.DR - pb.DR) / 30));
  if (pa.Gain != null && pb.Gain != null) parts.push(Math.exp(-Math.abs(pa.Gain - pb.Gain) / 50));
  if (pa.Freq != null && pb.Freq != null)
    parts.push(Math.exp(-Math.abs(Number(pa.Freq) - Number(pb.Freq)) / 10));
  if (pa.MI != null && pb.MI != null) parts.push(Math.exp(-Math.abs(pa.MI - pb.MI) / 0.5));
  if (!parts.length) return null;
  return clamp01(parts.reduce((a, b) => a + b, 0) / parts.length);
};

// ============ Score Fusion ============

/**
 * Fuse multiple dimension scores with weights.
 * Handles missing dimensions by redistributing weights.
 */
export const fuseScores = (
  scores: DimensionScore[],
  jitterKey?: string
): number => {
  if (!scores.length) return 0;

  // Use fixed total weight (1.0) instead of sum of available weights.
  // This prevents cases with fewer channels (e.g., vector-only) from being
  // inflated to unfairly high scores through weight redistribution.
  const TOTAL_WEIGHT = 1.0;
  let total = scores.reduce((a, x) => a + x.value * x.weight, 0) / TOTAL_WEIGHT;

  // Small stable jitter to avoid ties and perfect 100%
  if (jitterKey) {
    const jitter = (seededRand(jitterKey) - 0.5) * 0.04;
    total = clamp01(total + jitter);
  }
  total = Math.min(total, 0.98);
  return total;
};

// ============ Display Helpers ============

export function formatDelta(a?: number | null, b?: number | null): string {
  if (a == null || b == null) return '—';
  const d = a - b;
  const sign = d > 0 ? '+' : '';
  return `${sign}${Math.round(d)}`;
}

export function isCpsPositive(value?: string): boolean {
  if (!value) return false;
  const cleaned = value.toString().replace(/%/g, '').trim();
  const num = parseFloat(cleaned);
  if (Number.isFinite(num)) return num >= 1;
  return cleaned.includes('+');
}
