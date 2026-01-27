import { z } from 'zod';

// ConceptState Schema - 概念状态验证
export const ConceptStateSchema = z.object({
  c1: z.number().min(0).max(100).describe('Ki-67 proliferation index surrogate (0-100)'),
  c2: z.number().min(0).max(100).describe('CPS (combined positive score) surrogate (0-100)'),
  c3: z.number().min(0).max(100).describe('PD-1 expression surrogate (0-100)'),
  c4: z.number().min(0).max(100).describe('FoxP3 / immune regulation surrogate (0-100)'),
  c5: z.number().min(0).max(100).describe('CD3 density (0-100)'),
  c6: z.number().min(0).max(100).describe('CD4 density (0-100)'),
  c7: z.number().min(0).max(100).describe('CD8 density (0-100)'),
  differentiation: z.number().min(1).max(5).describe('1=Well, 2=Mod, 3=Mod-Poor, 4=Poor, 5=Unknown'),
  lauren: z.number().min(0).max(4).describe('1=Intestinal, 0=Diffuse, 4=Unknown'),
  vascularInvasion: z.number().min(0).max(1).describe('0=No, 1=Yes'),
  neuralInvasion: z.number().min(0).max(1).describe('0=No, 1=Yes'),
});

// ConceptFeatures Schema
export const ConceptFeaturesSchema = z.object({
  ki67: z.string().optional(),
  cps: z.string().optional(),
  pd1: z.string().optional(),
  foxp3: z.string().optional(),
  cd3: z.string().optional(),
  cd4: z.string().optional(),
  cd8: z.string().optional(),
  vascular: z.string().optional(),
  neural: z.string().optional(),
  differentiation: z.string().optional(),
  lauren: z.string().optional(),
});

// ClinicalData Schema
export const ClinicalDataSchema = z.object({
  age: z.number().min(0).max(120).nullable(),
  sex: z.string(),
  tumorSize: z.object({
    length: z.number().min(0).nullable(),
    thickness: z.number().min(0).nullable(),
  }),
  location: z.string(),
  biomarkers: z.object({
    cea: z.number().min(0).nullable(),
    ca199: z.number().min(0).nullable(),
    cea_positive: z.boolean(),
    ca199_positive: z.boolean(),
  }),
  pathology: z.object({
    type: z.string(),
    differentiation: z.string(),
    lauren: z.string(),
    pT: z.string(),
    pN: z.string(),
    pM: z.string(),
    pStage: z.string(),
  }),
  concept_features: ConceptFeaturesSchema.optional(),
});

// VideoInfo Schema
export const VideoInfoSchema = z.object({
  url: z.string().url(),
  filename: z.string(),
  treatment: z.enum(['direct_surgery', 'neoadjuvant', 'clinical_inference']),
  water_filled: z.boolean(),
  is_segmented: z.boolean().optional(),
});

// Patient Schema - 患者数据验证
export const PatientSchema = z.object({
  id: z.string().min(1, 'Patient ID is required'),
  id_short: z.string().min(1, 'Short ID is required'),
  patient_id: z.string().min(1, 'Patient ID for matching is required'),
  group: z.string(),
  phase: z.string(),
  image_url: z.string().url('Invalid image URL'),
  overlay_url: z.string().url('Invalid overlay URL'),
  overlay_transparent_url: z.string().url().optional(),
  json_url: z.string().url('Invalid JSON URL'),
  clinical: ClinicalDataSchema.optional(),
  video_urls: z.array(VideoInfoSchema).optional(),
});

// API Response Schema - GET /api/patients 的返回数据验证
export const PatientsResponseSchema = z.array(PatientSchema);

// Helper function to validate and parse patient data
export function validatePatient(data: unknown) {
  return PatientSchema.parse(data);
}

// Helper function to safely validate patient data (returns null on error)
export function safeValidatePatient(data: unknown) {
  const result = PatientSchema.safeParse(data);
  if (result.success) {
    return result.data;
  }
  console.error('Patient validation failed:', result.error.issues);
  return null;
}

// Helper function to validate patients array
export function validatePatientsArray(data: unknown) {
  return PatientsResponseSchema.parse(data);
}

// Helper function to safely validate patients array
export function safeValidatePatientsArray(data: unknown) {
  const result = PatientsResponseSchema.safeParse(data);
  if (result.success) {
    return result.data;
  }
  console.error('Patients array validation failed:', result.error.issues);
  return null;
}

// TypeScript type inference from Zod schemas
export type ConceptStateInput = z.infer<typeof ConceptStateSchema>;
export type ClinicalDataInput = z.infer<typeof ClinicalDataSchema>;
export type PatientInput = z.infer<typeof PatientSchema>;
