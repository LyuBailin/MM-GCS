import { CohortYear, DatasetType, TreatmentType, getClinicalDataPath, getDatasetPaths } from '@/lib/config';
import { safeValidatePatientsArray } from '@/lib/schemas';
import fs from 'fs';
import { NextRequest, NextResponse } from 'next/server';
import path from 'path';

function toPosixPath(p: string) {
  return p.split(path.sep).join('/');
}

function listFilesRecursive(dir: string, extensionLower: string): string[] {
  const results: string[] = [];
  if (!fs.existsSync(dir)) return results;

  const walk = (currentDir: string) => {
    const entries = fs.readdirSync(currentDir, { withFileTypes: true });
    for (const entry of entries) {
      const fullPath = path.join(currentDir, entry.name);
      if (entry.isDirectory()) {
        walk(fullPath);
        continue;
      }
      if (entry.isFile() && entry.name.toLowerCase().endsWith(extensionLower)) {
        results.push(toPosixPath(path.relative(dir, fullPath)));
      }
    }
  };

  walk(dir);
  return results;
}

function encodePathSegments(posixRelativePath: string) {
  return posixRelativePath.split('/').map(encodeURIComponent).join('/');
}

// Video index cache
const videoIndexCache: Record<string, any[]> | null = null;
const videoIndexLoadTime = 0;
const VIDEO_INDEX_CACHE_TTL = 60000; // 1 minute

function loadVideoIndex(): Record<string, any[]> {
  const videoIndex: Record<string, any[]> = {};
  const videoDirs = [
    { path: path.join(process.cwd(), 'public/videos/direct_surgery'), treatment: 'direct_surgery', waterFilled: false },
    { path: path.join(process.cwd(), 'public/videos/direct_surgery/water_filled'), treatment: 'direct_surgery', waterFilled: true },
    { path: path.join(process.cwd(), 'public/videos/neoadjuvant'), treatment: 'neoadjuvant', waterFilled: false },
    { path: path.join(process.cwd(), 'public/videos/neoadjuvant/water_filled'), treatment: 'neoadjuvant', waterFilled: true },
    { path: path.join(process.cwd(), 'public/videos/clinical_inference'), treatment: 'clinical_inference', waterFilled: false },
  ];
  
  for (const dir of videoDirs) {
    if (!fs.existsSync(dir.path)) continue;
    
    const files = fs.readdirSync(dir.path).filter(f => f.endsWith('.mp4'));
    for (const file of files) {
      // Extract patient ID: 
      // "1048931-1.mp4" -> "1048931"
      // "CLINICAL_Z0141756.mp4" -> "Z0141756"
      // "CLINICAL_1436640-2.mp4" -> "1436640"
      
      let patientId = "";
      // Handle CLINICAL_ID format
      if (file.startsWith('CLINICAL_')) {
        const match = file.match(/CLINICAL_([A-Z0-9]+)/i);
        if (match) patientId = match[1];
      } else {
        // Handle ID-X or ID format
        const match = file.match(/^([A-Z0-9]+)/i);
        if (match) patientId = match[1];
      }
      
      if (!patientId) continue;
      
      // Ensure we only use the base ID if there's a dash or underscore
      const basePatientId = patientId.split(/[-_]/)[0];
      
      if (!videoIndex[basePatientId]) {
        videoIndex[basePatientId] = [];
      }
      
      const relativePath = dir.path.includes('water_filled')
        ? `/videos/${dir.treatment}/water_filled/${file}`
        : `/videos/${dir.treatment}/${file}`;
      
      const isSegmented = file.toLowerCase().includes('segmented') || file.toLowerCase().includes('ultimate') || dir.treatment === 'clinical_inference';
      
      videoIndex[basePatientId].push({
        url: relativePath,
        filename: file,
        treatment: dir.treatment,
        water_filled: dir.waterFilled,
        is_segmented: isSegmented
      });
    }
  }
  
  // Sort videos for each patient
  for (const patientId in videoIndex) {
    videoIndex[patientId].sort((a, b) => a.filename.localeCompare(b.filename));
  }
  
  return videoIndex;
}

export async function GET(request: NextRequest) {
  try {
    const { searchParams } = new URL(request.url);
    const datasetParam = searchParams.get('dataset');
    const cohortYearParam = searchParams.get('cohort') || '2025';
    const treatmentTypeParam = searchParams.get('treatment') || 'surgery';
    const dataset: DatasetType = (datasetParam === 'cropped') ? 'cropped' : 'original';
    const cohortYear: CohortYear = (cohortYearParam === '2019') ? '2019' : (cohortYearParam === '2024') ? '2024' : '2025';
    const treatmentType: TreatmentType = (treatmentTypeParam === 'nac') ? 'nac' : 'surgery';

    const paths = getDatasetPaths(dataset, cohortYear, treatmentType);

    if (!fs.existsSync(paths.images)) {
      // 某些 cohort 在本环境可能没有落地数据目录（例如 2024）。
      // 为了避免前端被 404 打断，返回空数组即可。
      return NextResponse.json([]);
    }

    // Load Clinical Data based on cohort year and treatment type
    let clinicalData: Record<string, any> = {};
    try {
        const clinicalDataPath = getClinicalDataPath(cohortYear, treatmentType);
        if (fs.existsSync(clinicalDataPath)) {
            const fileContent = fs.readFileSync(clinicalDataPath, 'utf-8');
            clinicalData = JSON.parse(fileContent);
        }
    } catch (e) {
        console.warn("Failed to load clinical data", e);
    }

    const jpgFiles = listFilesRecursive(paths.images, '.jpg');

    // Filter files based on treatment type for 2025
    let filteredFiles = jpgFiles;
    if (cohortYear === '2025') {
      if (treatmentType === 'nac') {
        // Only include Chemo files for NAC
        filteredFiles = jpgFiles.filter(f => path.basename(f).startsWith('Chemo_'));
      } else {
        // Only include Surgery files for surgery
        filteredFiles = jpgFiles.filter(f => path.basename(f).startsWith('Surgery_'));
      }
    }

    // Get lists of available overlay files to validate URLs
    const availableOverlays = new Set<string>();
    const availableTransparentOverlays = new Set<string>();
    const availableAnnotations = new Set<string>();

    try {
        if (fs.existsSync(paths.overlays)) {
            listFilesRecursive(paths.overlays, '.jpg').forEach(f => availableOverlays.add(f));
        }
    } catch (e) { console.warn("Failed to list overlays directory", e); }

    try {
        if (fs.existsSync(paths.overlaysTransparent)) {
            listFilesRecursive(paths.overlaysTransparent, '.jpg').forEach(f => availableTransparentOverlays.add(f));
        }
    } catch (e) { console.warn("Failed to list transparent overlays directory", e); }
    
    try {
        if (fs.existsSync(paths.annotations)) {
            listFilesRecursive(paths.annotations, '.json').forEach(f => availableAnnotations.add(f));
        }
    } catch (e) { console.warn("Failed to list annotations directory", e); }

    // Load video index
    const videoIndex = loadVideoIndex();

    const patients = filteredFiles.map(relativeFilename => {
      const filename = toPosixPath(relativeFilename);
      const baseFilename = path.basename(filename);
      // Filename format for 2025: Group_Phase_PatientID.jpg or Group_Phase_PatientID (X).jpg
      // Filename format for 2019: Surgery_2019_1-1-2(13).jpg
      const nameParts = baseFilename.split('_');
      let group = nameParts[0] || "Unknown";
      let phase = nameParts.length > 1 ? nameParts[1] : "Unknown";
      let pureId = "";
      
      if (cohortYear === '2019' || cohortYear === '2024') {
          // 2019/2024 可能有两种命名：
          // 1) legacy: Surgery_2019_1-800-6.jpg / NAC_2019_1-437-1.jpg
          // 2) student package: T1/GC2019-280_05.jpg （目录名是分期桶）
          group = treatmentType === 'nac' ? "NAC" : "Surgery";
          const dirName = path.posix.dirname(filename);
          const phaseCandidate = dirName && dirName !== '.' ? dirName.split('/')[0] : '';
          phase = /^T\d/i.test(phaseCandidate) ? phaseCandidate : cohortYear;

          // Legacy naming
          if (nameParts[0] === 'NAC' || nameParts[0] === 'Surgery') {
            let idPart = nameParts.length > 2 ? nameParts.slice(2).join('_') : nameParts[nameParts.length - 1];
            idPart = idPart.replace(/\.jpg$/i, '');
            idPart = idPart.replace(/\([^)]*\)/g, '');
            const parts = idPart.split('-');
            if (parts.length >= 3) {
              pureId = parts[1];
            } else if (parts.length === 2) {
              pureId = parts[0];
            } else {
              pureId = parts[0];
            }
          } else {
            // Student package naming: GC2019-280_05.jpg -> 280
            const m = baseFilename.match(/GC\d{4}-(\d+)/i);
            if (m) {
              // Normalize to match clinical JSON keys (no leading zeros): "001" -> "1"
              pureId = String(parseInt(m[1], 10));
            } else {
              const fallback = baseFilename.replace(/\.jpg$/i, '').replace(/\([^)]*\)/g, '');
              pureId = fallback;
            }
          }
      } else {
          // 2025年格式: Group_Phase_PatientID.jpg
          // Group可能是 "Chemo" (NAC) 或 "Surgery" (直接手术)
          // 判断是直接手术还是新辅助治疗
          if (nameParts[0] === 'Chemo') {
              group = "NAC";
          } else if (nameParts[0] === 'Surgery') {
              group = "Surgery";
          }
          
          // Extract Patient ID
          // Last part: "1452405.jpg" or "1452405 (3).jpg"
          let lastPart = nameParts.length > 2 ? nameParts.slice(2).join('_') : nameParts[nameParts.length-1];
          // Remove extension
          lastPart = lastPart.replace(/\.jpg$/i, ''); // "1452405" or "1452405 (3)"
          
          // Clean up brackets for ID matching: "1452405 (3)" -> "1452405"
          const patientIdMatch = lastPart.match(/^(\d+)/);
          pureId = patientIdMatch ? patientIdMatch[1] : lastPart;
      }
      
      // Encode filename for URL (handle special characters like parentheses)
      const encodedFilename = encodePathSegments(filename);
      
      // Determine overlay filenames
      // Try exact case replacement first
      const overlayFilename = filename.replace(/\.jpg$/i, "_overlay.jpg");
      // If not found, try case-insensitive replacement if needed, or just stick to standard naming convention
      
      const encodedOverlayFilename = encodePathSegments(overlayFilename);
      const jsonFilename = filename.replace(/\.jpg$/i, ".json");
      const encodedJsonFilename = encodePathSegments(jsonFilename);
      
      // Check file existence
      const hasOverlay = availableOverlays.has(overlayFilename);
      const hasTransparentOverlay = availableTransparentOverlays.has(overlayFilename);
      const hasAnnotation = availableAnnotations.has(jsonFilename);

      // Get videos for this patient
      const videos = videoIndex[pureId] || [];

      return {
        id: filename,
        id_short: baseFilename.replace(/\.jpg$/i, ""),
        patient_id: pureId,
        group,
        phase,
        // New URL format: /api/images/[dataset]/[type]/[filename]?cohort=[year]&treatment=[type]
        image_url: `/api/images/${dataset}/images/${encodedFilename}?cohort=${cohortYear}&treatment=${treatmentType}`,
        overlay_url: hasOverlay ? `/api/images/${dataset}/overlays/${encodedOverlayFilename}?cohort=${cohortYear}&treatment=${treatmentType}` : "",
        overlay_transparent_url: hasTransparentOverlay ? `/api/images/${dataset}/lymph_node_analysis/${encodedOverlayFilename}?cohort=${cohortYear}&treatment=${treatmentType}` : "",
        json_url: hasAnnotation ? `/api/images/${dataset}/annotations/${encodedJsonFilename}?cohort=${cohortYear}&treatment=${treatmentType}` : "",
        clinical: clinicalData[pureId] || null,
        video_urls: videos.length > 0 ? videos : undefined
      };
    });

    // Sort patients: Priority to those with clinical data, then by ID
    patients.sort((a, b) => {
      // 1. Clinical data presence
      const hasClinicalA = !!a.clinical;
      const hasClinicalB = !!b.clinical;

      if (hasClinicalA && !hasClinicalB) return -1;
      if (!hasClinicalA && hasClinicalB) return 1;

      // 2. Sort by ID
      return a.id.localeCompare(b.id, undefined, { numeric: true, sensitivity: 'base' });
    });

    // 验证数据格式是否正确（开发环境）
    if (process.env.NODE_ENV === 'development') {
      const validatedPatients = safeValidatePatientsArray(patients);
      if (!validatedPatients) {
        console.warn('Patient data validation failed, but returning anyway');
      }
    }

    return NextResponse.json(patients);
  } catch (error) {
    console.error("Error reading patients:", error);
    return NextResponse.json({ error: 'Internal Server Error' }, { status: 500 });
  }
}
