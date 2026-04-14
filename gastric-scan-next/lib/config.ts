import path from 'path';

// Dataset Roots
// NOTE: 2025 数据集目前在独立目录 Gastric_Cancer_Dataset_Cropped 下
export const DATASET_2025_ROOT = path.resolve(process.cwd(), '../Gastric_Cancer_Dataset_Cropped');
export const DATASET_2025_CROPPED_ROOT = path.resolve(process.cwd(), '../Gastric_Cancer_Dataset_Cropped');

// Legacy / default roots (older naming)
export const DATASET_ORIGINAL_ROOT = path.resolve(process.cwd(), '../Gastric_Cancer_Dataset');
export const DATASET_CROPPED_ROOT = path.resolve(process.cwd(), '../Gastric_Cancer_Dataset_Cropped');
// 2019 数据在本仓库根目录的 student_package_2019 / Gastric_Cancer_Dataset_2019_nac 下（带 original_images/roi_images 子目录）
export const DATASET_2019_SURGERY_ROOT = path.resolve(process.cwd(), '../student_package_2019');
export const DATASET_2019_NAC_ROOT = path.resolve(process.cwd(), '../Gastric_Cancer_Dataset_2019_nac');

// 2024 数据集目录（如果未来补齐，可保持此处配置）
export const DATASET_2024_CROPPED_ROOT = path.resolve(process.cwd(), '../Gastric_Cancer_Dataset_2024_Cropped');
export const DATASET_2024_NAC_ROOT = path.resolve(process.cwd(), '../Gastric_Cancer_Dataset_2024_nac');
export const DATASET_2024_SURGERY_ROOT = path.resolve(process.cwd(), '../Gastric_Cancer_Dataset_2024');

export type DatasetType = 'original' | 'cropped';
export type CohortYear = '2019' | '2024' | '2025';
export type TreatmentType = 'surgery' | 'nac'; // surgery: 直接手术, nac: 新辅助治疗

export function getDatasetPaths(dataset: DatasetType, cohortYear: CohortYear = '2025', treatmentType: TreatmentType = 'surgery') {
  // 新辅助治疗数据路径
  if (treatmentType === 'nac') {
    if (cohortYear === '2019') {
      const root = DATASET_2019_NAC_ROOT;
      return {
        root,
        images: path.join(root, dataset === 'cropped' ? 'roi_images' : 'original_images'),
        overlays: path.join(root, 'overlays'),
        overlaysTransparent: path.join(root, 'lymph_node_analysis'),
        annotations: path.join(root, 'annotations'),
      };
    }
    if (cohortYear === '2024') {
      const root = DATASET_2024_NAC_ROOT;
      return {
        root,
        images: path.join(root, 'images'),
        overlays: path.join(root, 'overlays'),
        overlaysTransparent: path.join(root, 'lymph_node_analysis'),
        annotations: path.join(root, 'annotations'),
      };
    }
    if (cohortYear === '2025') {
      // 2025 年 NAC / Surgery 都在 Gastric_Cancer_Dataset_2025 目录下（按文件名前缀区分 Chemo_/Surgery_）
      const root = dataset === 'cropped' ? DATASET_2025_CROPPED_ROOT : DATASET_2025_ROOT;
      return {
        root,
        images: path.join(root, 'images'),
        overlays: path.join(root, 'overlays'),
        overlaysTransparent: path.join(root, 'lymph_node_analysis'),
        annotations: path.join(root, 'annotations'),
      };
    }
  }
  
  // 直接手术数据路径
  if (cohortYear === '2019') {
    const root = DATASET_2019_SURGERY_ROOT;
    return {
      root,
      images: path.join(root, dataset === 'cropped' ? 'roi_images' : 'original_images'),
      overlays: path.join(root, 'overlays'),
      overlaysTransparent: path.join(root, 'lymph_node_analysis'),
      annotations: path.join(root, 'annotations'),
    };
  }
  
  if (cohortYear === '2024') {
    const root = dataset === 'cropped' ? DATASET_2024_CROPPED_ROOT : DATASET_2024_SURGERY_ROOT;
    return {
      root,
      images: path.join(root, 'images'),
      overlays: path.join(root, 'overlays'),
      overlaysTransparent: path.join(root, 'lymph_node_analysis'),
      annotations: path.join(root, 'annotations'),
    };
  }
  
  // 2025年数据路径（默认）
  const root = dataset === 'cropped' ? DATASET_2025_CROPPED_ROOT : DATASET_2025_ROOT;
  return {
    root,
    images: path.join(root, 'images'),
    overlays: path.join(root, 'overlays'),
    overlaysTransparent: path.join(root, 'lymph_node_analysis'),
    annotations: path.join(root, 'annotations'),
  };
}

export function getClinicalDataPath(cohortYear: CohortYear = '2025', treatmentType: TreatmentType = 'surgery'): string {
  // 新辅助治疗临床数据路径
  if (treatmentType === 'nac') {
    if (cohortYear === '2019') {
      return path.join(process.cwd(), 'data', 'clinical_data_2019_nac.json');
    }
    if (cohortYear === '2024') {
      return path.join(process.cwd(), 'data', 'clinical_data_2024_nac.json');
    }
  }
  
  // 直接手术临床数据路径
  if (cohortYear === '2019') {
    return path.join(process.cwd(), 'data', 'clinical_data_2019.json');
  }
  if (cohortYear === '2024') {
    return path.join(process.cwd(), 'data', 'clinical_data_2024.json');
  }
  return path.join(process.cwd(), 'data', 'clinical_data.json');
}
