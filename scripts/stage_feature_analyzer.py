import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Add parent directory to Python path
sys.path.insert(0, str(Path(__file__).parent.parent))

from api.similarity_retrieval import (
    _texture_vector, _morphology_vector, _physical_vector,
    _ImageFeatureExtractor, find_student2019_images, find_student2019_annotation,
    find_patient_images, find_annotation_path
)

def load_clinical_data(json_path: str) -> Dict[str, Dict]:
    """Load clinical data from JSON file."""
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def get_patient_stage(patient_data: Dict) -> Optional[str]:
    """Get patient's T stage from clinical data."""
    pathology = patient_data.get('pathology', {})
    return pathology.get('pT')

def extract_features_by_stage(clinical_json_path: str) -> Dict[str, Dict[str, List[np.ndarray]]]:
    """Extract image features grouped by T stage."""
    # Load clinical data
    clinical_data = load_clinical_data(clinical_json_path)
    
    # Initialize feature extractor
    try:
        extractor = _ImageFeatureExtractor()
    except Exception as e:
        print(f"Error initializing feature extractor: {e}")
        return {}
    
    # Group features by stage
    stage_features = {}
    
    for patient_id, patient_info in clinical_data.items():
        stage = get_patient_stage(patient_info)
        if not stage:
            continue
        
        if stage not in stage_features:
            stage_features[stage] = {
                'texture': [],
                'morphology': [],
                'physical': []
            }
        
        # Get tumor size
        tumor_size = patient_info.get('tumorSize', {})
        tumor_length = float(tumor_size.get('length', 0.0) or 0.0)
        tumor_thickness = float(tumor_size.get('thickness', 0.0) or 0.0)
        
        # Extract features from images
        try:
            for gray, mask, img_name, tl, tt in extractor.iter_image_features(
                patient_id, tumor_length=tumor_length, tumor_thickness=tumor_thickness
            ):
                # Extract features
                texture = _texture_vector(gray, mask)
                morphology = _morphology_vector(mask)
                physical = _physical_vector(gray, mask, tumor_length=tl, tumor_thickness=tt)
                
                # Add to stage group
                stage_features[stage]['texture'].append(texture)
                stage_features[stage]['morphology'].append(morphology)
                stage_features[stage]['physical'].append(physical)
        except Exception as e:
            print(f"Error processing patient {patient_id}: {e}")
            continue
    
    return stage_features

def save_features(stage_features: Dict[str, Dict[str, List[np.ndarray]]], output_dir: str):
    """Save extracted features to files."""
    os.makedirs(output_dir, exist_ok=True)
    
    for stage, features in stage_features.items():
        stage_dir = os.path.join(output_dir, stage)
        os.makedirs(stage_dir, exist_ok=True)
        
        for feature_type, feature_list in features.items():
            if feature_list:
                # Convert to numpy array and save
                feature_array = np.array(feature_list)
                np.save(os.path.join(stage_dir, f'{feature_type}.npy'), feature_array)
                print(f"Saved {feature_type} features for stage {stage}: shape={feature_array.shape}")

def visualize_features(stage_features: Dict[str, Dict[str, List[np.ndarray]]], output_dir: str):
    """Visualize features by stage."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Feature names and descriptions
    feature_info = {
        'texture': {
            'name': 'Texture Features',
            'labels': ['Mean', 'Variance', 'Entropy', 'Contrast', 'Correlation', 'Energy'],
            'color': 'Blues'
        },
        'morphology': {
            'name': 'Morphology Features',
            'labels': ['Aspect Ratio', 'Circularity', 'Irregularity', 'Solidity', 'Size'],
            'color': 'Greens'
        },
        'physical': {
            'name': 'Physical Features',
            'labels': ['Echo Category', 'Echo Difference', 'Inside Mean', 'Length', 'Thickness'],
            'color': 'Oranges'
        }
    }
    
    for feature_type, info in feature_info.items():
        plt.figure(figsize=(15, 10))
        
        # Get all stages and their features
        stages = sorted(stage_features.keys())
        if not stages:
            continue
        
        # Determine number of subplots
        num_features = len(info['labels'])
        num_cols = 2
        num_rows = (num_features + num_cols - 1) // num_cols
        
        # Create subplots
        for i, feature_name in enumerate(info['labels']):
            ax = plt.subplot(num_rows, num_cols, i + 1)
            
            # Collect data for each stage
            data = []
            stage_labels = []
            
            for stage in stages:
                features = stage_features[stage][feature_type]
                if features:
                    feature_values = [f[i] for f in features]
                    data.append(feature_values)
                    stage_labels.append(stage)
            
            # Create box plot
            if data:
                box = ax.boxplot(data, labels=stage_labels, patch_artist=True)
                
                # Color boxes
                colors = sns.color_palette(info['color'], len(stage_labels))
                for patch, color in zip(box['boxes'], colors):
                    patch.set_facecolor(color)
                
                ax.set_title(feature_name)
                ax.set_ylabel('Value')
                # 自动调整上下界，留出一些空间
                all_data = [item for sublist in data for item in sublist]
                if all_data:
                    min_val = min(all_data)
                    max_val = max(all_data)
                    padding = (max_val - min_val) * 0.1 if max_val > min_val else 0.1
                    ax.set_ylim(min_val - padding, max_val + padding)
                else:
                    ax.set_ylim(0, 1)
                ax.grid(True, alpha=0.3)
        
        plt.suptitle(info['name'], fontsize=16, y=0.95)
        plt.tight_layout(rect=[0, 0, 1, 0.92])
        
        # Save plot
        output_path = os.path.join(output_dir, f'{feature_type}_features.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved visualization: {output_path}")
        plt.close()

def main():
    """Main function."""
    # Default paths
    clinical_json_path = str(Path(__file__).parent.parent / 'gastric-scan-next' / 'data' / 'clinical_data_2019.json')
    output_dir = str(Path(__file__).parent.parent / 'data' / 'stage_features')
    
    # Extract features by stage
    print(f"Extracting features from clinical data: {clinical_json_path}")
    stage_features = extract_features_by_stage(clinical_json_path)
    
    if not stage_features:
        print("No features extracted. Exiting.")
        return
    
    # Save features
    print(f"Saving features to: {output_dir}")
    save_features(stage_features, output_dir)
    
    # Visualize features
    print("Generating visualizations...")
    visualize_features(stage_features, output_dir)
    
    print("Done!")

if __name__ == '__main__':
    main()