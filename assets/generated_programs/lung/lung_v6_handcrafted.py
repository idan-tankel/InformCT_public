# Git head hash: d010d9ce95cf7fb1522a0a4ae2e3ca83d9dc9656

import os
import pandas as pd
import json
import argparse
import numpy as np
import nibabel as nib
from scipy.ndimage import label
from typing import List, Dict, Any
from core.integrations.visual_question_answering.CTAbdomenVLM import MerlinCTAbdomenVLM
from core.integrations.mass_segmentation import get_mass_segmentations

def split_masks(mass_segmentation: np.ndarray) -> List[np.ndarray]:
    labeled_array, num_features = label(mass_segmentation)
    individual_masks = [(labeled_array == tumor_label) for tumor_label in range(1, num_features + 1)]
    return individual_masks

def calculate_mass_size_cm(mask: np.ndarray, voxel_spacing: List[float]) -> float:
    voxel_volume = np.prod(voxel_spacing)
    tumor_volume_voxels = np.sum(mask)
    tumor_volume = tumor_volume_voxels * voxel_volume
    radius_mm = (3 * tumor_volume / (4 * np.pi)) ** (1/3)
    return radius_mm

def is_high_risk(patient_info: Dict[str, Any]) -> bool:
    # Simulated patient risk factors for demo purposes
    risk_factors = ["Older age", "Heavy smoking", "Larger nodule size", "Irregular margins", "Upper lobe location"]
    return any(factor in patient_info['risk_factors'] for factor in risk_factors)

def determine_imaging_features_type(vlm, nii_file: str) -> str:
    benign_features = ["FINDINGS: sharp margin homogeneous low attenuation..."]
    suspicious_features = ["FINDINGS: ill-defined margins, heterogeneous density..."]
    flash_filling = ["Uniform hyperenhancement relative to hepatic parenchyma..."]

    questions = benign_features + suspicious_features + flash_filling
    imaging_similarities = vlm.image_text_matching(nifti_image_paths=[nii_file], questions=questions)
    similarities = [x.get("similarity") for x in imaging_similarities]
    max_index = np.argmax(similarities)
    
    if max_index < len(benign_features):
        return "benign"
    elif max_index < len(benign_features) + len(suspicious_features):
        return "suspicious"
    else:
        return "flash filling"

def run_diagnostic_pipeline(nii_file: str, output_folder: str, patient_info: Dict[str, Any]):
    # Load the scan
    image = nib.load(nii_file)
    
    # Simulate patient risk level since this info is not available in the raw scan
    patient_info['risk_level'] = "high" if is_high_risk(patient_info) else "low"
    
    # Segment the mass
    segmentation_results = get_mass_segmentations(nii_file, organ="lung")
    individual_masks = split_masks(segmentation_results.get("volume"))
    voxel_spacing = segmentation_results.get("segmentation").header.get_zooms()
    
    mass_sizes = [calculate_mass_size_cm(mask, voxel_spacing) for mask in individual_masks]
    largest_mass_size = max(mass_sizes) if mass_sizes else 0
    
    # Initialize VLM model
    vlm = MerlinCTAbdomenVLM()
    imaging_features_type = determine_imaging_features_type(vlm, nii_file)

    output = {
        "file_path": nii_file,
        "lesion_size": largest_mass_size,
        "background_risk": patient_info['risk_level'],
        "imaging_feature_type": imaging_features_type,
        # Additional factors and simulated decisions can be added here
    }
    
    # Apply the decision tree to determine the final recommendation
    if patient_info['risk_level'] == "high":
        # CORERCTION made by us
        if largest_mass_size < 2.5:
            output["final_recommendation"] = "Findings: NO MASS DETECTED ON CT; Decision: No further follow-up required."
        elif largest_mass_size < 6:
            output["final_recommendation"] = "No follow-up or CT at 12 months"
        elif 6 <= largest_mass_size <= 8:
            output["final_recommendation"] = "CT at 6-12 months; then at 18-24 months"
        else:
            output["final_recommendation"] = "CT at 3 months or PET/CT and/or tissue sampling"
    else:
        if largest_mass_size < 2.5:
            output["final_recommendation"] = "Findings: NO MASS DETECTED ON CT; Decision: No further follow-up required."
        # TODO correction made by us
        elif largest_mass_size < 6:
            output["final_recommendation"] = "No further workup"
        elif 6 <= largest_mass_size <= 8:
            output["final_recommendation"] = "CT at 6-12 months; then consider at 18-24 months"
        else:
            output["final_recommendation"] = "CT at 3 months or PET/CT and/or tissue sampling"

    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    result_file = os.path.join(output_folder, os.path.basename(nii_file).replace('.nii.gz', '.json'))
    if os.path.exists(result_file):
        mode = "a"
    else:
        mode = "w"
    with open(result_file, mode=mode) as f:
        json.dump(output, f, indent=4)
        f.write("\n")
    return output
    
def main(input_file: str, output_folder: str):
    with open(input_file, 'r') as f:
        nii_files = f.read().splitlines()
    
    # Simulate some patient information for demo purposes
    outputs = []
    for case_index, nii_file in enumerate(nii_files):
        os.makedirs(os.path.join(output_folder,f"case_{case_index}"), exist_ok=True)
        patient_info = {
            "risk_factors": ["Older age", "Heavy smoking"] # or another scenario, this is simulated
        }
        output = run_diagnostic_pipeline(nii_file, os.path.join(output_folder,f"case_{case_index}"), patient_info)
        outputs.append(output)
    results = pd.DataFrame(outputs)
    results.to_json(os.path.join(output_folder, "results_df.json"), orient="records", indent=4 ,index=False)
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Validate the diagnostic pipeline in CT images.')
    parser.add_argument('-i', '--input', required=True, help='Input file containing list of nii files')
    parser.add_argument('-o', '--output', required=True, help='Output folder to save the results')
    args = parser.parse_args()
    main(args.input, args.output)