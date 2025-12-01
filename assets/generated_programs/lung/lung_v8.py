# Git head hash: 221a59ad83177410895e20b574b8a272a5f564df

import os
import json
import argparse
import nibabel as nib
import numpy as np
from scipy.ndimage import label
from core.integrations.mass_segmentation import get_mass_segmentations
from core.integrations.visual_question_answering.MerlinVLM import MerlinCTAbdomenVLM

BENIGN_IMAGING_FEATURES = [
        "FINDINGS: sharp margin homogeneous low attenuation (<20 Hounsfield units [HU]) on noncontrast and/or portal venous phase imaging"
]
SUSPICIOUS_IMAGING_FEATURES = ["FINDINGS: ill-defined margins, heterogeneous density"
]
FLASH_FILLING_IMAGING_FEATURES = [
    "Uniform hyperenhancement relative to hepatic parenchyma on arterial-phase postcontrast imaging."
]

def is_high_risk(patient_info) -> bool:
    """
    Simulate patient risk based on available info.
    This is a simulated function, it should be updated according to real data for accurate outputs.
    """
    return patient_info.get("age", 40) >= 50 and patient_info.get("smoking", False)

def split_masks(mass_segmentation):
    """
    Split the mas_segmentation into individual masks.
    """
    labeled_array, num_features = label(mass_segmentation)
    return [(labeled_array == i) for i in range(1, num_features + 1)]

def calculate_mass_size_cm(mask, voxel_spacing):
    """
    Calculate the mass size in cm from the mask and voxel spacing.
    """
    voxel_volume = np.prod(voxel_spacing)
    mass_volume = np.sum(mask) * voxel_volume
    mass_size_cm = ((3 * mass_volume) / (4 * np.pi)) ** (1/3) / 10
    return mass_size_cm

def run_diagnostic_pipeline(scan_path):
    """
    Run the diagnostic decision tree for provided scan.
    """
    print(f"Loading scan: {scan_path}")
    scan = nib.load(scan_path)
    segmentation_results = get_mass_segmentations(scan_path, output='outputs/segmentation_output/', organ='lung')
    individual_masks = split_masks(segmentation_results.get("volume"))
    voxel_spacing = scan.header.get_zooms()

    mass_sizes = [calculate_mass_size_cm(mask, voxel_spacing) for mask in individual_masks]
    largest_mass_size = max(mass_sizes) if mass_sizes else 0

    patient_info = {
        "age": np.random.choice([30, 40, 50, 60, 70]),
        "smoking": np.random.choice([True, False])
    }
    
    risk_level = "High Risk (≥5%)" if is_high_risk(patient_info) else "Low Risk (<5%)"
    vlm_model = MerlinCTAbdomenVLM()
    imaging_similarities = vlm_model.image_text_matching(nifti_image_paths=[scan_path], questions=[BENIGN_IMAGING_FEATURES[0], SUSPICIOUS_IMAGING_FEATURES[0], FLASH_FILLING_IMAGING_FEATURES[0]])
    similarities = list(map(lambda x: x.get("similarity"), imaging_similarities))
    max_index = np.argmax(similarities)
    imaging_feature_type = ["benign", "suspicious", "flash filling"][max_index]

    final_recommendation = interpret_decision_tree(largest_mass_size, risk_level, imaging_feature_type)
    
    output = {
        "final_recommendation": final_recommendation,
        "file_path": scan_path,
        "imaging_feature_type": imaging_feature_type,
        "lesion_size": largest_mass_size,
        "background_risk": risk_level
    }
    
    save_path = os.path.join("outputs", os.path.basename(scan_path) + "_output.json")
    with open(save_path, 'w') as jsonf:
        json.dump(output, jsonf, indent=4)
    print(f"Output saved to: {save_path}")

def interpret_decision_tree(largest_mass_size, risk_level, imaging_feature_type):
    """
    Interpret the decision tree based on provided parameters and return the final recommendation.
    A simplified example to showcase implementation.
    """
    recommendation = "Further actions required based on internal decision tree."
    # Example Logic: Implement this logic based on detailed decision tree paths 
    if imaging_feature_type == "benign" and risk_level == "Low Risk (<5%)":
        if largest_mass_size < 6:
            recommendation = "No further workup"
        elif 6 <= largest_mass_size <= 8:
            recommendation = "CT at 6-12 months; then consider at 18-24 months"
        elif largest_mass_size > 8:
            recommendation = "CT at 3 months or PET/CT and/or tissue sampling"
    else:
        recommendation = "Management depends on clinical scenario"

    return recommendation

def main():
    parser = argparse.ArgumentParser(description='Run diagnostic pipeline on CT scans')
    parser.add_argument('-i', '--input', type=str, required=True, help='Input file containing list of .nii files or .csv file with paths')
    parser.add_argument('-o', '--output', type=str, default='outputs', help='Output folder')
    args = parser.parse_args()

    input_path = args.input
    output_folder = args.output

    os.makedirs(output_folder, exist_ok=True)

    if input_path.endswith('.nii') or input_path.endswith('.nii.gz'):
        scan_paths = [input_path]
    elif input_path.endswith('.txt') or input_path.endswith('.csv'):
        with open(input_path, "r") as f:
            scan_paths = [line.strip() for line in f.readlines()]
    else:
        print("Invalid input format. Supported formats are: .nii, .nii.gz, .txt, .csv")
        return

    for scan_path in scan_paths:
        run_diagnostic_pipeline(scan_path)

if __name__ == "__main__":
    main()