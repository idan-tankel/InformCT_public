# Git head hash: 221a59ad83177410895e20b574b8a272a5f564df

import os
import json
import argparse
import numpy as np
import nibabel as nib
from scipy.ndimage import label
from core.integrations.mass_segmentation import get_mass_segmentations
from core.integrations.visual_question_answering.CTAbdomenVLM import MerlinCTAbdomenVLM

# Helper Functions
def load_scan(file_path: str) -> nib.Nifti1Image:
    """
    Load NIfTI scan.
    Args:
        file_path: Path to the NIfTI file.
    Returns:
        Loaded NIfTI image.
    """
    return nib.load(file_path)

def split_masks(mass_segmentation: np.ndarray):
    """
    Split segmentation into individual masks.
    Args:
        mass_segmentation: Segmentation volume.
    Returns:
        List of individual masks.
    """
    labeled_array, num_features = label(mass_segmentation)
    print(f"Number of tumors detected: {num_features}")
    individual_masks = [(labeled_array == tumor_label) for tumor_label in range(1, num_features + 1)]
    return individual_masks

def calculate_mass_size_cm(mask: np.ndarray, voxel_spacing: tuple, origin: tuple) -> float:
    """
    Calculate mass size in cm from the segmentation mask.
    Args:
        mask: Binary mask of the mass.
        voxel_spacing: Spacing of the voxels.
        origin: Origin of the volume.
    Returns:
        Mass size in cm.
    """
    voxel_volume = np.prod(voxel_spacing)
    tumor_volume_voxels = np.sum(mask)
    tumor_volume = tumor_volume_voxels * voxel_volume
    radius_mm = (3 * tumor_volume / (4 * np.pi)) ** (1/3)
    radius_cm = radius_mm / 10
    return radius_cm

# Main function to process each file
def process_scan(file_path: str, output_folder: str):
    """
    Process a single CT scan according to clinical guidelines.
    Args:
        file_path: Path to the NIfTI file.
        output_folder: Path to the output folder.
    """
    # Load scan
    scan = load_scan(file_path)
    # Segment lesion
    segmentation_results = get_mass_segmentations(file_path, output=os.path.join(output_folder, "segmentation_output"), organ="lung")
    individual_masks = split_masks(segmentation_results.get("volume"))
    voxel_spacing = segmentation_results.get("segmentation").header.get_zooms()
    origin = segmentation_results.get("segmentation").affine[:3, 3]
    
    # Estimate lesion size
    mass_sizes = [calculate_mass_size_cm(mask, voxel_spacing, origin) for mask in individual_masks]
    largest_mass_size = max(mass_sizes) if mass_sizes else 0.0

    # Estimate patient risk level
    vlm_model = MerlinCTAbdomenVLM()
    high_risk_query = {"questions": ["Older age, heavy smoking, larger nodule size, irregular or spiculated margins, upper lobe location"]}
    high_risk = vlm_model.image_text_matching(nifti_image_paths=[file_path], questions=high_risk_query["questions"])[0]['similarity'] > 0.5

    # Determine clinical scenario and final recommendation based on decision tree
    if high_risk:
        risk_level = "High Risk (≥5%)"
    else:
        risk_level = "Low Risk (<5%)"

    if largest_mass_size < 6:
        recommendation = f"Incidental, Asymptomatic, Solid Nodule; General population, Age ≥35 years; {risk_level}; <6 mm; No further workup"
    elif largest_mass_size <= 8:
        recommendation = f"Incidental, Asymptomatic, Solid Nodule; General population, Age ≥35 years; {risk_level}; 6–8 mm; CT at 6-12 months; then consider at 18–24 months"
    else:
        recommendation = f"Incidental, Asymptomatic, Solid Nodule; General population, Age ≥35 years; {risk_level}; >8 mm; CT at 3 months or PET/CT and/or tissue sampling"

    # Store results
    output_data = {
        "final_recommendation": recommendation,
        "file_path": file_path,
        "lesion_size": largest_mass_size,
        "risk_level": risk_level
    }
    output_file = os.path.join(output_folder, f"{os.path.basename(file_path).replace('.nii', '')}.json")
    with open(output_file, 'w') as f:
        json.dump(output_data, f)

# Argument parser
def main():
    parser = argparse.ArgumentParser(description="Validates the diagnostic pipeline in CT images.")
    parser.add_argument('-i', '--input', required=True, help="Input file containing list of NIfTI files.")
    parser.add_argument('-o', '--output', required=True, help="Output folder for storing results.")
    args = parser.parse_args()

    # Ensure output directory exists
    if not os.path.exists(args.output):
        os.makedirs(args.output)
    
    # Read input file list
    with open(args.input, 'r') as f:
        file_list = f.readlines()
    
    # Process each file
    for file_path in file_list:
        file_path = file_path.strip()
        if file_path:
            process_scan(file_path, args.output)

if __name__ == "__main__":
    main()