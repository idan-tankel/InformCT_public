# Git head hash: d010d9ce95cf7fb1522a0a4ae2e3ca83d9dc9656

import argparse
import os
import json
import random
from typing import List, Dict, Tuple, Any
import nibabel as nib
import numpy as np
from scipy.ndimage import label

# Placeholder imports for APIs
# Assuming these APIs exist and are correctly implemented as described
from core.integrations.mass_segmentation import get_mass_segmentations
from core.integrations.visual_question_answering.CTAbdomenVLM import MerlinCTAbdomenVLM


def parse_args() -> argparse.Namespace:
    """
    Parse command line arguments.
    """
    parser = argparse.ArgumentParser(description="Validate the diagnostic pipeline in CT images.")
    parser.add_argument('-i', '--input', required=True, help='Input file containing list of NIfTI files')
    parser.add_argument('-o', '--output', required=True, help='Output directory to store results')
    return parser.parse_args()


def load_nifti(file_path: str) -> Any:
    """
    Load a NIfTI file using nibabel.
    Args:
        file_path (str): Path to the NIfTI file.
    Returns:
        NIfTI image object.
    """
    return nib.load(file_path)


def simulate_patient_risk() -> str:
    """
    Simulate patient risk level.
    Returns:
        str: "low risk" or "high risk"
    """
    return random.choice(['low risk', 'high risk'])


def split_masks(mass_segmentation: np.ndarray) -> List[np.ndarray]:
    """
    Split a mass segmentation into individual masks for each detected mass.
    Args:
        mass_segmentation (np.ndarray): Segmentation array.
    Returns:
        List[np.ndarray]: List of individual masks.
    """
    labeled_array, num_features = label(mass_segmentation)
    individual_masks = [(labeled_array == tumor_label) for tumor_label in range(1, num_features + 1)]
    return individual_masks


def calculate_mass_size_cm(mask: np.ndarray, voxel_spacing: Tuple[float, float, float]) -> float:
    """
    Calculate the size of a mass in centimeters from its mask.
    Args:
        mask (np.ndarray): Binary mask of the mass.
        voxel_spacing (Tuple[float, float, float]): Voxel spacing in mm.
    Returns:
        float: Size of the mass in cm.
    """
    voxel_volume = np.prod(voxel_spacing)
    tumor_volume_voxels = np.sum(mask)
    tumor_volume = tumor_volume_voxels * voxel_volume
    radius_mm = (3 * tumor_volume / (4 * np.pi)) ** (1 / 3.0)
    radius_cm = radius_mm / 10
    return radius_cm


def create_output_file(file_path: str, output: Dict[str, Any]):
    """
    Save the output dictionary to a JSON file.
    Args:
        file_path (str): Path to the output JSON file.
        output (Dict[str, Any]): Output dictionary containing results.
    """
    with open(file_path, 'w') as json_file:
        json.dump(output, json_file, indent=4)


def main():
    args = parse_args()
    
    # Read input files
    with open(args.input, 'r') as file:
        nifti_files = file.readlines()
    
    # Ensure the output directory exists
    if not os.path.exists(args.output):
        os.makedirs(args.output)
    
    # Initialize VLM model
    vlm_model = MerlinCTAbdomenVLM()
    
    # Process each file
    for nifti_file in nifti_files:
        nifti_file = nifti_file.strip()
        scan = load_nifti(nifti_file)
        patient_risk = simulate_patient_risk()

        segmentation_results = get_mass_segmentations(nifti_file, output=os.path.join(args.output, f"segmentation_output/"))
        mass_segmentation = segmentation_results.get("volume")
        voxel_spacing = segmentation_results.get("segmentation").header.get_zooms()
        
        individual_masks = split_masks(mass_segmentation)
        mass_sizes = [calculate_mass_size_cm(mask, voxel_spacing) for mask in individual_masks]
        largest_mass_size = max(mass_sizes) if mass_sizes else 0

        imaging_similarities = vlm_model.image_text_matching(
            nifti_image_paths=[nifti_file], 
            questions=["Describe the imaging features"]  # This should be detailed based on context
        )
        imaging_features_type = imaging_similarities[0].get("similarity", "Unknown")  # Example extraction

        # Generate decision path and recommendation based on the decision tree
        
        final_recommendation = "Example final recommendation based on tree"  # Placeholder for actual logic

        output = {
            "final_recommendation": final_recommendation,
            "file_path": nifti_file,
            "imaging_feature_type": imaging_features_type,
            "lesion_size": largest_mass_size,
            "background_risk": patient_risk
            # Add more contextual results as needed
        }
        
        # Create output file for each scan
        create_output_file(os.path.join(args.output, f"{os.path.basename(nifti_file)}_output.json"), output)


if __name__ == "__main__":
    main()