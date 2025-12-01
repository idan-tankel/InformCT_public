# Git head hash: d010d9ce95cf7fb1522a0a4ae2e3ca83d9dc9656

import json
import os
from typing import List, Dict, Union
import numpy as np
import nibabel as nib
import argparse
from scipy.ndimage import label

# Importing hypothetical external module APIs as described
# These would need to be imported from your actual available APIs
from core.integrations.mass_segmentation import get_mass_segmentations
from core.integrations.visual_question_answering.CTAbdomenVLM import MerlinCTAbdomenVLM

# Ensure nibabel, scipy and other required packages are installed
# Use the following commands (uncomment the lines) to install required packages
# !pip install numpy nibabel scipy


def calculate_mass_size_cm(mask: np.ndarray, voxel_spacing: List[float]) -> float:
    """
    Calculate the size of the mass in centimeters from the segmentation mask.
    
    Args:
        mask (np.ndarray): Binary mask of the lesion.
        voxel_spacing (List[float]): Spacing of each voxel in mm.
        
    Returns:
        float: Radius of the mass in centimeters.
    """
    voxel_volume = np.prod(voxel_spacing)
    tumor_volume_voxels = np.sum(mask)
    tumor_volume = tumor_volume_voxels * voxel_volume
    radius_mm = (3 * tumor_volume / (4 * np.pi)) ** (1/3)
    radius_cm = radius_mm / 10
    return radius_cm


def calculate_mass_size_cm(mask: np.ndarray, voxel_spacing: List[float]) -> float:
    """
    Split a mass segmentation mask into individual lesion masks.
    
    Args:
        mass_segmentation (np.ndarray): 3D array representing the segmentation mask.
        
    Returns:
        List[np.ndarray]: List of binary masks, each representing an individual lesion.
    """
    labeled_array, num_features = label(mass_segmentation)
    print(f"Number of tumors detected: {num_features}")
    individual_masks = [(labeled_array == tumor_label) for tumor_label in range(1, num_features + 1)]
    return individual_masks


def simulate_patient_info() -> Dict:
    """
    Simulate patient information for the diagnostic process.
    
    Returns:
        Dict: Simulated patient information including age and risk category.
    """
    import random
    age = random.choice([25, 45, 65])  # A few simulated ages
    risk = random.choice(['low', 'high'])  # Simulated risk levels
    return {'age': age, 'risk': risk}


def main(input_file: str, output_folder: str):
    """
    Main function to process the CT scans and derive clinical recommendations.
    
    Args:
        input_file (str): Path to the input file listing CT scan locations.
        output_folder (str): Output directory to store results.
    """

    if not os.path.exists(output_folder):
        os.makedirs(output_folder, exist_ok=True)
    
    with open(input_file, 'r') as f:
        ct_scans = [line.strip() for line in f]
    
    # Initialize model for vision-language processing
    vlm_model = MerlinCTAbdomenVLM()
    
    for scan_path in ct_scans:
        # Load scan and simulate patient info
        scan = nib.load(scan_path)
        patient_info = simulate_patient_info()
        
        # Retrieve mass segmentations
        segmentation_results = get_mass_segmentations(scan_path, output=os.path.join(output_folder, "segmentation_output"))
        mass_segmentation = segmentation_results.get("volume")
        
        # Split segmentations into individual lesions
        individual_masks = split_masks(mass_segmentation)
        voxel_spacing = segmentation_results.get("segmentation").header.get_zooms()
        
        # Calculate mass sizes
        mass_sizes = []
        for mask in individual_masks:
            mass_size = calculate_mass_size_cm(mask, voxel_spacing)
            mass_sizes.append(mass_size)
        
        # Use Vision Language Model to infer imaging feature type
        imaging_similarities = vlm_model.image_text_matching(
            nifti_image_paths=[scan_path], 
            questions=[
                BENIGN_IMAGING_FEATURES[0],
                SUSPICIOUS_IMAGING_FEATURES[0],
                FLASH_FILLING_IMAGING_FEATURES[0]
            ]
        )
        similarities = [sim.get("similarity") for sim in imaging_similarities]
        max_index = np.argmax(similarities)
        imaging_feature_type = ["Benign", "Suspicious", "Flash Filling"][max_index]
        
        # Example JSON output
        output = {
            "final_recommendation": "No further W/U" if imaging_feature_type == "Benign" else "Refer for management",
            "file_path": scan_path,
            "imaging_feature_type": imaging_feature_type,
            "lesion_size": max(mass_sizes) if mass_sizes else 0,
            "background_risk": patient_info['risk']
        }
        
        # Write the output to file
        output_file = os.path.join(output_folder, f"{os.path.basename(scan_path).replace('.nii.gz', '')}_output.json")
        with open(output_file, 'w') as outfile:
            json.dump(output, outfile, indent=4)

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Validate the diagnostic pipeline in CT images")
    parser.add_argument('-i', '--input', type=str, required=True, help="Path to the input file listing CT scan locations.")
    parser.add_argument('-o', '--output', type=str, required=True, help="Output directory to store results.")
    
    args = parser.parse_args()
    main(args.input, args.output)
