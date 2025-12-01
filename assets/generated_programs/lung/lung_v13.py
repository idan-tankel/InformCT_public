# Git head hash: 416d0754085c4548a2d40990b63acc43db52d77e

import os
import json
import nibabel as nib
import argparse
import numpy as np
from scipy.ndimage import label
import core.integrations.mass_segmentation as mass_segmentation
from core.integrations.visual_question_answering.CTAbdomenVLM import MerlinCTAbdomenVLM

def load_scan(scan_path: str) -> nib.Nifti1Image:
    """
    Load a NIfTI scan file.
    
    Args:
        scan_path (str): Path to the scan file.

    Returns:
        nib.Nifti1Image: Loaded scan image.
    """
    try:
        return nib.load(scan_path)
    except Exception as e:
        raise IOError(f"Error loading scan file {scan_path}: {e}")

def simulate_patient_risk() -> str:
    """
    Simulate the patient's risk level.
    
    Returns:
        str: Simulated risk level ("low risk" or "high risk").
    """
    # Placeholder implementation.
    return "low risk"  # To be replaced with actual risk assessment in production.

def analyze_scan(scan: nib.Nifti1Image) -> dict:
    """
    Analyze the scan for masses and determine their sizes.
    
    Args:
        scan (nib.Nifti1Image): Loaded scan image.
    
    Returns:
        dict: Analysis results including mass sizes.
    """
    try:
        segmentation_results = mass_segmentation.get_mass_segmentations(scan, organ="lung")
        volume = segmentation_results.get("volume")
        voxel_spacing = segmentation_results.get("segmentation").header.get_zooms()
        individual_masks = split_masks(volume)
        mass_sizes = [calculate_mass_size_cm(mask, voxel_spacing) for mask in individual_masks]
        return {"mass_sizes": mass_sizes}
    except Exception as e:
        raise ValueError(f"Error analyzing scan: {e}")

def split_masks(mass_segmentation: np.ndarray) -> list:
    """
    Split segmented mass into individual masks.

    Args:
        mass_segmentation (np.ndarray): Segmentation volume.

    Returns:
        list: List of individual masks.
    """
    labeled_array, num_features = label(mass_segmentation)
    return [(labeled_array == tumor_label) for tumor_label in range(1, num_features + 1)]

def calculate_mass_size_cm(mask: np.ndarray, voxel_spacing: tuple) -> float:
    """
    Calculate the size of the mass from the segmentation mask.
    
    Args:
        mask (np.ndarray): Segmentation mask of the mass.
        voxel_spacing (tuple): Spacing of voxels in the scan.

    Returns:
        float: Size of the mass in cm.
    """
    voxel_volume = np.prod(voxel_spacing)
    mass_volume_voxels = np.sum(mask)
    mass_volume = mass_volume_voxels * voxel_volume
    radius_mm = (3 * mass_volume / (4 * np.pi)) ** (1/3)
    return radius_mm / 10

def make_clinical_decision(scan_info: dict, risk_level: str) -> str:
    """
    Make a clinical decision based on scan info and risk level.

    Args:
        scan_info (dict): Scan information including mass sizes.
        risk_level (str): Risk level of the patient.
    
    Returns:
        str: Clinical decision recommendation.
    """
    age = scan_info.get('age', 35)  # Default to 35 if age is not available
    largest_mass = max(scan_info.get("mass_sizes", [0]))

    if risk_level == "low risk":
        if age < 35:
            return "Management depends on clinical scenario"
        elif age >= 35:
            if largest_mass < 6:
                return "No further workup"
            elif 6 <= largest_mass <= 8:
                return "CT at 6-12 months; then consider at 18-24 months"
            elif largest_mass > 8:
                return "CT at 3 months or PET/CT and/or tissue sampling"
    elif risk_level == "high risk":
        if age < 35:
            return "No follow-up or CT at 12 months"
        elif age >= 35:
            if largest_mass < 6:
                return "No follow-up or CT at 12 months"
            elif 6 <= largest_mass <= 8:
                return "CT at 6-12 months; then at 18-24 months"
            elif largest_mass > 8:
                return "CT at 3 months or PET/CT and/or tissue sampling"
    return "No recommendation available"

def main():
    """
    Main function to handle user input, process scans, and save results.
    """
    parser = argparse.ArgumentParser(description="Validate diagnostic pipeline in CT images.")
    parser.add_argument('-i', '--input', required=True, help='Input NIfTI index file (list of scan files)')
    parser.add_argument('-o', '--output', required=True, help='Output folder for results')
    parser.add_argument('-a', '--age-file', required=False, help='JSON file with age information for each scan')
    args = parser.parse_args()

    input_file = args.input
    output_folder = args.output
    age_file = args.age_file

    if not os.path.exists(output_folder):
        os.makedirs(output_folder, exist_ok=True)

    try:
        with open(input_file, 'r') as f:
            scan_paths = [line.strip() for line in f.readlines()]
    except Exception as e:
        print(f"Error reading input file {input_file}: {e}")
        return

    ages = {}
    if age_file:
        try:
            with open(age_file, 'r') as f:
                ages = json.load(f)
        except Exception as e:
            print(f"Error reading age file {age_file}: {e}")
            return

    results = []

    for scan_path in scan_paths:
        try:
            scan = load_scan(scan_path)
            scan_info = analyze_scan(scan)
            scan_info['age'] = ages.get(scan_path, 35)
            risk_level = simulate_patient_risk()
            recommendation = make_clinical_decision(scan_info, risk_level)
            result = {
                "file_path": scan_path,
                "mass_sizes": scan_info['mass_sizes'],
                "age": scan_info['age'],
                "risk_level": risk_level,
                "final_recommendation": recommendation
            }
            results.append(result)

            output_file = os.path.join(output_folder, f"{os.path.basename(scan_path)}.json")
            if os.path.exists(output_file):
                mode = "a"
            else:
                mode = "w"
            with open(output_file, mode) as out_f:
                json.dump(result, out_f, indent=4)
        except Exception as e:
            print(f"Error processing scan file {scan_path}: {e}")
    
    print("Processing complete. Results saved to output folder.")

if __name__ == "__main__":
    main()