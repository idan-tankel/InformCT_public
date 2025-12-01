# Git head hash: 361f177e2fd7aed3a45082ecb451b665918a63ac

import os
import json
import numpy as np
import nibabel as nib
from scipy.ndimage import label
import argparse
from core.integrations.mass_segmentation import get_mass_segmentations
from core.integrations.visual_question_answering.CTAbdomenVLM import MerlinCTAbdomenVLM

def load_scan(file_path: str) -> nib.Nifti1Image:
    """
    Loads a NIfTI file from the given file path.
    
    Args:
        file_path (str): Path to the NIfTI file.
        
    Returns:
        nib.Nifti1Image: Loaded NIfTI image.
    """
    return nib.load(file_path)

def simulate_patient_info(nifti_image) -> dict:
    """
    Simulates patient information required for decision making.
    
    Args:
        nifti_image (nib.Nifti1Image): NIfTI image of a CT scan.
    
    Returns:
        dict: Simulated patient information including Age, Comorbidities, and Risk Level.
    """
    return {
        "Age": int(np.random.choice([34, 35, 70])),
        "Comorbidities": np.random.choice(["Limited", "None"]),
        "Risk Level": np.random.choice(["low", "high"]),
    }

def split_masks(mass_segmentation: np.ndarray) -> list:
    """
    Splits the mass segmentation volume into individual masks for each detected mass.
    
    Args:
        mass_segmentation (np.ndarray): Segmented mass volume.
    
    Returns:
        list: List of individual masks for each detected mass.
    """
    individual_masks = []
    labeled_array, num_features = label(mass_segmentation)
    print(f"Number of tumors detected: {num_features}")
    individual_masks = [(labeled_array == tumor_label) for tumor_label in range(1, num_features + 1)]
    return individual_masks

def calculate_mass_size_cm(mask: np.ndarray, voxel_spacing: tuple) -> float:
    """
    Calculates the size of a mass in centimeters from the segmented mask.
    
    Args:
        mask (np.ndarray): Binary mask of the segmented mass.
        voxel_spacing (tuple): Spacing of the voxels in mm.
    
    Returns:
        float: Mass size in centimeters.
    """
    voxel_volume = np.prod(voxel_spacing)
    tumor_volume_voxels = np.sum(mask)
    tumor_volume = tumor_volume_voxels * voxel_volume
    radius_mm = (3 * tumor_volume / (4 * np.pi)) ** (1/3)
    radius_cm = radius_mm / 10
    return radius_cm 

def diagnose_and_recommend(patient_info: dict, mass_size: float) -> str:
    """
    Provides diagnostic recommendations based on patient information and mass size.
    
    Args:
        patient_info (dict): Patient information including Age, Comorbidities, and Risk Level.
        mass_size (float): Size of the mass in centimeters.
    
    Returns:
        str: Diagnostic recommendation.
    """
    age = patient_info.get("Age", 0)
    risk_level = patient_info.get("Risk Level", "low")
    comorbidities = patient_info.get("Comorbidities", "None")

    # TODO rpzegenerate that part of the script or the script as a wholes
    if comorbidities == "Limited" or age < 35:
        return "Management depends on clinical scenario"
    
    if age >= 35:
        if risk_level == "low":
            if mass_size < 0.6:
                return "No further workup"
            elif 0.6 <= mass_size <= 0.8:
                return "CT at 6-12 months; then consider at 18-24 months"
            elif mass_size > 0.8:
                return "CT at 3 months or PET/CT and/or tissue sampling"
        elif risk_level == "high":
            if mass_size < 0.6:
                return "No follow-up or CT at 12 months"
            elif 0.6 <= mass_size <= 0.8:
                return "CT at 6-12 months; then at 18-24 months"
            elif mass_size > 0.8:
                return "CT at 3 months or PET/CT and/or tissue sampling"

def main(input_file: str, output_folder: str):
    """
    Main function to process CT scans, perform segmentation, and generate diagnostic recommendations.
    
    Args:
        input_file (str): Filepath containing list of NIfTI files to process.
        output_folder (str): Folder to save output JSON files with recommendations.
    """
    if not os.path.exists(output_folder):
        os.makedirs(output_folder, exist_ok=True)
    
    with open(input_file, 'r') as f:
        scan_files = f.readlines()

    model = MerlinCTAbdomenVLM()

    for scan_file in scan_files:
        scan_file = scan_file.strip()
        if not scan_file:
            continue

        try:
            nii_file = load_scan(scan_file)
        except Exception as e:
            print(f"Error loading file {scan_file}: {e}")
            continue
        
        # try:
        patient_info = simulate_patient_info(nii_file)
        segmentation_results = get_mass_segmentations(nii_file, output=os.path.join(output_folder, "segmentation_output"), organ="lung")
        individual_masks = split_masks(segmentation_results.get("volume"))
        voxel_spacing = segmentation_results.get("segmentation").header.get_zooms()
        # except Exception as e:
        #     print(f"Error processing file {scan_file}: {e}")
        #     continue

        mass_sizes = []

        for mask in individual_masks:
            try:
                mass_size = calculate_mass_size_cm(mask, voxel_spacing)
                mass_sizes.append(mass_size)
            except Exception as e:
                print(f"Error calculating mass size for {scan_file}: {e}")
                mass_sizes.append(0)

        final_recommendation = None

        if len(mass_sizes) == 0 or all(size < 0.2 for size in mass_sizes):
            final_recommendation = "Findings: NO LUNG FINDINGS MASS DETECTED ON CT; Decision: No further follow-up required."
        else:
            for size in mass_sizes:
                final_recommendation = diagnose_and_recommend(patient_info, size)

        output_json = {
            "final_recommendation": final_recommendation,
            "file_path": scan_file,
            "imaging_feature_type": 'Solid Nodule',  # needs actual implementation using the model
            "lesion_size": str(max(mass_sizes, default=0)),
            "imaging_features_similarities": {},  # needs actual implementation using the model
            "background_risk": patient_info.get("Risk Level", "low") == "high",
            "patient_info": patient_info
        }

        output_file = os.path.join(output_folder, f"{os.path.basename(scan_file)}_output.json")
        if os.path.exists(output_file):
            mode = "a"
        else:
            mode = "w"
        try:
            with open(output_file, mode) as outfile:
                json.dump(output_json, outfile, indent=4)
        except Exception as e:
            print(f"Error writing output for {scan_file}: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='CT Scan Diagnostic Pipeline')
    parser.add_argument('-i', '--input', required=True, help='Input file containing list of nii files')
    parser.add_argument('-o', '--output', required=True, help='Output folder for storing results')

    args = parser.parse_args()
    main(args.input, args.output)
