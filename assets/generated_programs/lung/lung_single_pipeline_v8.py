# Git head hash: 730d1bc3aac6e22d82f66aa5fca5e74361aa1c57

import os
import json
import nibabel as nib
import numpy as np
from scipy.ndimage import label
from typing import List, Dict, Any, Tuple

from core.integrations import mass_segmentation, visual_question_answering


# Define constants
OUTPUT_FOLDER = 'outputs'
DEFAULT_DECISION = 'Findings: NO MASS DETECTED ON CT; Decision: No further follow-up required.'

# Imaging features definitions
BENIGN_IMAGING_FEATURES = [
    "FINDINGS: sharp margin homogeneous low attenuation (less than 20 Hounsfield units [HU]) on noncontrast and/or portal venous–phase imaging ,characteristic features of hemangiomas ,focal nodular hyperplasia (FNH) ,focal fatty sparing or deposition ,perfusional change"
]
SUSPICIOUS_IMAGING_FEATURES = [
    "FINDINGS: ill-defined margins, heterogeneous density,mural thickening or nodularity ,thick septa ,intermediate to high attenuation on portal venous–phase imaging (>20 HU, in the absence of pseudoenhancement),If pre- and postcontrast CT is available, enhancement >20 HU is a suspicious feature."
]
FLASH_FILLING_IMAGING_FEATURES = [
    "Uniform hyperenhancement relative to hepatic parenchyma on arterial-phase (including late arterial/early portal venous–phase) postcontrast imaging."
]

def load_scan(file_path: str) -> nib.Nifti1Image:
    """Load a scan from a NIfTI file."""
    try:
        return nib.load(file_path)
    except Exception as e:
        raise ValueError(f"Error loading NIfTI file: {file_path}. Exception: {str(e)}")

def is_high_risk(patient_info: Dict[str, Any]) -> bool:
    """Simulate patient risk level based on given patient information."""
    return patient_info.get("age", 40) >= 50 or patient_info.get("smoking_history", 'none') == 'heavy'

def split_masks(mass_segmentation: np.ndarray) -> List[np.ndarray]:
    """Split the mass segmentation into individual masks."""
    labeled_array, num_features = label(mass_segmentation)
    return [(labeled_array == tumor_label) for tumor_label in range(1, num_features + 1)]

def calculate_mass_size_cm(mask: np.ndarray, voxel_spacing: Tuple[float, float, float]) -> float:
    """Calculate the size of the mass in centimeters."""
    voxel_volume = np.prod(voxel_spacing)
    tumor_volume_voxels = np.sum(mask)
    tumor_volume_cm3 = (tumor_volume_voxels * voxel_volume) / 1000  # Convert mm^3 to cm^3
    radius_cm = (3 * tumor_volume_cm3 / (4 * np.pi)) ** (1/3)
    return radius_cm

def process_scan(file_path: str, output_folder: str) -> Dict[str, Any]:
    """Process a scan and return the diagnostic output."""
    try:
        scan = load_scan(file_path)
        patient_info = {'age': 45, 'smoking_history': 'light'}  # Simulate patient info
        
        segmentation_results = mass_segmentation.get_mass_segmentations(file_path)
        individual_masks = split_masks(segmentation_results.get("volume"))
        voxel_spacing = segmentation_results.get("segmentation").header.get_zooms()
        
        masses = []
        for mask in individual_masks:
            mass_size_cm = calculate_mass_size_cm(mask, voxel_spacing)
            masses.append(mass_size_cm)
        
        if not masses:
            return {"file_path": file_path, "final_recommendation": DEFAULT_DECISION}
        
        largest_mass = max(masses)
        imaging_similarities = visual_question_answering.image_text_matching(
            nifti_image_paths=[file_path],
            questions=[BENIGN_IMAGING_FEATURES[0], SUSPICIOUS_IMAGING_FEATURES[0], FLASH_FILLING_IMAGING_FEATURES[0]],
        )
        similarities = list(map(lambda x: x.get("similarity"), imaging_similarities))
        feature_types = [BENIGN_IMAGING_FEATURES, SUSPICIOUS_IMAGING_FEATURES, FLASH_FILLING_IMAGING_FEATURES]
        imaging_feature_type = feature_types[similarities.index(max(similarities))]
        
        high_risk = is_high_risk(patient_info)
        final_recommendation = determine_recommendation(patient_info, largest_mass, high_risk)
        
        output = {
            "file_path": file_path,
            "lesion_size": largest_mass,
            "imaging_feature_type": imaging_feature_type,
            "background_risk": high_risk,
            "final_recommendation": final_recommendation
        }

        output_path = os.path.join(output_folder, "decision_output.json")
        with open(output_path, 'w') as f:
            json.dump(output, f, indent=4)

        return output
    except Exception as e:
        raise RuntimeError(f"Failed to process scan: {file_path}. Exception: {str(e)}")

def determine_recommendation(patient_info: Dict[str, Any], lesion_size: float, high_risk: bool) -> str:
    """Determine the recommendation based on patient info and lesion size."""
    if high_risk:
        if lesion_size < 0.6:
            return "No follow-up or CT at 12 months" if high_risk else "No further workup"
        elif 0.6 <= lesion_size <= 0.8:
            return "CT at 6-12 months; then at 18-24 months"
        else:
            return "CT at 3 months or PET/CT and/or tissue sampling"
    else:
        if lesion_size < 0.6:
            return "No further workup"
        elif 0.6 <= lesion_size <= 0.8:
            return "CT at 6-12 months; then consider at 18-24 months"
        else:
            return "CT at 3 months or PET/CT and/or tissue sampling"

def main(input_file: str, output_folder: str):
    """Main function for processing multiple CT scans."""
    if not os.path.exists(output_folder):
        os.makedirs(output_folder, exist_ok=True)
    
    try:
        with open(input_file, 'r') as file:
            scan_files = [line.strip() for line in file.readlines()]
        
        results = []
        for scan_file in scan_files:
            result = process_scan(scan_file, output_folder)
            results.append(result)
        
        summary_path = os.path.join(output_folder, "summary.json")
        with open(summary_path, 'w') as f:
            json.dump(results, f, indent=4)

    except Exception as e:
        raise RuntimeError(f"Failed to read input file or process scans. Exception: {str(e)}")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Process CT scans and determine diagnostic recommendations.")
    parser.add_argument("-i", "--input", type=str, required=True, help="Input NIfTI index file")
    parser.add_argument("-o", "--output", type=str, required=True, help="Output folder")

    args = parser.parse_args()
    main(args.input, args.output)
