#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Renal Mass Diagnostic Pipeline

This script validates the diagnostic pipeline for incidental renal masses on contrast-enhanced CT images.
It follows the decision tree provided in the guidelines to evaluate renal masses and provide recommendations.
"""

import os
import json
import argparse
import logging
from typing import Dict, List, Literal, Optional, Tuple, Any, Union
from pathlib import Path

import numpy as np
import pandas as pd
import nibabel as nib
from scipy.ndimage import label

# Local imports from core API
from core.integrations.mass_segmentation import get_mass_segmentations
from core.utils.mass_size_calculator import MassSizeCalculator
from core.utils.logging import write_results_to_a_file
from core.utils.hu_calibration import calculate_hu_of_a_tumor
from core.integrations.visual_question_answering.CTAbdomenVLM import MerlinCTAbdomenVLM

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("renal_mass_pipeline.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Constants for minimum mass detection threshold
MIN_MASS_SIZE_MM = 2.0  # Masses smaller than 2mm are considered non-detectable

# Define imaging feature prompts for VLM queries
HOMOGENEOUS_IMAGING_FEATURES = [
    "FINDINGS: The renal mass appears homogeneous with a thin or imperceptible wall, no mural nodule, septa or calcification."
]

HETEROGENEOUS_IMAGING_FEATURES = [
    "FINDINGS: The renal mass appears heterogeneous with thick or irregular wall, mural nodule, septa or calcification."
]

TSTC_HOMOGENEOUS_FEATURES = [
    "FINDINGS: The renal mass is too small to characterize but appears homogeneous."
]

LIKELY_BENIGN_CYST_FEATURES = [
    "FINDINGS: The renal mass is homogeneous and visually much lower or much higher than the unenhanced renal parenchyma, probably a benign cystic lesion."
]

# Decision paths from the guidelines
DECISION_PATHS = [
    'Contrast-enhanced CT; Incidental renal mass (Only contrast-enhanced CT available, not completely characterized. Does not contain fat); TSTC, homogeneous; Likely benign cyst; No further W/U',
    'Contrast-enhanced CT; Incidental renal mass (Only contrast-enhanced CT available, not completely characterized. Does not contain fat); TSTC, homogeneous; Inconclusive evaluation; Indeterminate (WO&W MR preferred or WO&W CT within 6-12 months); CT with IV contrast',
    'Contrast-enhanced CT; Incidental renal mass (Only contrast-enhanced CT available, not completely characterized. Does not contain fat); Homogeneous (thin or imperceptible wall, no mural nodule, septa or calcification); -10 to 20 HU; Benign cyst; No further W/U',
    'Contrast-enhanced CT; Incidental renal mass (Only contrast-enhanced CT available, not completely characterized. Does not contain fat); Homogeneous (thin or imperceptible wall, no mural nodule, septa or calcification); >20 HU; Solid/complicated cystvhic mass; Indeterminate (Recommend WO&W MR or WO&W CT); CT with IV contrast',
    'Contrast-enhanced CT; Incidental renal mass (Only contrast-enhanced CT available, not completely characterized. Does not contain fat); Heterogeneous (thick or irregular wall, mural nodule, septa or calcification); Indeterminate (Recommend WO&W MR or WO&W CT); CT with IV contrast',
    'Findings: NO RENAL MASS DETECTED ON CT; Decision: No further follow-up required'
]

# Default empty patient result
DEFAULT_NO_MASS_RESULT = {
    "final_recommendation": "No further follow-up required",
    "file_path": "",
    "decision_path": DECISION_PATHS[5],
    "imaging_feature_type": "No mass detected",
    "lesion_size": 0,
    "age": None,
    "other_patient_information": "No additional information available",
    "imaging_features_similarities": [],
    "background_risk": False
}


def parse_arguments() -> argparse.Namespace:
    """
    Parse command line arguments.
    
    Returns:
        argparse.Namespace: Parsed command line arguments
    """
    parser = argparse.ArgumentParser(description="Renal Mass Diagnostic Pipeline")
    parser.add_argument(
        "-i", "--input", 
        required=True, 
        help="Path to the input NIfTI index file"
    )
    parser.add_argument(
        "-o", "--output", 
        required=True, 
        help="Path to the output folder for storing results and segmentations"
    )
    parser.add_argument(
        "-a", "--age-file", 
        help="Path to JSON file containing patient age information"
    )
    parser.add_argument(
        "-r", "--reuse-existing-segmentation", 
        action="store_true", 
        help="Reuse existing segmentations stored in the output folder"
    )
    parser.add_argument(
        "-v", "--verbose", 
        action="store_true", 
        help="Increase output verbosity"
    )
    parser.add_argument(
        "-m", "--measure-type", 
        choices=["3d", "2d", "bounding_circle"], 
        default="3d", 
        help="Method to measure mass size: 3d, 2d, or bounding_circle"
    )
    
    return parser.parse_args()


def load_ages(age_file_path: Optional[str]) -> Dict[str, int]:
    """
    Load patient age information from a JSON file.
    
    Args:
        age_file_path (Optional[str]): Path to the age information JSON file
        
    Returns:
        Dict[str, int]: Dictionary mapping patient scan paths to ages
    """
    ages = {}
    
    if age_file_path and os.path.exists(age_file_path):
        try:
            with open(age_file_path, 'r') as f:
                ages = json.load(f)
            logger.info(f"Successfully loaded age information for {len(ages)} patients")
        except (json.JSONDecodeError, IOError) as e:
            logger.error(f"Error loading age file: {e}")
    else:
        logger.warning("No age file provided or file does not exist")
        
    return ages


def split_masks(mass_segmentation: np.ndarray) -> List[np.ndarray]:
    """
    Split a mass segmentation into individual masks for each detected mass.
    
    Args:
        mass_segmentation (np.ndarray): 3D array of segmentation mask
        
    Returns:
        List[np.ndarray]: List of individual binary masks, one for each mass
    """
    if mass_segmentation is None or mass_segmentation.size == 0:
        logger.warning("Empty mass segmentation provided")
        return []
        
    labeled_array, num_features = label(mass_segmentation)
    logger.info(f"Number of tumors detected: {num_features}")
    
    if num_features == 0:
        return []
        
    individual_masks = [(labeled_array == tumor_label) for tumor_label in range(1, num_features + 1)]
    return individual_masks


def is_mass_tstc(mass_size_mm: float) -> bool:
    """
    Determine if a mass is Too Small To Characterize (TSTC).
    
    Args:
        mass_size_mm (float): Mass size in millimeters
        
    Returns:
        bool: True if the mass is TSTC, False otherwise
    """
    # TSTC threshold - small but detectable masses
    TSTC_THRESHOLD_MM = 10.0
    return MIN_MASS_SIZE_MM <= mass_size_mm < TSTC_THRESHOLD_MM


def is_mass_homogeneous(nifti_file: str, mask: np.ndarray, vlm: MerlinCTAbdomenVLM) -> Tuple[bool, List[Dict[str, Any]]]:
    """
    Determine if a mass is homogeneous using the VLM.
    
    Args:
        nifti_file (str): Path to the CT scan NIfTI file
        mask (np.ndarray): Binary mask of the mass
        vlm (MerlinCTAbdomenVLM): Instance of the vision-language model
        
    Returns:
        Tuple[bool, List[Dict[str, Any]]]: Boolean indicating if the mass is homogeneous and similarity scores
    """
    # Query the VLM for both homogeneous and heterogeneous features
    questions = HOMOGENEOUS_IMAGING_FEATURES + HETEROGENEOUS_IMAGING_FEATURES
    similarities = vlm.image_text_matching(nifti_image_paths=[nifti_file], questions=questions)
    
    # Check if similarities is valid
    if not similarities or len(similarities) < 2:
        logger.warning("Invalid similarity results from VLM")
        return True, []  # Default to homogeneous if query fails
    
    # Compare similarities - higher score for homogeneous vs heterogeneous
    homogeneous_score = similarities[0].get("similarity", 0)
    heterogeneous_score = similarities[1].get("similarity", 0)
    
    is_homogeneous = homogeneous_score > heterogeneous_score
    
    logger.info(f"Mass homogeneity assessment: Homogeneous score={homogeneous_score}, "
                f"Heterogeneous score={heterogeneous_score}, Is homogeneous={is_homogeneous}")
    
    return is_homogeneous, similarities


def is_likely_benign_cyst(nifti_file: str, mask: np.ndarray, vlm: MerlinCTAbdomenVLM) -> Tuple[bool, List[Dict[str, Any]]]:
    """
    Determine if a homogeneous mass is likely a benign cyst using the VLM.
    
    Args:
        nifti_file (str): Path to the CT scan NIfTI file
        mask (np.ndarray): Binary mask of the mass
        vlm (MerlinCTAbdomenVLM): Instance of the vision-language model
        
    Returns:
        Tuple[bool, List[Dict[str, Any]]]: Boolean indicating if the mass is likely a benign cyst and similarity scores
    """
    # Query the VLM for features of a likely benign cyst
    similarities = vlm.image_text_matching(nifti_image_paths=[nifti_file], questions=LIKELY_BENIGN_CYST_FEATURES)
    
    # Check if similarities is valid
    if not similarities:
        logger.warning("Invalid similarity results from VLM when checking for benign cyst")
        return False, []  # Default to not benign if query fails
    
    # If similarity score is high, consider it likely benign
    benign_score = similarities[0].get("similarity", 0)
    is_benign = benign_score > 0.6  # Threshold can be adjusted
    
    logger.info(f"Likely benign cyst assessment: Score={benign_score}, Is likely benign={is_benign}")
    
    return is_benign, similarities


def get_mass_hu_value(scan_data: np.ndarray, mask: np.ndarray) -> float:
    """
    Calculate the mean Hounsfield Unit (HU) value for a mass.
    
    Args:
        scan_data (np.ndarray): 3D array of CT scan data in HU
        mask (np.ndarray): Binary mask of the mass
        
    Returns:
        float: Mean HU value of the mass
    """
    try:
        mean_hu = calculate_hu_of_a_tumor(mask=mask, scan=scan_data)
        logger.info(f"Mean HU value of mass: {mean_hu}")
        return mean_hu
    except Exception as e:
        logger.error(f"Error calculating HU value: {e}")
        return 0.0


def get_patient_age(file_path: str, age_dict: Dict[str, int]) -> Optional[int]:
    """
    Get patient age from the age dictionary.
    
    Args:
        file_path (str): Path to the patient's scan file
        age_dict (Dict[str, int]): Dictionary mapping scan paths to patient ages
        
    Returns:
        Optional[int]: Patient age if available, None otherwise
    """
    # Normalize the file path for comparison
    normalized_path = os.path.normpath(file_path)
    
    # Check if the file path exists in the age dictionary
    age = age_dict.get(normalized_path)
    
    if age is not None:
        logger.info(f"Found age {age} for patient scan: {file_path}")
    else:
        logger.warning(f"Age information not available for scan: {file_path}")
        
    return age


def evaluate_renal_mass(
    nifti_file: str, 
    output_folder: str, 
    measure_type: str, 
    reuse_segmentation: bool,
    age_dict: Dict[str, int],
    vlm: MerlinCTAbdomenVLM
) -> Dict[str, Any]:
    """
    Evaluate a renal mass according to the diagnostic pipeline.
    
    Args:
        nifti_file (str): Path to the CT scan NIfTI file
        output_folder (str): Path to the output folder for segmentation results
        measure_type (str): Method to measure mass size ("3d", "2d", or "bounding_circle")
        reuse_segmentation (bool): Whether to reuse existing segmentations
        age_dict (Dict[str, int]): Dictionary mapping scan paths to patient ages
        vlm (MerlinCTAbdomenVLM): Instance of the vision-language model
        
    Returns:
        Dict[str, Any]: Dictionary containing the evaluation results
    """
    logger.info(f"Evaluating renal mass in scan: {nifti_file}")
    
    # Initialize result with default values
    result = DEFAULT_NO_MASS_RESULT.copy()
    result["file_path"] = nifti_file
    result["age"] = get_patient_age(nifti_file, age_dict)
    
    # Create segmentation output directory
    segmentation_dir = os.path.join(output_folder, "segmentations")
    os.makedirs(segmentation_dir, exist_ok=True)
    
    # Get the base name of the scan file for the segmentation output
    scan_basename = os.path.basename(os.path.dirname(nifti_file))
    segmentation_output = os.path.join(segmentation_dir, f"{scan_basename}.nii.gz")
    
    try:
        # Load the scan
        nib_img = nib.load(nifti_file)
        scan_data = nib_img.get_fdata()
        
        organ = "pancreas"
        segmentation_map = "files/filenames/PANCREAS/pancreas_small_map_to_seg_location.json"
        def load_segmentation_map(segmentation_map_path):
            with open(segmentation_map_path, 'r') as f:
                segmentation_map = json.load(f)
            return segmentation_map

        segmentation_map = load_segmentation_map(segmentation_map)
        existing_segmentation_path = segmentation_map.get(nifti_file)
        # Get kidney mass segmentations
        segmentation_results = get_mass_segmentations(
            nifti_file=nifti_file,
            output=segmentation_output,
            reuse_existing_segmentation=reuse_segmentation,
            organ="pancreas",
            existing_segmentation_path=existing_segmentation_path
        )
        
        if not segmentation_results:
            logger.warning(f"No segmentation results for: {nifti_file}")
            return result
            
        # Extract segmentation data and voxel spacing
        segmentation_data = segmentation_results.get("fdata")
        voxel_spacing = segmentation_results.get("voxel_spacing")
        
        if segmentation_data is None or voxel_spacing is None:
            logger.warning("Missing segmentation data or voxel spacing")
            return result
            
        # Split the segmentation into individual masses
        individual_masks = split_masks(segmentation_data)
        
        if not individual_masks:
            logger.info(f"No masses detected in: {nifti_file}")
            return result
            
        # Process each detected mass
        mass_sizes_mm = []
        mass_hu_values = []
        mass_features = []
        
        for i, mask in enumerate(individual_masks):
            # Calculate mass size in mm
            mass_size_mm = MassSizeCalculator.calculate(
                mask=mask, 
                voxel_spacing=voxel_spacing, 
                method=measure_type,
                unit="mm"
            )
            
            # Skip masses that are too small to be detected
            if mass_size_mm < MIN_MASS_SIZE_MM:
                logger.info(f"Mass {i+1} is too small to be detected ({mass_size_mm} mm)")
                continue
                
            mass_sizes_mm.append(mass_size_mm)
            
            # Calculate HU value
            hu_value = get_mass_hu_value(scan_data, mask)
            mass_hu_values.append(hu_value)
            
            # Get mass features
            is_homogeneous, homogeneity_similarities = is_mass_homogeneous(nifti_file, mask, vlm)
            mass_features.append({
                "size_mm": mass_size_mm,
                "hu_value": hu_value,
                "is_homogeneous": is_homogeneous,
                "similarities": homogeneity_similarities
            })
        
        # If all masses are too small, return no mass detected
        if not mass_sizes_mm:
            logger.info(f"All detected masses are too small (<{MIN_MASS_SIZE_MM} mm)")
            return result
            
        # Use the largest mass for the decision tree
        largest_mass_index = mass_sizes_mm.index(max(mass_sizes_mm))
        largest_mass_size = mass_sizes_mm[largest_mass_index]
        largest_mass_hu = mass_hu_values[largest_mass_index]
        largest_mass = individual_masks[largest_mass_index]
        largest_mass_features = mass_features[largest_mass_index]
        
        # Decision tree implementation
        result["lesion_size"] = largest_mass_size
        result["imaging_features_similarities"] = largest_mass_features["similarities"]
        
        # Decision tree for renal mass
        is_homogeneous = largest_mass_features["is_homogeneous"]
        
        # Check if the mass is TSTC (Too Small To Characterize)
        if is_mass_tstc(largest_mass_size):
            # Branch for TSTC, homogeneous
            if is_homogeneous:
                result["imaging_feature_type"] = "TSTC, homogeneous"
                
                # Check if it's a likely benign cyst
                is_benign, benign_similarities = is_likely_benign_cyst(nifti_file, largest_mass, vlm)
                
                if is_benign:
                    # TSTC, homogeneous, Likely benign cyst
                    result["decision_path"] = DECISION_PATHS[0]
                    result["final_recommendation"] = "No further W/U"
                else:
                    # TSTC, homogeneous, Inconclusive evaluation
                    result["decision_path"] = DECISION_PATHS[1]
                    result["final_recommendation"] = "CT with IV contrast"
            else:
                # If TSTC but heterogeneous, follow the heterogeneous path
                result["imaging_feature_type"] = "Heterogeneous"
                result["decision_path"] = DECISION_PATHS[4]
                result["final_recommendation"] = "CT with IV contrast"
        else:
            # Branch for non-TSTC masses
            if is_homogeneous:
                result["imaging_feature_type"] = "Homogeneous"
                
                # Check HU value
                if -10 <= largest_mass_hu <= 20:
                    # Homogeneous, -10 to 20 HU, Benign cyst
                    result["decision_path"] = DECISION_PATHS[2]
                    result["final_recommendation"] = "No further W/U"
                else:
                    # Homogeneous, >20 HU, Solid/complicated cystic mass
                    result["decision_path"] = DECISION_PATHS[3]
                    result["final_recommendation"] = "CT with IV contrast"
            else:
                # Heterogeneous mass
                result["imaging_feature_type"] = "Heterogeneous"
                result["decision_path"] = DECISION_PATHS[4]
                result["final_recommendation"] = "CT with IV contrast"
                
        return result
        
    except Exception as e:
        logger.error(f"Error evaluating renal mass: {e}", exc_info=True)
        return result


def main():
    """
    Main function to run the renal mass diagnostic pipeline.
    """
    # Parse command line arguments
    args = parse_arguments()
    
    # Configure logging level
    if args.verbose:
        logger.setLevel(logging.DEBUG)
        
    logger.info("Starting renal mass diagnostic pipeline")
    
    # Create output directory if it doesn't exist
    os.makedirs(args.output, exist_ok=True)
    
    # Load patient ages if age file is provided
    age_dict = load_ages(args.age_file)
    
    # Read the index file
    try:
        with open(args.input, 'r') as f:
            nifti_files = [line.strip() for line in f.readlines() if line.strip()]
    except IOError as e:
        logger.error(f"Error reading input file: {e}")
        return
        
    logger.info(f"Found {len(nifti_files)} scan files to process")
    
    # Initialize VLM model
    vlm = MerlinCTAbdomenVLM()
    logger.info("Initialized vision-language model")
    
    # Process each scan
    results = []
    
    for nifti_file in nifti_files:
        # Skip if file doesn't exist
        if not os.path.exists(nifti_file):
            logger.warning(f"File does not exist: {nifti_file}")
            continue
            
        # Evaluate the renal mass
        result = evaluate_renal_mass(
            nifti_file=nifti_file,
            output_folder=args.output,
            measure_type=args.measure_type,
            reuse_segmentation=args.reuse_existing_segmentation,
            age_dict=age_dict,
            vlm=vlm
        )
        
        results.append(result)
        logger.info(f"Completed evaluation for: {nifti_file}")
        
    # Convert results to a pandas DataFrame and save to JSON
    output_file = os.path.join(args.output, "all_predictions.json")
    
    try:
        df = pd.DataFrame(results)
        with open(output_file, 'w') as f:
            df.to_json(f, orient='records', indent=4)
        logger.info(f"Results saved to: {output_file}")
    except Exception as e:
        logger.error(f"Error saving results: {e}")
        
    # Write results to a file using the provided utility
    try:
        write_results_to_a_file(results=results, file_path=output_file)
        logger.info(f"Results also written using utility to: {output_file}")
    except Exception as e:
        logger.error(f"Error writing results with utility: {e}")
    
    logger.info("Renal mass diagnostic pipeline completed")


if __name__ == "__main__":
    main()