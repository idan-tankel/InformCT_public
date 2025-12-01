#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Renal Mass Validation Script

This script validates the diagnostic pipeline for incidental renal masses in CT images
according to the provided decision tree.
"""

import os
import argparse
import json
import logging
import sys
import time
from typing import Dict, List, Tuple, Literal, Optional, Any
import numpy as np
import pandas as pd
import nibabel as nib
from scipy.ndimage import label

# Local imports from core.integrations
from core.integrations.mass_segmentation import get_mass_segmentations
from core.utils.mass_size_calculator import MassSizeCalculator
from core.integrations.visual_question_answering.CTAbdomenVLM import MerlinCTAbdomenVLM
from core.utils.logging import write_results_to_a_file
from core.utils.hu_calibration import calculate_hu_of_a_tumor

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("renal_mass_validation.log"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Constants for query features
HOMOGENEOUS_FEATURES = [
    "Is the renal mass homogeneous with a thin or imperceptible wall, no mural nodule, septa or calcification?",
    "Does the renal mass appear homogeneous with uniform density throughout?",
]

HETEROGENEOUS_FEATURES = [
    "Does the renal mass show heterogeneity with thick or irregular wall, mural nodule, septa or calcification?",
    "Is there any evidence of thick or irregular wall, mural nodule, septa, or calcification in the renal mass?",
]

LIKELY_BENIGN_FEATURES = [
    "Does the renal mass appear visually much lower or much higher than the unenhanced renal parenchyma, suggesting a benign cystic lesion?",
    "Is the renal mass visually much lower or much higher in density compared to unenhanced renal parenchyma?"
]

INCONCLUSIVE_FEATURES = [
    "Is the evaluation of the renal mass inconclusive based on subjective assessment?",
    "Is it difficult to conclusively characterize this renal mass based on visual assessment alone?",
]

# Possible decision paths
DECISION_PATHS = [
    'Contrast-enhanced CT; Incidental renal mass (Only contrast-enhanced CT available, not completely characterized. Does not contain fat); TSTC, homogeneous; Likely benign cyst; No further W/U',
    'Contrast-enhanced CT; Incidental renal mass (Only contrast-enhanced CT available, not completely characterized. Does not contain fat); TSTC, homogeneous; Inconclusive evaluation; Indeterminate (WO&W MR preferred or WO&W CT within 6-12 months); CT with IV contrast',
    'Contrast-enhanced CT; Incidental renal mass (Only contrast-enhanced CT available, not completely characterized. Does not contain fat); Homogeneous (thin or imperceptible wall, no mural nodule, septa or calcification); -10 to 20 HU; Benign cyst; No further W/U',
    'Contrast-enhanced CT; Incidental renal mass (Only contrast-enhanced CT available, not completely characterized. Does not contain fat); Homogeneous (thin or imperceptible wall, no mural nodule, septa or calcification); >20 HU; Solid/complicated cystvhic mass; Indeterminate (Recommend WO&W MR or WO&W CT); CT with IV contrast',
    'Contrast-enhanced CT; Incidental renal mass (Only contrast-enhanced CT available, not completely characterized. Does not contain fat); Heterogeneous (thick or irregular wall, mural nodule, septa or calcification); Indeterminate (Recommend WO&W MR or WO&W CT); CT with IV contrast',
    'Findings: NO RENAL MASS DETECTED ON CT; Decision: No further follow-up required'
]

def parse_arguments() -> argparse.Namespace:
    """
    Parse command line arguments.
    
    Returns:
        argparse.Namespace: Parsed command line arguments
    """
    parser = argparse.ArgumentParser(description='Validate renal mass diagnostic pipeline on CT images')
    parser.add_argument('-i', '--input', required=True, help='Input nii index file with list of nii files')
    parser.add_argument('-o', '--output', required=True, help='Output folder for results and segmentations')
    parser.add_argument('-a', '--age-file', help='JSON file containing patient ages by scan path')
    parser.add_argument('-r', '--reuse-existing-segmentation', action='store_true', 
                        help='Reuse existing segmentations stored in the output folder')
    parser.add_argument('-v', '--verbose', action='store_true', help='Increase verbosity of the run')
    parser.add_argument('-m', '--measure-type', help='Measurement type for lesion size calculation')
    return parser.parse_args()

def load_age_data(age_file_path: str) -> Dict[str, int]:
    """
    Load patient age data from JSON file.
    
    Args:
        age_file_path (str): Path to the JSON file containing patient ages
        
    Returns:
        Dict[str, int]: Dictionary mapping scan paths to patient ages
    """
    if not age_file_path or not os.path.exists(age_file_path):
        logger.warning(f"Age file not found or not provided: {age_file_path}")
        return {}
    
    try:
        with open(age_file_path, 'r') as f:
            age_data = json.load(f)
        return age_data
    except Exception as e:
        logger.error(f"Error loading age data: {e}")
        return {}

def split_masks(mass_segmentation: np.ndarray) -> List[np.ndarray]:
    """
    Split a mass segmentation into individual masks for each detected mass.
    
    Args:
        mass_segmentation (np.ndarray): The segmentation mask containing all masses
        
    Returns:
        List[np.ndarray]: List of individual binary masks, one for each mass
    """
    # Ensure mass_segmentation is a numpy array
    if not isinstance(mass_segmentation, np.ndarray):
        logger.error("Mass segmentation is not a numpy array")
        return []
    
    # Check if mass_segmentation has any positive values
    if np.max(mass_segmentation) == 0:
        logger.info("No masses found in segmentation")
        return []
        
    # Label connected components in the segmentation
    labeled_array, num_features = label(mass_segmentation)
    logger.info(f"Number of masses detected: {num_features}")
    
    # Create individual masks for each labeled component
    individual_masks = [(labeled_array == tumor_label) for tumor_label in range(1, num_features + 1)]
    return individual_masks

def is_too_small_to_characterize(mass_size: float) -> bool:
    """
    Determine if a mass is too small to characterize (TSTC).
    
    Args:
        mass_size (float): Size of the mass in mm
        
    Returns:
        bool: True if the mass is too small to characterize, False otherwise
    """
    # Define threshold for TSTC (e.g., less than 10mm)
    TSTC_THRESHOLD = 10.0  # mm
    return mass_size < TSTC_THRESHOLD

def is_mass_homogeneous(nii_file: str, mask: np.ndarray, model: MerlinCTAbdomenVLM) -> bool:
    """
    Determine if a mass is homogeneous based on VLM assessment.
    
    Args:
        nii_file (str): Path to the NIfTI file
        mask (np.ndarray): Binary mask of the mass
        model (MerlinCTAbdomenVLM): Visual language model for CT abdomen
        
    Returns:
        bool: True if the mass is determined to be homogeneous, False otherwise
    """
    results = model.image_text_matching(
        nifti_image_paths=[nii_file],
        questions=HOMOGENEOUS_FEATURES
    )
    
    # Average the similarities across different homogeneous feature questions
    similarities = [result.get("similarity", 0) for result in results]
    avg_similarity = sum(similarities) / len(similarities) if similarities else 0
    
    # Also check if heterogeneous (for confirmation)
    heterogeneous_results = model.image_text_matching(
        nifti_image_paths=[nii_file],
        questions=HETEROGENEOUS_FEATURES
    )
    heterogeneous_similarities = [result.get("similarity", 0) for result in heterogeneous_results]
    avg_heterogeneous_similarity = sum(heterogeneous_similarities) / len(heterogeneous_similarities) if heterogeneous_similarities else 0
    
    # Logic: if homogeneous similarity is higher than heterogeneous, consider it homogeneous
    return avg_similarity > avg_heterogeneous_similarity

def is_likely_benign_cyst(nii_file: str, mask: np.ndarray, model: MerlinCTAbdomenVLM) -> bool:
    """
    Determine if a mass is likely a benign cyst based on VLM assessment.
    
    Args:
        nii_file (str): Path to the NIfTI file
        mask (np.ndarray): Binary mask of the mass
        model (MerlinCTAbdomenVLM): Visual language model for CT abdomen
        
    Returns:
        bool: True if the mass is likely a benign cyst, False otherwise
    """
    results = model.image_text_matching(
        nifti_image_paths=[nii_file],
        questions=LIKELY_BENIGN_FEATURES
    )
    
    similarities = [result.get("similarity", 0) for result in results]
    avg_similarity = sum(similarities) / len(similarities) if similarities else 0
    
    # Threshold for considering it a likely benign cyst
    BENIGN_THRESHOLD = 0.7
    return avg_similarity > BENIGN_THRESHOLD

def is_evaluation_inconclusive(nii_file: str, mask: np.ndarray, model: MerlinCTAbdomenVLM) -> bool:
    """
    Determine if the evaluation of a mass is inconclusive based on VLM assessment.
    
    Args:
        nii_file (str): Path to the NIfTI file
        mask (np.ndarray): Binary mask of the mass
        model (MerlinCTAbdomenVLM): Visual language model for CT abdomen
        
    Returns:
        bool: True if the evaluation is inconclusive, False otherwise
    """
    results = model.image_text_matching(
        nifti_image_paths=[nii_file],
        questions=INCONCLUSIVE_FEATURES
    )
    
    similarities = [result.get("similarity", 0) for result in results]
    avg_similarity = sum(similarities) / len(similarities) if similarities else 0
    
    # Threshold for considering it inconclusive
    INCONCLUSIVE_THRESHOLD = 0.6
    return avg_similarity > INCONCLUSIVE_THRESHOLD

def evaluate_renal_mass(
    nii_file: str,
    output_folder: str,
    age: Optional[int],
    measure_type: str,
    reuse_existing_segmentation: bool,
    model: MerlinCTAbdomenVLM,
    verbose: bool,
    nii_to_segmentation: Dict # was changed by us
) -> Dict[str, Any]:
    """
    Evaluate a renal mass according to the diagnostic pipeline.
    
    Args:
        nii_file (str): Path to the NIfTI file
        output_folder (str): Output folder for segmentations
        age (Optional[int]): Patient age if available
        measure_type (str): Measurement type for mass size calculation (3d, 2d, bounding_circle)
        reuse_existing_segmentation (bool): Whether to reuse existing segmentations
        model (MerlinCTAbdomenVLM): Visual language model for CT abdomen
        verbose (bool): Whether to increase verbosity
        
    Returns:
        Dict[str, Any]: Dictionary containing evaluation results
    """
    """
    Evaluate a renal mass according to the diagnostic pipeline.
    
    Args:
        nii_file (str): Path to the NIfTI file
        output_folder (str): Output folder for segmentations
        age (Optional[int]): Patient age if available
        measure_type (str): Measurement type for mass size calculation
        reuse_existing_segmentation (bool): Whether to reuse existing segmentations
        model (MerlinCTAbdomenVLM): Visual language model for CT abdomen
        verbose (bool): Whether to increase verbosity
        
    Returns:
        Dict[str, Any]: Dictionary containing evaluation results
    """
    # Ensure output folder exists
    os.makedirs(output_folder, exist_ok=True)
    
    # Get scan basename for segmentation output
    scan_basename = os.path.basename(nii_file).split('.')[0]
    segmentation_output_folder = os.path.join(output_folder, f"segmentation_output")
    # os.makedirs(segmentation_output_folder, exist_ok=True)
    nii_to_segmentation
    if verbose:
        logger.info(f"Processing file: {nii_file}")
        logger.info(f"Output folder: {segmentation_output_folder}")
        logger.info(f"Measure type: {measure_type}")
        logger.info(f"Patient age: {age if age is not None else 'Unknown'}")
    
    # Initialize result dictionary
    result = {
        "file_path": nii_file,
        "age": age,
        "lesion_size": None,
        "imaging_feature_type": None,
        "other_patient_information": "Limited patient information available",
        "imaging_features_similarities": {},
        "background_risk": "Low",
        "decision_path": None,
        "final_recommendation": None
    }
    
    try:
        # Get mass segmentations
        segmentation_path = nii_to_segmentation.get(nii_file) 
        segmentation_results = get_mass_segmentations(
            nifti_file=nii_file,
            output=segmentation_output_folder,
            reuse_existing_segmentation=reuse_existing_segmentation,
            organ="renal",
            existing_segmentation_path=segmentation_path
        )
        
        # Get the segmentation volume data
        seg_volume = segmentation_results.get("fdata")
        voxel_spacing = segmentation_results.get("voxel_spacing")
        
        # Check if any masses were detected
        if seg_volume is None or np.max(seg_volume) == 0:
            result["decision_path"] = DECISION_PATHS[5]  # No mass detected
            result["final_recommendation"] = "No further follow-up required"
            return result
        
        # Split into individual masks
        individual_masks = split_masks(seg_volume)
        
        # If no masses after splitting, return no mass detected
        if len(individual_masks) == 0:
            result["decision_path"] = DECISION_PATHS[5]  # No mass detected
            result["final_recommendation"] = "No further follow-up required"
            return result
        
        # Find the largest mass
        largest_mask = None
        largest_mass_size = 0
        
        for mask in individual_masks:
            # Calculate mass size
            mass_size = MassSizeCalculator.calculate(
                mask=mask,
                voxel_spacing=voxel_spacing,
                method=measure_type,
                unit="mm"
            )
            
            if mass_size > largest_mass_size:
                largest_mass_size = mass_size
                largest_mask = mask
        
        # Check if the largest mass is too small (< 2mm)
        if largest_mass_size < 2.0:
            result["lesion_size"] = largest_mass_size
            result["decision_path"] = DECISION_PATHS[5]  # No mass detected
            result["final_recommendation"] = "No further follow-up required"
            return result
        
        # Store the largest mass size
        result["lesion_size"] = largest_mass_size
        
        # Load the NIfTI scan data for HU calculation
        nii_img = nib.load(nii_file)
        scan_data = nii_img.get_fdata()
        
        # Calculate mean HU value of the largest mass
        mean_hu = calculate_hu_of_a_tumor(mask=largest_mask, scan=scan_data)
        
        # Apply the decision tree based on characteristics
        # Decision tree logic starts here
        
        # Cache feature evaluation results to avoid redundant calculations
        is_homogeneous = is_mass_homogeneous(nii_file, largest_mask, model)
        is_benign_cyst = is_likely_benign_cyst(nii_file, largest_mask, model)
        is_inconclusive = is_evaluation_inconclusive(nii_file, largest_mask, model)
        
        # Store these evaluations in the result
        result["imaging_features_similarities"]["homogeneity"] = is_homogeneous
        result["imaging_features_similarities"]["benign_cyst"] = is_benign_cyst
        result["imaging_features_similarities"]["inconclusive"] = is_inconclusive
        
        # First check if too small to characterize (TSTC)
        if is_too_small_to_characterize(largest_mass_size):
            # For TSTC masses, check if homogeneous
            if is_homogeneous:
                # TSTC and homogeneous: check if likely benign cyst
                if is_benign_cyst:
                    # TSTC, homogeneous, likely benign cyst
                    result["imaging_feature_type"] = "TSTC, homogeneous, likely benign cyst"
                    result["decision_path"] = DECISION_PATHS[0]
                    result["final_recommendation"] = "No further W/U"
                else:
                    # TSTC, homogeneous, but inconclusive evaluation
                    if is_inconclusive:
                        result["imaging_feature_type"] = "TSTC, homogeneous, inconclusive evaluation"
                        result["decision_path"] = DECISION_PATHS[1]
                        result["final_recommendation"] = "CT with IV contrast"
                    else:
                        # Default to likely benign if not clearly inconclusive
                        result["imaging_feature_type"] = "TSTC, homogeneous, likely benign cyst"
                        result["decision_path"] = DECISION_PATHS[0]
                        result["final_recommendation"] = "No further W/U"
            else:
                # TSTC but heterogeneous - handled as heterogeneous
                result["imaging_feature_type"] = "TSTC, heterogeneous"
                result["decision_path"] = DECISION_PATHS[4]
                result["final_recommendation"] = "CT with IV contrast"
        else:
            # Not TSTC, evaluate based on homogeneity and HU values
            if is_homogeneous:
                # Homogeneous: check HU value
                if -10 <= mean_hu <= 20:
                    # Homogeneous, -10 to 20 HU: Benign cyst
                    result["imaging_feature_type"] = "Homogeneous, -10 to 20 HU, benign cyst"
                    result["decision_path"] = DECISION_PATHS[2]
                    result["final_recommendation"] = "No further W/U"
                else:
                    # Homogeneous, >20 HU: Solid/complicated cystic mass
                    result["imaging_feature_type"] = "Homogeneous, >20 HU, solid/complicated cystic mass"
                    result["decision_path"] = DECISION_PATHS[3]
                    result["final_recommendation"] = "CT with IV contrast"
            else:
                # Heterogeneous: thick or irregular wall, mural nodule, septa or calcification
                result["imaging_feature_type"] = "Heterogeneous, thick or irregular wall, mural nodule, septa or calcification"
                result["decision_path"] = DECISION_PATHS[4]
                result["final_recommendation"] = "CT with IV contrast"
        
        # Store evaluation results (reuse previously calculated values instead of recalculating)
        result["imaging_features_similarities"]["mean_hu"] = mean_hu
        # Other similarities are already calculated in the decision tree logic, so we don't need to recalculate them
        
        return result
            
    except Exception as e:
        logger.error(f"Error processing file {nii_file}: {e}")
        # In case of error, return a safe fallback
        result["decision_path"] = "Error in processing"
        result["final_recommendation"] = "Error in processing, further manual evaluation required"
        return result

def main() -> None:
    """
    Main function to run the renal mass validation script.
    """
    # Parse command line arguments
    args = parse_arguments()
    
    # Ensure output directory exists
    os.makedirs(args.output, exist_ok=True)
    
    # Set up logging based on verbosity
    if args.verbose:
        logger.setLevel(logging.DEBUG)
    
    # Load age data if provided
    age_data = load_age_data(args.age_file) if args.age_file else {}
    
    # Initialize VLM model
    model = MerlinCTAbdomenVLM()
    
    # Read the input file listing NIfTI files
    try:
        with open(args.input, 'r') as f:
            nii_files = [line.strip() for line in f.readlines() if line.strip()]
    except Exception as e:
        logger.error(f"Error reading input file: {e}")
        return
    
    logger.info(f"Found {len(nii_files)} NIfTI files to process")
    
    # Process each NIfTI file
    results = []
    for nii_file in nii_files:
        # Get patient age if available
        age = age_data.get(nii_file) if age_data else None
        
        # Determine measure_type (handle both string and numeric inputs)
        measure_type = args.measure_type
        if measure_type == "3" or measure_type == 3:
            measure_type = "3d"
        elif measure_type == "2" or measure_type == 2:
            measure_type = "2d"
        elif measure_type is None:
            measure_type = "3d"  # Default to 3d if not specified
            
        if args.verbose:
            logger.info(f"Using measurement type: {measure_type}")
        
        nii_to_segmentation = get_segmentation_index()
        
        # Evaluate the renal mass
        result = evaluate_renal_mass(
            nii_file=nii_file,
            output_folder=args.output,
            age=age,
            measure_type=measure_type,
            reuse_existing_segmentation=args.reuse_existing_segmentation,
            model=model,
            verbose=args.verbose,
            nii_to_segmentation=nii_to_segmentation
        )
        
        # Add to results list
        results.append(result)
        
        if args.verbose:
            logger.info(f"Completed evaluation for {nii_file}")
            logger.info(f"Result: {result['final_recommendation']}")
    
    # Convert results to DataFrame and save as JSON
    results_df = pd.DataFrame(results)
    results_json_path = os.path.join(args.output, "all_predictions.json")
    results_df.to_json(results_json_path, orient="records", indent=4)
    
    logger.info(f"Results saved to {results_json_path}")
    
    # Also save results using the provided utility function
    write_results_to_a_file(
        results=results,
        file_path=os.path.join(args.output, "all_predictions_alt.json")
    )
    
    logger.info("Script execution completed successfully")

def get_segmentation_index():
    nii_to_segmentation = pd.read_json("/home/idan/map.json", orient="index").to_dict()[0]
    return nii_to_segmentation

if __name__ == "__main__":
    # Record start time
    start_time = time.time()
    
    # Execute main function
    main()
    
    # Record end time and log duration
    end_time = time.time()
    logger.info(f"Total execution time: {end_time - start_time:.2f} seconds")