#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Pancreatic Cyst Diagnostic Pipeline Validator

This script validates the diagnostic pipeline for pancreatic cysts in CT images
based on a decision tree of clinical guidelines.
"""

import argparse
import json
import logging
import os
import sys
from typing import Dict, List, Literal, Optional, Tuple, Union

import nibabel as nib
import numpy as np
import pandas as pd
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
        logging.FileHandler("pancreatic_cyst_diagnosis.log"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Define constants for imaging features
BENIGN_IMAGING_FEATURES = [
    "The pancreatic cyst has sharp margins, homogeneous low attenuation, no mural nodules, and no wall thickening"
]

SUSPICIOUS_IMAGING_FEATURES = [
    "The pancreatic cyst has ill-defined margins, heterogeneous density, mural thickening or nodularity, or thick septa"
]

MPD_COMMUNICATION_FEATURES = [
    "The pancreatic cyst shows clear communication with the main pancreatic duct"
]

MPD_DILATION_FEATURES = [
    "The main pancreatic duct is dilated to 7mm or greater"
]

MURAL_NODULE_FEATURES = [
    "The pancreatic cyst has mural nodules present"
]

WALL_THICKENING_FEATURES = [
    "The pancreatic cyst shows wall thickening"
]

BILIARY_OBSTRUCTION_FEATURES = [
    "There is evidence of extrahepatic biliary obstruction or jaundice"
]

SCA_FEATURES = [
    "The cyst has features consistent with serous cystadenoma, including microcystic appearance with central stellate scar or honeycomb pattern"
]

# Define possible decision paths
DECISION_PATHS = [
    '<65 years at presentation; <1.5 cm Incidental pancreatic cyst; Reimage q1y x 5 1,2*',
    '65-79 years at presentation; <1.5 cm Incidental pancreatic cyst; Reimage q2y x 5 1,2*',
    '1.5-2.5 cm Incidental pancreatic cyst. MPD communication established by imaging; 1.5-1.9 cm cyst; Reimage q1y x 5 then q2y x 2',
    '1.5-2.5 cm Incidental pancreatic cyst. MPD communication established by imaging; 2.0-2.5 cm cyst; Reimage q6mo x 4, then q1y x 2 then q2y x 3',
    '1.5-2.5 cm Incidental pancreatic cyst. MPD communication absent OR cannot be determined.; Appearance of any mural nodule, wall thickening, dilation of MPD ≥7mm, or extrahepatic biliary obstruction/jaundice; EUS/FNA',
    '1.5-2.5 cm Incidental pancreatic cyst. MPD communication absent OR cannot be determined.; Reimage q6mo x 4, then q1y x 2 then q2y x 3',
    '>2.5 cm Incidental pancreatic cyst; SCA; EUS/FNA',
    '>2.5 cm Incidental pancreatic cyst; Low Risk by Imaging; Reimage q6mos x 4',
    '>2.5 cm Incidental pancreatic cyst; High Risk by Imaging; EUS/FNA + Surgical consultation',
    'Incidental pancreatic cyst in patient ≥80 years old at presentation; Cyst ≤2.5 cm; Reimage q2y x 2 *',
    'Incidental pancreatic cyst in patient ≥80 years old at presentation; Cyst >2.5 cm; SCA 4',
    'Incidental pancreatic cyst in patient ≥80 years old at presentation; Cyst >2.5 cm; Low Risk by Imaging 5; Reimage q2y x 2 *',
    'Incidental pancreatic cyst in patient ≥80 years old at presentation; Cyst >2.5 cm; High Risk by Imaging 6',
    'Findings: NO PANCREAS MASS DETECTED ON CT; Decision: No further follow-up required'
]

def parse_arguments() -> argparse.Namespace:
    """
    Parse command line arguments.
    
    Returns:
        argparse.Namespace: Command line arguments
    """
    parser = argparse.ArgumentParser(description='Validate pancreatic cyst diagnostic pipeline')
    
    parser.add_argument('-i', '--input', 
                        required=True, 
                        help='Input file containing list of NIfTI files')
    
    parser.add_argument('-o', '--output', 
                        required=True, 
                        help='Output folder for results and segmentations')
    
    parser.add_argument('-a', '--age-file', 
                        help='JSON file containing patient ages by scan path')
    
    parser.add_argument('-r', '--reuse-existing-segmentation', 
                        action='store_true', 
                        help='Reuse existing segmentations stored in the output folder')
    
    parser.add_argument('-v', '--verbose', 
                        action='store_true', 
                        help='Increase verbosity of the run')
    
    parser.add_argument('-m', '--measure-type', 
                        choices=['3d', '2d', 'bounding_circle'], 
                        default='3d', 
                        help='Measurement type for lesion size')
    
    return parser.parse_args()

def load_age_data(age_file_path: Optional[str]) -> Dict[str, int]:
    """
    Load patient age data from a JSON file.
    
    Args:
        age_file_path (Optional[str]): Path to JSON file with patient ages
        
    Returns:
        Dict[str, int]: Dictionary mapping scan paths to patient ages
    """
    if not age_file_path:
        logger.info("No age file provided. Ages will be simulated.")
        return {}
    
    try:
        with open(age_file_path, 'r') as age_file:
            age_data = json.load(age_file)
        logger.info(f"Loaded age data for {len(age_data)} patients")
        return age_data
    except Exception as e:
        logger.error(f"Error loading age file: {e}")
        return {}

def split_masks(mass_segmentation: np.ndarray) -> List[np.ndarray]:
    """
    Split a segmentation mask into individual masks for each detected mass.
    
    Args:
        mass_segmentation (np.ndarray): Combined mass segmentation mask
        
    Returns:
        List[np.ndarray]: List of individual mass masks
    """
    # Label connected components
    labeled_array, num_features = label(mass_segmentation)
    logger.info(f"Number of masses detected: {num_features}")
    
    # Create individual masks for each labeled component
    individual_masks = [(labeled_array == tumor_label) for tumor_label in range(1, num_features + 1)]
    
    return individual_masks

def get_imaging_feature_type(nii_file: str, model: MerlinCTAbdomenVLM) -> Tuple[str, Dict]:
    """
    Determine imaging feature type using vision language model.
    
    Args:
        nii_file (str): Path to the NIfTI file
        model (MerlinCTAbdomenVLM): Initialized vision language model
        
    Returns:
        Tuple[str, Dict]: Feature type and similarities dictionary
    """
    # Define feature types for classification
    feature_questions = {
        "benign": BENIGN_IMAGING_FEATURES[0],
        "suspicious": SUSPICIOUS_IMAGING_FEATURES[0],
        "sca": SCA_FEATURES[0]
    }
    
    # Query the model for similarities to different feature types
    questions = list(feature_questions.values())
    imaging_similarities = model.image_text_matching(
        nifti_image_paths=[nii_file],
        questions=questions
    )
    
    # Extract similarity scores
    similarities = [item.get("similarity", 0) for item in imaging_similarities]
    feature_names = list(feature_questions.keys())
    
    # Find the most similar feature type
    max_index = np.argmax(similarities)
    imaging_features_type = feature_names[max_index]
    
    # Create result dictionary with all similarities
    result_dict = {
        feature_names[i]: similarities[i] for i in range(len(feature_names))
    }
    
    return imaging_features_type, result_dict

def check_high_risk_features(nii_file: str, model: MerlinCTAbdomenVLM) -> Tuple[bool, Dict]:
    """
    Check for high-risk imaging features.
    
    Args:
        nii_file (str): Path to the NIfTI file
        model (MerlinCTAbdomenVLM): Initialized vision language model
        
    Returns:
        Tuple[bool, Dict]: High risk status and feature details
    """
    # Define high risk features to check
    risk_features = {
        "mural_nodule": MURAL_NODULE_FEATURES[0],
        "wall_thickening": WALL_THICKENING_FEATURES[0],
        "mpd_dilation": MPD_DILATION_FEATURES[0],
        "biliary_obstruction": BILIARY_OBSTRUCTION_FEATURES[0]
    }
    
    # Query the model for each risk feature
    questions = list(risk_features.values())
    feature_similarities = model.image_text_matching(
        nifti_image_paths=[nii_file],
        questions=questions
    )
    
    # Extract similarity scores
    similarities = [item.get("similarity", 0) for item in feature_similarities]
    feature_names = list(risk_features.keys())
    
    # Create result dictionary with all similarities
    result_dict = {
        feature_names[i]: similarities[i] for i in range(len(feature_names))
    }
    
    # Check if any high-risk feature has high similarity (threshold 0.5)
    high_risk = any(similarity > 0.5 for similarity in similarities)
    
    return high_risk, result_dict

def check_mpd_communication(nii_file: str, model: MerlinCTAbdomenVLM) -> Tuple[bool, float]:
    """
    Check for main pancreatic duct communication.
    
    Args:
        nii_file (str): Path to the NIfTI file
        model (MerlinCTAbdomenVLM): Initialized vision language model
        
    Returns:
        Tuple[bool, float]: MPD communication status and similarity score
    """
    # Query the model for MPD communication
    communication_similarities = model.image_text_matching(
        nifti_image_paths=[nii_file],
        questions=[MPD_COMMUNICATION_FEATURES[0]]
    )
    
    # Extract similarity score
    similarity = communication_similarities[0].get("similarity", 0)
    
    # Determine if MPD communication is present (threshold 0.5)
    mpd_communication = similarity > 0.5
    
    return mpd_communication, similarity

def determine_patient_risk(nii_file: str, model: MerlinCTAbdomenVLM) -> Tuple[bool, Dict]:
    """
    Determine if the patient is high risk based on imaging features.
    
    Args:
        nii_file (str): Path to the NIfTI file
        model (MerlinCTAbdomenVLM): Initialized vision language model
        
    Returns:
        Tuple[bool, Dict]: Risk status and feature details
    """
    # First check for high-risk imaging features
    high_risk_features, risk_details = check_high_risk_features(nii_file, model)
    
    # Then check for suspicious vs benign imaging characteristics
    feature_type, feature_details = get_imaging_feature_type(nii_file, model)
    
    # Patient is high risk if either high-risk features are present
    # or imaging features are suspicious
    is_high_risk = high_risk_features or feature_type == "suspicious"
    
    # Combine all details
    all_details = {
        "high_risk_features": risk_details,
        "imaging_features": feature_details,
        "overall_assessment": "high_risk" if is_high_risk else "low_risk"
    }
    
    return is_high_risk, all_details

def evaluate_pancreatic_cyst(
    nii_file: str,
    output_folder: str,
    age: Optional[int],
    measure_type: str,
    reuse_existing_segmentation: bool,
    verbose: bool
) -> Dict:
    """
    Evaluate a pancreatic cyst according to the diagnostic pipeline.
    
    Args:
        nii_file (str): Path to the NIfTI file
        output_folder (str): Output folder for results
        age (Optional[int]): Patient age, if available
        measure_type (str): Method for measuring lesion size
        reuse_existing_segmentation (bool): Whether to reuse existing segmentations
        verbose (bool): Whether to increase verbosity
        
    Returns:
        Dict: Evaluation results
    """
    # Initialize VLM model
    model = MerlinCTAbdomenVLM()
    
    # Create segmentation output folder if it doesn't exist
    segmentation_folder = os.path.join(output_folder, "segmentations")
    os.makedirs(segmentation_folder, exist_ok=True)
    
    # Get scan basename for segmentation output naming
    scan_basename = os.path.basename(os.path.dirname(nii_file))
    
    # Get mass segmentations
    try:
        segmentation_results = get_mass_segmentations(
            nifti_file=nii_file,
            output=os.path.join(segmentation_folder, f"{scan_basename}.nii.gz"),
            reuse_existing_segmentation=reuse_existing_segmentation,
            organ="pancreas"
        )
        
        if verbose:
            logger.info(f"Segmentation completed for {nii_file}")
        
        # Extract segmentation data
        segmentation = segmentation_results.get("segmentation")
        fdata = segmentation_results.get("fdata")
        voxel_spacing = segmentation_results.get("voxel_spacing")
        
        # Check if any pancreatic mass was detected
        if fdata is None or np.sum(fdata) == 0:
            # No mass detected
            logger.info(f"No pancreatic masses detected in {nii_file}")
            return {
                "final_recommendation": "Findings: NO PANCREAS MASS DETECTED ON CT; Decision: No further follow-up required",
                "file_path": nii_file,
                "decision_path": "Findings: NO PANCREAS MASS DETECTED ON CT; Decision: No further follow-up required",
                "imaging_feature_type": None,
                "lesion_size": 0.0,
                "age": age,
                "other_patient_information": "No masses detected in the pancreas",
                "imaging_features_similarities": {},
                "background_risk": False
            }
        
        # Split masks into individual masses
        individual_masks = split_masks(fdata)
        
        if not individual_masks:
            # No mass detected after splitting
            logger.info(f"No pancreatic masses detected after mask splitting in {nii_file}")
            return {
                "final_recommendation": "Findings: NO PANCREAS MASS DETECTED ON CT; Decision: No further follow-up required",
                "file_path": nii_file,
                "decision_path": "Findings: NO PANCREAS MASS DETECTED ON CT; Decision: No further follow-up required",
                "imaging_feature_type": None,
                "lesion_size": 0.0,
                "age": age,
                "other_patient_information": "No masses detected in the pancreas after mask splitting",
                "imaging_features_similarities": {},
                "background_risk": False
            }
        
        # Calculate mass sizes and select the largest
        mass_sizes = []
        for mask in individual_masks:
            mask_size = MassSizeCalculator.calculate(
                mask=mask,
                voxel_spacing=voxel_spacing,
                method=measure_type,
                unit="cm"
            )
            mass_sizes.append(mask_size)
        
        # Check for very small lesions (< 0.2 cm)
        largest_mass_size = max(mass_sizes) if mass_sizes else 0
        if largest_mass_size < 0.2:
            # Lesion too small to be significant
            logger.info(f"Lesion too small (< 0.2 cm) in {nii_file}")
            return {
                "final_recommendation": "Findings: NO PANCREAS MASS DETECTED ON CT; Decision: No further follow-up required",
                "file_path": nii_file,
                "decision_path": "Findings: NO PANCREAS MASS DETECTED ON CT; Decision: No further follow-up required",
                "imaging_feature_type": None,
                "lesion_size": largest_mass_size,
                "age": age,
                "other_patient_information": f"Lesion detected but too small (< 0.2 cm) to be significant",
                "imaging_features_similarities": {},
                "background_risk": False
            }
        
        # Determine imaging feature type
        imaging_feature_type, features_similarities = get_imaging_feature_type(nii_file, model)
        
        # Check for MPD communication
        mpd_communication, mpd_similarity = check_mpd_communication(nii_file, model)
        
        # Check high risk features
        high_risk_features, risk_details = check_high_risk_features(nii_file, model)
        
        # Determine patient risk level
        is_high_risk, risk_assessment = determine_patient_risk(nii_file, model)
        
        # Update features similarities with MPD communication
        features_similarities["mpd_communication"] = mpd_similarity
        
        # Determine recommendation based on decision tree
        recommendation, decision_path = determine_recommendation(
            age=age,
            cyst_size=largest_mass_size,
            mpd_communication=mpd_communication,
            high_risk_features=high_risk_features,
            is_sca=imaging_feature_type == "sca",
            is_high_risk=is_high_risk
        )
        
        # Combine all findings
        return {
            "final_recommendation": recommendation,
            "file_path": nii_file,
            "decision_path": decision_path,
            "imaging_feature_type": imaging_feature_type,
            "lesion_size": largest_mass_size,
            "age": age,
            "other_patient_information": {
                "mpd_communication": mpd_communication,
                "high_risk_features": high_risk_features,
                "is_sca": imaging_feature_type == "sca"
            },
            "imaging_features_similarities": features_similarities,
            "risk_assessment": risk_assessment,
            "background_risk": is_high_risk
        }
        
    except Exception as e:
        logger.error(f"Error processing {nii_file}: {e}")
        return {
            "final_recommendation": "Error in processing",
            "file_path": nii_file,
            "decision_path": None,
            "imaging_feature_type": None,
            "lesion_size": None,
            "age": age,
            "other_patient_information": f"Error: {str(e)}",
            "imaging_features_similarities": {},
            "background_risk": None
        }

def determine_recommendation(
    age: Optional[int],
    cyst_size: float,
    mpd_communication: bool,
    high_risk_features: bool,
    is_sca: bool,
    is_high_risk: bool
) -> Tuple[str, str]:
    """
    Determine recommendation based on decision tree.
    
    Args:
        age (Optional[int]): Patient age
        cyst_size (float): Size of the pancreatic cyst in cm
        mpd_communication (bool): Whether MPD communication is present
        high_risk_features (bool): Whether high-risk features are present
        is_sca (bool): Whether the cyst is a serous cystadenoma (SCA)
        is_high_risk (bool): Whether the patient is high risk
        
    Returns:
        Tuple[str, str]: Recommendation and decision path
    """
    # Use default age if not provided (middle age)
    if age is None:
        age = 65
    
    # Age-based branches
    if age >= 80:
        # Incidental pancreatic cyst in patient ≥80 years old
        if cyst_size <= 2.5:
            decision_path = "Incidental pancreatic cyst in patient ≥80 years old at presentation; Cyst ≤2.5 cm; Reimage q2y x 2 *"
            return decision_path, decision_path
        else:  # cyst_size > 2.5
            if is_sca:
                decision_path = "Incidental pancreatic cyst in patient ≥80 years old at presentation; Cyst >2.5 cm; SCA 4"
                return decision_path, decision_path
            elif not is_high_risk:  # Low Risk by Imaging
                decision_path = "Incidental pancreatic cyst in patient ≥80 years old at presentation; Cyst >2.5 cm; Low Risk by Imaging 5; Reimage q2y x 2 *"
                return decision_path, decision_path
            else:  # High Risk by Imaging
                decision_path = "Incidental pancreatic cyst in patient ≥80 years old at presentation; Cyst >2.5 cm; High Risk by Imaging 6"
                return decision_path, decision_path
    
    # Non-elderly patients
    if cyst_size < 1.5:
        # Small cyst (< 1.5 cm)
        if age < 65:
            decision_path = "<65 years at presentation; <1.5 cm Incidental pancreatic cyst; Reimage q1y x 5 1,2*"
            return decision_path, decision_path
        else:  # age between 65-79
            decision_path = "65-79 years at presentation; <1.5 cm Incidental pancreatic cyst; Reimage q2y x 5 1,2*"
            return decision_path, decision_path
    
    elif 1.5 <= cyst_size <= 2.5:
        # Medium cyst (1.5-2.5 cm)
        if mpd_communication:
            # MPD communication established
            if 1.5 <= cyst_size < 2.0:
                decision_path = "1.5-2.5 cm Incidental pancreatic cyst. MPD communication established by imaging; 1.5-1.9 cm cyst; Reimage q1y x 5 then q2y x 2"
                return decision_path, decision_path
            else:  # 2.0 <= cyst_size <= 2.5
                decision_path = "1.5-2.5 cm Incidental pancreatic cyst. MPD communication established by imaging; 2.0-2.5 cm cyst; Reimage q6mo x 4, then q1y x 2 then q2y x 3"
                return decision_path, decision_path
        else:
            # MPD communication absent or cannot be determined
            if high_risk_features:
                decision_path = "1.5-2.5 cm Incidental pancreatic cyst. MPD communication absent OR cannot be determined.; Appearance of any mural nodule, wall thickening, dilation of MPD ≥7mm, or extrahepatic biliary obstruction/jaundice; EUS/FNA"
                return decision_path, decision_path
            else:
                decision_path = "1.5-2.5 cm Incidental pancreatic cyst. MPD communication absent OR cannot be determined.; Reimage q6mo x 4, then q1y x 2 then q2y x 3"
                return decision_path, decision_path
    
    else:  # cyst_size > 2.5
        # Large cyst (> 2.5 cm)
        if is_sca:
            decision_path = ">2.5 cm Incidental pancreatic cyst; SCA; EUS/FNA"
            return decision_path, decision_path
        elif not is_high_risk:  # Low Risk by Imaging
            decision_path = ">2.5 cm Incidental pancreatic cyst; Low Risk by Imaging; Reimage q6mos x 4"
            return decision_path, decision_path
        else:  # High Risk by Imaging
            decision_path = ">2.5 cm Incidental pancreatic cyst; High Risk by Imaging; EUS/FNA + Surgical consultation"
            return decision_path, decision_path

def main() -> None:
    """
    Main function to validate the pancreatic cyst diagnostic pipeline.
    """
    # Parse command-line arguments
    args = parse_arguments()
    
    # Increase logging verbosity if requested
    if args.verbose:
        logger.setLevel(logging.DEBUG)
        logger.debug("Verbose mode enabled")
    
    # Create output directory if it doesn't exist
    os.makedirs(args.output, exist_ok=True)
    
    # Load patient age data if provided
    age_data = load_age_data(args.age_file)
    
    # Load input file containing list of NIfTI files
    try:
        with open(args.input, 'r') as input_file:
            nii_files = [line.strip() for line in input_file.readlines()]
        
        logger.info(f"Loaded {len(nii_files)} files for processing")
    except Exception as e:
        lo#gger.error(f"Error loading input file: {e}")
        sys.exit(1)
    
    # Process each NIfTI file
    results = []
    for nii_file in nii_files:
        logger.info(f"Processing {nii_file}")
        
        # Get patient age if available
        age = age_data.get(nii_file)
        if age is not None:
            try:
                age = int(age)
            except ValueError:
                logger.warning(f"Invalid age value for {nii_file}: {age}. Using None.")
                age = None
        
        # Evaluate pancreatic cyst
        evaluation = evaluate_pancreatic_cyst(
            nii_file=nii_file,
            output_folder=args.output,
            age=age,
            measure_type=args.measure_type,
            reuse_existing_segmentation=args.reuse_existing_segmentation,
            verbose=args.verbose
        )
        
        results.append(evaluation)
    
    # Convert results to DataFrame and save as JSON
    results_df = pd.DataFrame(results)
    output_json_path = os.path.join(args.output, "all_predictions.json")
    
    results_df.to_json(output_json_path, orient='records', indent=4)
    logger.info(f"Results saved to {output_json_path}")
    
    # Write results to file using provided function
    write_results_to_a_file(results, output_json_path)
    logger.info(f"Results also written using write_results_to_a_file function")

if __name__ == "__main__":
    main()