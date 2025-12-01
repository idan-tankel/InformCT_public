#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Pancreatic Cyst Diagnostic Pipeline Validator

This script processes CT scans to validate a diagnostic pipeline for pancreatic cysts.
It follows a decision tree to provide recommendations based on patient age, cyst size,
and imaging features.
"""

import os
import json
import argparse
import logging
import nibabel as nib
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Literal, Optional, Union
from scipy.ndimage import label

# Local imports from core integrations
from core.integrations.mass_segmentation import get_mass_segmentations
from core.utils.mass_size_calculator import MassSizeCalculator
from core.integrations.visual_question_answering.CTAbdomenVLM import MerlinCTAbdomenVLM
from core.utils.logging import write_results_to_a_file
from core.utils.hu_calibration import calculate_hu_of_a_tumor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("pancreatic_cyst_diagnosis.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Define imaging feature prompts for the VLM
BENIGN_IMAGING_FEATURES = [
    "FINDINGS: sharp margin homogeneous low attenuation on noncontrast and/or portal venous–phase imaging, characteristic features of benign pancreatic cyst, focal fatty sparing or deposition"
]

SUSPICIOUS_IMAGING_FEATURES = [
    "FINDINGS: ill-defined margins, heterogeneous density, mural thickening or nodularity, thick septa, intermediate to high attenuation on portal venous–phase imaging, enhancement >20 HU on postcontrast imaging"
]

SCA_IMAGING_FEATURES = [
    "FINDINGS: Serous cystadenoma (SCA) features in pancreatic cyst, microcystic appearance, honeycomb pattern, central scar, sunburst calcification pattern"
]

MPD_COMMUNICATION_FEATURES = [
    "FINDINGS: Evidence of main pancreatic duct (MPD) communication with the pancreatic cyst, connection between cyst and duct visible on imaging"
]

MPD_DILATION_FEATURES = [
    "FINDINGS: Dilation of main pancreatic duct (MPD) ≥7mm, or extrahepatic biliary obstruction/jaundice"
]

MURAL_NODULE_FEATURES = [
    "FINDINGS: Presence of any mural nodule, wall thickening in pancreatic cyst"
]

# All available imaging feature types and names
IMAGING_FEATURES = [
    BENIGN_IMAGING_FEATURES[0],
    SUSPICIOUS_IMAGING_FEATURES[0],
    SCA_IMAGING_FEATURES[0],
    MPD_COMMUNICATION_FEATURES[0],
    MPD_DILATION_FEATURES[0],
    MURAL_NODULE_FEATURES[0]
]

IMAGING_FEATURE_NAMES = [
    "benign",
    "suspicious",
    "sca",
    "mpd_communication",
    "mpd_dilation",
    "mural_nodule"
]

# Decision paths based on the provided decision tree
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
    'Incidental pancreatic cyst in patient ≥80 years old at presentation; Cyst >2.5 cm; High Risk by Imaging 6'
]

def split_masks(mass_segmentation: np.ndarray) -> List[np.ndarray]:
    """
    Split a 3D segmentation mask into individual masks for each detected mass.
    
    Args:
        mass_segmentation (np.ndarray): 3D array containing segmentation mask
        
    Returns:
        List[np.ndarray]: List of individual binary masks for each mass
    """
    # Label connected components in the segmentation
    labeled_array, num_features = label(mass_segmentation)
    logger.info(f"Number of masses detected: {num_features}")
    
    # Create individual masks for each labeled component
    individual_masks = [labeled_array == tumor_label for tumor_label in range(1, num_features + 1)]
    return individual_masks

def load_json_data(file_path: str, data_type: str) -> Dict:
    """
    Load JSON data from a file.
    
    Args:
        file_path (str): Path to the JSON file
        data_type (str): Type of data being loaded (for logging)
        
    Returns:
        Dict: Dictionary with the loaded data
    """
    if not file_path or not os.path.exists(file_path):
        logger.warning(f"{data_type} file not found: {file_path}")
        return {}
        
    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
        logger.info(f"Loaded {data_type} data: {len(data)} entries")
        return data
    except Exception as e:
        logger.error(f"Error loading {data_type} file: {str(e)}")
        return {}

def load_age_data(age_file_path: str) -> Dict[str, int]:
    """
    Load patient age data from a JSON file.
    
    Args:
        age_file_path (str): Path to the JSON file with patient ages
        
    Returns:
        Dict[str, int]: Dictionary with scan paths as keys and ages as values
    """
    return load_json_data(age_file_path, "age")

def get_imaging_features(nifti_file: str, model: MerlinCTAbdomenVLM) -> Dict[str, float]:
    """
    Get imaging features for the pancreatic cyst using a VLM model.
    
    Args:
        nifti_file (str): Path to the NIfTI file
        model (MerlinCTAbdomenVLM): Initialized VLM model
        
    Returns:
        Dict[str, float]: Dictionary with feature names and their similarity scores
    """
    results = {}
    
    # Query the VLM model for all imaging features
    imaging_similarities = model.image_text_matching(
        nifti_image_paths=[nifti_file],
        questions=IMAGING_FEATURES
    )
    
    # Extract similarity scores
    for i, result in enumerate(imaging_similarities):
        feature_name = IMAGING_FEATURE_NAMES[i]
        similarity_score = result.get("similarity", 0.0)
        results[feature_name] = similarity_score
        
    logger.info(f"Imaging features for {os.path.basename(nifti_file)}: {results}")
    return results

def is_high_risk_by_imaging(imaging_features: Dict[str, float]) -> bool:
    """
    Determine if the imaging features indicate high risk.
    
    Args:
        imaging_features (Dict[str, float]): Dictionary with feature names and their similarity scores
        
    Returns:
        bool: True if high risk features are detected, False otherwise
    """
    # High risk if suspicious features or mural nodule/MPD dilation are prominent
    suspicious_score = imaging_features.get("suspicious", 0.0)
    mural_nodule_score = imaging_features.get("mural_nodule", 0.0)
    mpd_dilation_score = imaging_features.get("mpd_dilation", 0.0)
    
    # Check if any high-risk feature has a significant score (threshold can be adjusted)
    high_risk_threshold = 0.5  # Adjust based on model calibration
    return (suspicious_score > high_risk_threshold or 
            mural_nodule_score > high_risk_threshold or 
            mpd_dilation_score > high_risk_threshold)

def is_sca(imaging_features: Dict[str, float]) -> bool:
    """
    Determine if the cyst shows features of Serous Cystadenoma (SCA).
    
    Args:
        imaging_features (Dict[str, float]): Dictionary with feature names and their similarity scores
        
    Returns:
        bool: True if SCA features are detected, False otherwise
    """
    sca_score = imaging_features.get("sca", 0.0)
    sca_threshold = 0.5  # Adjust based on model calibration
    return sca_score > sca_threshold

def has_mpd_communication(imaging_features: Dict[str, float]) -> bool:
    """
    Determine if there is main pancreatic duct (MPD) communication with the cyst.
    
    Args:
        imaging_features (Dict[str, float]): Dictionary with feature names and their similarity scores
        
    Returns:
        bool: True if MPD communication is detected, False otherwise
    """
    mpd_comm_score = imaging_features.get("mpd_communication", 0.0)
    mpd_comm_threshold = 0.5  # Adjust based on model calibration
    return mpd_comm_score > mpd_comm_threshold

def has_mural_nodule_or_mpd_dilation(imaging_features: Dict[str, float]) -> bool:
    """
    Determine if there is mural nodule, wall thickening, or MPD dilation.
    
    Args:
        imaging_features (Dict[str, float]): Dictionary with feature names and their similarity scores
        
    Returns:
        bool: True if mural nodule or MPD dilation is detected, False otherwise
    """
    mural_nodule_score = imaging_features.get("mural_nodule", 0.0)
    mpd_dilation_score = imaging_features.get("mpd_dilation", 0.0)
    
    feature_threshold = 0.5  # Adjust based on model calibration
    return (mural_nodule_score > feature_threshold or 
            mpd_dilation_score > feature_threshold)

def determine_imaging_feature_type(imaging_features: Dict[str, float]) -> str:
    """
    Determine the primary imaging feature type based on similarity scores.
    
    Args:
        imaging_features (Dict[str, float]): Dictionary with feature names and their similarity scores
        
    Returns:
        str: The name of the most prominent feature type
    """
    # Find the feature with the highest similarity score
    max_feature = max(imaging_features.items(), key=lambda x: x[1])
    return max_feature[0]

def get_patient_age_group(age: int) -> str:
    """
    Determine the patient's age group according to the decision tree.
    
    Args:
        age (int): Patient's age
        
    Returns:
        str: Age group category ("<65", "65-79", or "≥80")
    """
    if age < 65:
        return "<65"
    elif 65 <= age < 80:
        return "65-79"
    else:
        return "≥80"

def analyze_pancreatic_cyst(
    nifti_file: str,
    output_folder: str,
    age: Optional[int],
    reuse_existing_segmentation: bool,
    measure_type: Literal["3d", "2d", "bounding_circle"],
    model: MerlinCTAbdomenVLM,
    verbose: bool,
    segmentation_map: Optional[Dict[str, str]] = None
) -> Dict:
    """
    Analyze a CT scan for pancreatic cysts and determine appropriate clinical recommendations.
    
    Args:
        nifti_file (str): Path to the NIfTI file
        output_folder (str): Directory to save outputs
        age: Optional[int]: Patient's age, if available
        reuse_existing_segmentation (bool): Whether to reuse existing segmentations
        measure_type (str): Method to measure lesion size
        model (MerlinCTAbdomenVLM): Initialized VLM model
        verbose (bool): Whether to enable verbose logging
        
    Returns:
        Dict: Results dictionary with findings and recommendations
    """
    if verbose:
        logger.info(f"Processing scan: {nifti_file}")
    
    # Create output directory if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)
    segmentation_map = "files/filenames/PANCREAS/panreas_large_map.json"
    def load_segmentation_map(segmentation_map_path):
        with open(segmentation_map_path, 'r') as f:
            segmentation_map = json.load(f)
        return segmentation_map

    segmentation_map = load_segmentation_map(segmentation_map)
    existing_segmentation_path = segmentation_map.get(nifti_file)
    segmentation_output = os.path.join(output_folder, os.path.basename(nifti_file).replace('.nii.gz', '_segmentation.nii.gz'))
    
    # Get mass segmentations
    try:
        # Check if there's a pre-mapped segmentation for this file
        mapped_segmentation = None
        if segmentation_map and nifti_file in segmentation_map:
            mapped_segmentation = segmentation_map[nifti_file]
            logger.info(f"Using mapped segmentation for {nifti_file}: {mapped_segmentation}")
            
        # If we have a mapped segmentation, use it as the output path
        if mapped_segmentation:
            segmentation_results = get_mass_segmentations(
                nifti_file=nifti_file,
                output=segmentation_output,  # Use the mapped path
                reuse_existing_segmentation=True,  # Always reuse when using mapped path
                organ="pancreas",
                existing_segmentation_path=existing_segmentation_path
            )
        else:
            # Use standard segmentation approach
            segmentation_results = get_mass_segmentations(
                nifti_file=nifti_file,
                output=segmentation_output,
                reuse_existing_segmentation=reuse_existing_segmentation,
                organ="pancreas"
            )
        
        # Extract segmentation data
        segmentation_nifti = segmentation_results.get("segmentation")
        fdata = segmentation_results.get("fdata")
        voxel_spacing = segmentation_results.get("voxel_spacing")
        
        # Check if any mass was detected
        if fdata is None or np.sum(fdata) == 0:
            logger.info(f"No mass detected in {nifti_file}")
            return {
                "final_recommendation": "Findings: NO MASS DETECTED ON CT; Decision: No further follow-up required",
                "file_path": nifti_file,
                "decision_path": "Findings: NO MASS DETECTED ON CT; Decision: No further follow-up required",
                "imaging_feature_type": None,
                "lesion_size": 0.0,
                "age": age,
                "other_patient_information": "No pancreatic cyst detected",
                "imaging_features_similarities": {},
                "background_risk": False
            }
        
        # Split segmentation into individual masks
        individual_masks = split_masks(fdata)
        
        # If no individual masks found
        if not individual_masks:
            logger.info(f"No individual masses detected in {nifti_file}")
            return {
                "final_recommendation": "Findings: NO MASS DETECTED ON CT; Decision: No further follow-up required",
                "file_path": nifti_file,
                "decision_path": None,
                "imaging_feature_type": None,
                "lesion_size": None,
                "age": age,
                "other_patient_information": "No pancreatic cyst detected",
                "imaging_features_similarities": {},
                "background_risk": False
            }
        
        # Calculate size for each mask and find the largest
        mass_sizes = []
        for i, mask in enumerate(individual_masks):
            # Use the utility to calculate mass size
            mass_size = MassSizeCalculator.calculate(
                mask=mask,
                voxel_spacing=voxel_spacing,
                method=measure_type,
                unit="cm"  # Convert to cm for clinical decision making
            )
            
            mass_sizes.append(mass_size)
            if verbose:
                logger.info(f"Mass {i+1} size: {mass_size:.2f} cm")
        
        # Find the largest mass
        largest_mass_size = max(mass_sizes) if mass_sizes else 0
        largest_mass_index = mass_sizes.index(largest_mass_size)
        largest_mass_mask = individual_masks[largest_mass_index]
        
        # If largest mass is very small, consider as no mass detected
        if largest_mass_size < 0.2:  # less than 2 mm (0.2 cm)
            logger.info(f"Largest mass is too small (<2mm): {largest_mass_size:.2f} cm")
            return {
                "final_recommendation": "Findings: NO MASS DETECTED ON CT; Decision: No further follow-up required",
                "file_path": nifti_file,
                "decision_path": None,
                "imaging_feature_type": None,
                "lesion_size": largest_mass_size,
                "age": age,
                "other_patient_information": "Detected mass too small to be clinically significant (<2mm)",
                "imaging_features_similarities": {},
                "background_risk": False
            }
        
        # Get imaging features using VLM
        imaging_features = get_imaging_features(nifti_file, model)
        
        # Determine primary imaging feature type
        imaging_feature_type = determine_imaging_feature_type(imaging_features)
        
        # Check risk factors
        is_high_risk = is_high_risk_by_imaging(imaging_features)
        is_sca_feature = is_sca(imaging_features)
        has_mpd_comm = has_mpd_communication(imaging_features)
        has_nodule_or_dilation = has_mural_nodule_or_mpd_dilation(imaging_features)
        
        # Determine recommendation based on decision tree
        age_group = get_patient_age_group(age) if age is not None else "Unknown"
        
        # Default recommendation if age is unknown
        if age_group == "Unknown":
            decision_path = "Unknown age; cannot determine appropriate follow-up"
            recommendation = "Unable to determine recommendation due to missing age information"
        else:
            # Follow decision tree based on age group and cyst size
            if age_group == "<65":
                if largest_mass_size < 1.5:
                    decision_path = DECISION_PATHS[0]
                    recommendation = "Reimage q1y x 5 1,2*"
                elif 1.5 <= largest_mass_size <= 2.5:
                    if has_mpd_comm:
                        if 1.5 <= largest_mass_size < 2.0:
                            decision_path = DECISION_PATHS[2]
                            recommendation = "Reimage q1y x 5 then q2y x 2"
                        else:  # 2.0-2.5 cm
                            decision_path = DECISION_PATHS[3]
                            recommendation = "Reimage q6mo x 4, then q1y x 2 then q2y x 3"
                    else:  # MPD communication absent or cannot be determined
                        if has_nodule_or_dilation:
                            decision_path = DECISION_PATHS[4]
                            recommendation = "EUS/FNA"
                        else:
                            decision_path = DECISION_PATHS[5]
                            recommendation = "Reimage q6mo x 4, then q1y x 2 then q2y x 3"
                else:  # >2.5 cm
                    if is_sca_feature:
                        decision_path = DECISION_PATHS[6]
                        recommendation = "EUS/FNA"
                    elif not is_high_risk:
                        decision_path = DECISION_PATHS[7]
                        recommendation = "Reimage q6mos x 4"
                    else:
                        decision_path = DECISION_PATHS[8]
                        recommendation = "EUS/FNA + Surgical consultation"
            
            elif age_group == "65-79":
                if largest_mass_size < 1.5:
                    decision_path = DECISION_PATHS[1]
                    recommendation = "Reimage q2y x 5 1,2*"
                elif 1.5 <= largest_mass_size <= 2.5:
                    if has_mpd_comm:
                        if 1.5 <= largest_mass_size < 2.0:
                            decision_path = DECISION_PATHS[2]
                            recommendation = "Reimage q1y x 5 then q2y x 2"
                        else:  # 2.0-2.5 cm
                            decision_path = DECISION_PATHS[3]
                            recommendation = "Reimage q6mo x 4, then q1y x 2 then q2y x 3"
                    else:  # MPD communication absent or cannot be determined
                        if has_nodule_or_dilation:
                            decision_path = DECISION_PATHS[4]
                            recommendation = "EUS/FNA"
                        else:
                            decision_path = DECISION_PATHS[5]
                            recommendation = "Reimage q6mo x 4, then q1y x 2 then q2y x 3"
                else:  # >2.5 cm
                    if is_sca_feature:
                        decision_path = DECISION_PATHS[6]
                        recommendation = "EUS/FNA"
                    elif not is_high_risk:
                        decision_path = DECISION_PATHS[7]
                        recommendation = "Reimage q6mos x 4"
                    else:
                        decision_path = DECISION_PATHS[8]
                        recommendation = "EUS/FNA + Surgical consultation"
            
            else:  # ≥80 years
                if largest_mass_size <= 2.5:
                    decision_path = DECISION_PATHS[9]
                    recommendation = "Reimage q2y x 2 *"
                else:  # >2.5 cm
                    if is_sca_feature:
                        decision_path = DECISION_PATHS[10]
                        recommendation = "SCA 4"
                    elif not is_high_risk:
                        decision_path = DECISION_PATHS[11]
                        recommendation = "Reimage q2y x 2 *"
                    else:
                        decision_path = DECISION_PATHS[12]
                        recommendation = "High Risk by Imaging 6"
        
        # Create result dictionary
        result = {
            "final_recommendation": recommendation,
            "file_path": nifti_file,
            "decision_path": decision_path,
            "imaging_feature_type": imaging_feature_type,
            "lesion_size": largest_mass_size,
            "age": age,
            "other_patient_information": f"Age group: {age_group}, MPD communication: {has_mpd_comm}, Mural nodule/MPD dilation: {has_nodule_or_dilation}",
            "imaging_features_similarities": imaging_features,
            "background_risk": is_high_risk
        }
        
        return result
        
    except Exception as e:
        logger.error(f"Error processing scan {nifti_file}: {str(e)}")
        return {
            "final_recommendation": "Error processing scan",
            "file_path": nifti_file,
            "decision_path": None,
            "imaging_feature_type": None,
            "lesion_size": None,
            "age": age,
            "other_patient_information": f"Error: {str(e)}",
            "imaging_features_similarities": {},
            "background_risk": False
        }

def main():
    """
    Main function to run the pancreatic cyst diagnostic pipeline.
    """
    parser = argparse.ArgumentParser(description="Validate diagnostic pipeline for pancreatic cysts in CT images")
    parser.add_argument("-i", "--input", required=True, help="Path to nii index file")
    parser.add_argument("-o", "--output", required=True, help="Output folder for segmentations and results")
    parser.add_argument("-a", "--age-file", help="Path to JSON file with patient ages")
    parser.add_argument("-r", "--reuse-existing-segmentation", action="store_true", help="Reuse existing segmentations")
    parser.add_argument("-v", "--verbose", action="store_true", help="Increase verbosity")
    parser.add_argument("-m", "--measure-type", choices=["3d", "2d", "bounding_circle"], default="3d",
                       help="Measurement type for lesion size calculation")
    parser.add_argument("-s", "--segmentation-map", help="Path to JSON file mapping scan paths to existing segmentation locations")
    
    args = parser.parse_args()
    
    # Validate input file
    if not os.path.exists(args.input):
        logger.error(f"Input file not found: {args.input}")
        return
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    
    # Load age data if provided
    age_data = load_age_data(args.age_file) if args.age_file else {}
    
    # Load segmentation mapping if provided
    segmentation_map = load_json_data(args.segmentation_map, "segmentation mapping") if args.segmentation_map else {}
    
    # Initialize VLM model
    model = MerlinCTAbdomenVLM()
    
    # Read input file list
    try:
        with open(args.input, 'r') as f:
            scan_paths = [line.strip() for line in f.readlines() if line.strip()]
    except Exception as e:
        logger.error(f"Error reading input file: {str(e)}")
        return
    
    logger.info(f"Found {len(scan_paths)} scans to process")
    
    # Process each scan
    results = []
    for scan_path in scan_paths:
        # Get age from age_data if available
        age = age_data.get(scan_path)
        if age is None and args.age_file:
            logger.warning(f"No age data found for scan: {scan_path}")
        
        # Analyze the scan
        result = analyze_pancreatic_cyst(
            nifti_file=scan_path,
            output_folder=args.output,
            age=age,
            reuse_existing_segmentation=args.reuse_existing_segmentation,
            measure_type=args.measure_type,
            model=model,
            verbose=args.verbose,
            segmentation_map=segmentation_map
        )
        
        results.append(result)
    
    # Save all results to JSON
    results_df = pd.DataFrame(results)
    results_json_path = os.path.join(args.output, "all_predictions.json")
    results_df.to_json(results_json_path, orient="records", indent=4)
    
    logger.info(f"Results saved to {results_json_path}")
    
    # Also save using the utility function
    write_results_to_a_file(results, os.path.join(args.output, "results_detailed.json"))
    
    logger.info("Processing complete")

if __name__ == "__main__":
    main()
