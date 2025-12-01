# Git head hash: 22384599b2174746b1c50e2f102c0ceb0c5419d9

import argparse
import os
import nibabel as nib
import json
import numpy as np
import pandas as pd
from core.integrations.organ_slicing import get_organ_segmentation
from core.integrations.mass_segmentation import get_mass_segmentations, calculate_mass_size
from core.integrations.visual_question_answering.merlin_vlm import MerlinModel
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s:%(message)s')

# Function to parse command line arguments
def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Validate the diagnostic pipeline for CT images focused on organ segmentation and clinical decision-making.")
    parser.add_argument("-i", "--input", required=True, help="Input file containing list of NIfTI files.")
    parser.add_argument("-o", "--output", required=True, help="Output folder to store the results.")
    parser.add_argument("-a", "--age-file", required=False, help="File containing the age of the patients.")
    return parser.parse_args()

# Function to load scan list from the input file
def load_scan_list(input_file):
    """Load scan list from the input file.
    Parameters:
    input_file (str): Path to the input file containing scan file paths.
    Returns:
    list: List of scan file paths.
    """
    try:
        with open(input_file, 'r') as f:
            scan_list = f.read().splitlines()
        return scan_list
    except Exception as e:
        logging.error(f"Failed to load scan list from {input_file}: {e}")
        raise

# Function to load the age data, if provided
def load_age_file(age_file):
    """Load the age data from the file, if provided.
    Parameters:
    age_file (str): Path to the age data file.
    Returns:
    dict: Age data with patient identifiers as keys.
    """
    if age_file:
        try:
            with open(age_file, 'r') as f:
                age_data = json.load(f)
            return age_data
        except Exception as e:
            logging.error(f"Failed to load age data from {age_file}: {e}")
            raise
    return {}

# Function to ensure the output directory exists
def ensure_output_folder(output_folder):
    """Ensure the output directory exists, creating it if necessary.
    Parameters:
    output_folder (str): Path to the output directory.
    """
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

def split_masks(mass_segmentation):
    """Split the segmentation masks into individual mass masks.
    Parameters:
    mass_segmentation (np.ndarray): The overall segmentation mask containing multiple masses.
    Returns:
    list: A list of individual mass masks.
    """
    from scipy.ndimage import label
    
    labeled_array, num_features = label(mass_segmentation)
    individual_masks = [(labeled_array == tumor_label) for tumor_label in range(1, num_features + 1)]
    return individual_masks

# Function to process a single scan
def process_scan(scan_path, age_data, output_folder):
    """Process a single CT scan for organ and mass segmentation, and save the results.
    Parameters:
    scan_path (str): Path to the scan file.
    age_data (dict): Age data for patients.
    output_folder (str): Path to the output directory.
    """
    try:
        # Load scan
        scan = nib.load(scan_path)
        scan_data = scan.get_fdata()
        patient_id = os.path.basename(scan_path).split('.')[0]

        # Get age if available
        age = age_data.get(scan_path, None)

        # Get organ segmentation
        # organ_segments = get_organ_segmentation(scan_path, "lung", output_folder)
        # DEPRECATION of organ segmentation - just process the whole scans
        # Get mass segmentations
        mass_seg_results = get_mass_segmentations(dicom_file=scan_path, organ="lung", output=output_folder)
        mass_segmentations = mass_seg_results['segmentation']
        individual_mass_masks = split_masks(mass_segmentations)
        voxel_spacing = mass_segmentations.header.get_zooms()

        mass_sizes = [calculate_mass_size(mask, voxel_spacing, unit="mm") for mask in individual_mass_masks]
        largest_mass_size = max(mass_sizes) if mass_sizes else 0

        # Simulate patient risk level
        # (Note: In real scenario, we should use some criteria for determining the risk level)
        risk_level = "High Risk (≥5%)" if age and int(age) >= 65 else "Low Risk (<5%)"

        # Decision-making logic based on decision tree provided
        decision_path = f"Incidental, Asymptomatic, Solid Nodule; General population, Age ≥35 years; {risk_level}; "
        if largest_mass_size < 6:
            final_recommendation = "No further workup"
            decision_path += "<6 mm; No further workup"
        elif 6 <= largest_mass_size <= 8:
            final_recommendation = "CT at 6-12 months; then consider at 18-24 months"
            decision_path += "6–8 mm; CT at 6-12 months; then consider at 18-24 months"
        else:
            final_recommendation = "CT at 3 months or PET/CT and/or tissue sampling"
            decision_path += ">8 mm; CT at 3 months or PET/CT and/or tissue sampling"
        
        # Generate output JSON format
        result = {
            "final_recommendation": final_recommendation,
            "file_path": scan_path,
            "decision_path": decision_path,
            "imaging_feature_type": "Incidental, Asymptomatic, Solid Nodule",
            "lesion_size": largest_mass_size,
            "age": age,
            "other_patient_information": "N/A",
            "imaging_features_similarities": "N/A",
            "background_risk": risk_level
        }

        # Save results JSON
        output_file = os.path.join(output_folder, f"{patient_id}_results.json")
        with open(output_file, 'w') as f:
            json.dump(result, f)

        logging.info(f"Processed scan {scan_path} and saved results to {output_file}")

    except Exception as e:
        logging.error(f"Failed to process scan {scan_path}: {e}")

# Main function to wrap up the logic
def main():
    """Main function to manage the scanning process from input to output."""
    args = parse_arguments()
    
    try:
        scan_list = load_scan_list(args.input)
        age_data = load_age_file(args.age_file)
        ensure_output_folder(args.output)
        
        results = []
        for scan_path in scan_list:
            process_scan(scan_path, age_data, args.output)
        
        # Aggregate all results into a single JSON file
        all_results = []
        for scan_path in scan_list:
            patient_id = os.path.basename(scan_path).split('.')[0]
            result_file = os.path.join(args.output, f"{patient_id}_results.json")
            with open(result_file, 'r') as f:
                result_data = json.load(f)
            all_results.append(result_data)
        
        # Save aggregated results
        aggregated_output_file = os.path.join(args.output, "all_predictions.json")
        with open(aggregated_output_file, 'w') as f:
            json.dump(all_results, f,indent=4)
        
        logging.info(f"All results aggregated and saved to {aggregated_output_file}")

    except Exception as e:
        logging.error(f"Pipeline execution failed: {e}")

if __name__ == "__main__":
    main()