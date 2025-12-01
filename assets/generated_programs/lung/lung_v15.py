# Git head hash: 08a71083b31dda59378d25ac10fdeedf000d220a

import os
import json
import argparse
import nibabel as nib
from scipy.ndimage import label
from core.integrations.organ_slicing import get_organ_segmentation
from core.integrations.mass_segmentation import get_mass_segmentations, calculate_mass_size
from core.integrations.visual_question_answering.CTAbdomenVLM import MerlinCTAbdomenVLM as MerlinModel

def parse_args():
    """Parse input arguments."""
    parser = argparse.ArgumentParser(description="CT Image Diagnostic Pipeline")
    parser.add_argument('-i', '--input', required=True, help="Input text file with NIfTI file paths")
    parser.add_argument('-o', '--output', required=True, help="Output folder")
    parser.add_argument('-a', '--age_file', required=False, help="JSON file with patient ages")
    parser.add_argument('-r', '--reuse_existing_segmentation', action='store_true', help="Reuse existing segmentations if available")
    return parser.parse_args()

def load_ages(age_file):
    """Load patient ages from a JSON file."""
    if age_file is not None and os.path.exists(age_file):
        with open(age_file, 'r') as f:
            return json.load(f)
    return {}

def split_masks(mass_segmentation):
    """Split mass segmentation into individual masks."""
    individual_masks = []
    labeled_array, num_features = label(mass_segmentation)
    for tumor_label in range(1, num_features + 1):
        individual_masks.append((labeled_array == tumor_label))
    return individual_masks

def determine_decision_path(age, patient_risk, largest_mass_size, findings):
    """Determine decision path based on age, risk, mass size, and findings."""
    # Placeholder logic for decision path
    return "Sample decision path"

def process_scan(scan_path, output_folder, ages, reuse_existing_segmentation):
    """Process a single scan."""
    try:
        # Load the scan
        scan = nib.load(scan_path)
        
        # Get the patient's age
        age = ages.get(os.path.basename(scan_path), "N/A")
        
        # Simulate patient risk for the purpose of this example
        patient_risk = "low risk"  # placeholder logic
        
        # Organ segmentation
        organ_to_search_for = "lung"
        # organ_slices = get_organ_segmentation(nifti_file=scan_path, organ_to_search_for=organ_to_search_for, output=output_folder)
        
        # Mass segmentation
        mass_segmentations = get_mass_segmentations(dicom_file=scan_path, output=output_folder, reuse_existing_segmentation=reuse_existing_segmentation, organ=organ_to_search_for)
        
        # Calculate mass size
        individual_masks = split_masks(mass_segmentations.get("segmentation"))
        mass_sizes = []
        voxel_spacing = mass_segmentations.get("segmentation").header.get_zooms()
        for mask in individual_masks:
            mass_size = calculate_mass_size(mask=mask, voxel_spacing=voxel_spacing, unit="mm")
            mass_sizes.append(mass_size)
        largest_mass_size = max(mass_sizes, default=0)
        
        # Use Merlin Model for further image-text matching
        model = MerlinModel()
        findings = model.image_text_matching(nifti_image_paths=[scan_path], questions=["Does the scan show a solid nodule?"])
        
        # Determine decision path based on the decision tree
        decision_path = determine_decision_path(age, patient_risk, largest_mass_size, findings)
        
        # Create output JSON
        output = {
            "final_recommendation": "Sample Recommendation",
            "file_path": scan_path,
            "decision_path": decision_path,
            "lesion_size": largest_mass_size,
            "age": age,
            "other_patient_information": {"risk_level": patient_risk},
            "imaging_features_similarities": findings,
            "background_risk": "high" if patient_risk == "high risk" else "low"
        }
        
        # Append output to final results
        result_file_path = os.path.join(output_folder, "all_predictions.json")
        if os.path.exists(result_file_path):
            mode = "a"
        else:
            mode = "w"
        
        with open(result_file_path, mode) as f:
            json.dump(output,f, indent=4)
    except Exception as e:
        print(f"Error processing scan at {scan_path}: {e}")

def main():
    """Main function to execute the diagnostic pipeline."""
    args = parse_args()
    os.makedirs(args.output, exist_ok=True)

    # Load patient ages if provided
    ages = load_ages(args.age_file)
    
    # Process each scan path in the input file
    with open(args.input, 'r') as f:
        scan_paths = [line.strip() for line in f.readlines()]
    
    for scan_path in scan_paths:
        process_scan(scan_path, args.output, ages, args.reuse_existing_segmentation)

if __name__ == '__main__':
    main()