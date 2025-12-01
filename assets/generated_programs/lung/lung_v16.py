# Git head hash: 9be69660b89224b7180fa2f0be7837cc0ff51d45

import os
import json
import argparse
import pandas as pd
import nibabel as nib
from core.integrations.organ_slicing import get_organ_segmentation
from core.integrations.mass_segmentation import get_mass_segmentations, calculate_mass_size
from core.integrations.visual_question_answering.CTAbdomenVLM import MerlinCTAbdomenVLM

def load_age_file(age_file_path):
    """Load age information from a JSON file if available"""
    if age_file_path and os.path.exists(age_file_path):
        with open(age_file_path, 'r') as f:
            return json.load(f)
    return {}

def simulate_risk_level():
    """Simulate risk level using a deterministic placeholder approach"""
    return "low risk"

def process_scan(scan_path, output_folder, age_info, reuse_existing_segmentation):
    """Process a single scan: segment organs and masses, determine imaging features, and document the decision path."""
    try:
        scan = nib.load(scan_path)
    except Exception as e:
        raise RuntimeError(f"Error loading scan: {scan_path}, Exception: {str(e)}")
    
    age = age_info.get(scan_path, "Unknown")
    risk_level = simulate_risk_level()
    
    try:
        # Perform organ segmentation
        # organ_slices = get_organ_segmentation(nifti_file=scan_path, organ="lung", output=output_folder)
        
        # Perform mass segmentation
        mass_segmentations = get_mass_segmentations(nifti_file=scan_path, output=output_folder, reuse_existing_segmentation=reuse_existing_segmentation, organ="lung")
        
        # Calculate mass sizes
        individual_masks = split_masks(mass_segmentations["fdata"])
        mass_sizes = [calculate_mass_size(mask, scan.header.get_zooms(), "mm") for mask in individual_masks]
        
        # Determine imaging feature type using VLM
        model = MerlinCTAbdomenVLM()
        imaging_features = model.image_text_matching(nifti_image_paths=[scan_path], questions=["Sharp margin homogeneous low attenuation", "Ill-defined margins, heterogeneous density"])
        max_similarity = max(imaging_features, key=lambda x: x.get("similarity"))
        
    except Exception as e:
        raise RuntimeError(f"Error processing scan: {scan_path}, Exception: {str(e)}")
    
    # Document the decision path and final recommendation
    decision_path, final_recommendation = determine_decision_path(age, risk_level, mass_sizes,similarity_type=None)
    output_data = {
        "final_recommendation": final_recommendation,
        "file_path": scan_path,
        "decision_path": decision_path,
        "lesion_size": max(mass_sizes, default=0),
        "age": age,
        "other_patient_information": f"Simulated risk level: {risk_level}, Simulated age: {age}",
        # "imaging_features_similarities": imaging_features,
        "background_risk": risk_level
    }
    
    try:
        output_file = os.path.join(output_folder, f"{os.path.basename(scan_path)}_output.json")
        with open(output_file, 'w') as f:
            json.dump(output_data, f, indent=4)
    except Exception as e:
        raise RuntimeError(f"Error writing output file for scan: {scan_path}, Exception: {str(e)}")
    
    return output_data

def split_masks(mass_segmentation):
    """Split the combined segmentation mask into individual masks."""
    from scipy.ndimage import label
    individual_masks = []
    labeled_array, num_features = label(mass_segmentation)
    print(f"Number of tumors detected: {num_features}")
    individual_masks = [(labeled_array == tumor_label) for tumor_label in range(1, num_features + 1)]
    return individual_masks

def determine_decision_path(age, risk_level, mass_sizes, similarity_type):
    """Determine the decision path and final recommendation based on patient age, risk level, and mass sizes."""
    decision_path = "Incidental, Asymptomatic, Solid Nodule"
    if age == "Unknown" or int(age) < 35:
        decision_path += "; Limited life expectancy, comorbidities or age <35 years"
        final_recommendation = "Management depends on clinical scenario"
    else:
        decision_path += "; General population, Age ≥35 years"
        if risk_level == "low risk":
            decision_path += "; Low Risk (<5%)"
        else:
            decision_path += "; High Risk (≥5%)"
        
        max_size = max(mass_sizes, default=0)
        if max_size < 6:
            final_recommendation = "No further workup" if risk_level == "low risk" else "No follow-up or CT at 12 months"
        elif 6 <= max_size < 8:
            final_recommendation = "CT at 6-12 months; then consider at 18-24 months"
        else:
            final_recommendation = "CT at 3 months or PET/CT and/or tissue sampling"
    
    return decision_path, final_recommendation

def main():
    parser = argparse.ArgumentParser(description="Validate diagnostic pipeline in CT images.")
    parser.add_argument("-i", "--input", required=True, help="Input NII index file containing paths to scans")
    parser.add_argument("-o", "--output", required=True, help="Output folder to save results")
    parser.add_argument("-a", "--age-file", help="JSON file with ages of patients by report path")
    parser.add_argument("-r", "--reuse-existing-segmentation", action="store_true", help="Reuse existing segmentations stored in the output folder")

    args = parser.parse_args()
    input_nii_index_file = args.input
    output_folder = args.output
    age_file_path = args.age_file
    reuse_existing_segmentation = args.reuse_existing_segmentation

    if not os.path.exists(output_folder):
        os.makedirs(output_folder, exist_ok=True)

    age_info = load_age_file(age_file_path)

    if not os.path.exists(input_nii_index_file):
        raise FileNotFoundError(f"Input NII index file does not exist: {input_nii_index_file}")

    with open(input_nii_index_file, 'r') as f:
        scan_paths = f.readlines()
    
    all_predictions = []

    for scan_path in scan_paths:
        scan_path = scan_path.strip()
        if not scan_path:
            continue
        try:
            output_data = process_scan(scan_path, output_folder, age_info, reuse_existing_segmentation)
            all_predictions.append(output_data)
        except RuntimeError as e:
            print(f"Error processing scan {scan_path}: {str(e)}")

    if all_predictions:
        df = pd.DataFrame(all_predictions)
        df.to_json(os.path.join(output_folder, 'all_predictions.json'), orient='records', indent=4)

if __name__ == "__main__":
    main()