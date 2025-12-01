# Git head hash: 5ab2844d7f4bbd584cba3d0edce230d8845ccc08

import argparse
import json
import os
import random
import nibabel as nib
import numpy as np
from scipy.ndimage import label
from core.integrations.mass_segmentation import get_mass_segmentations
from core.utils.mass_size_calculator import MassSizeCalculator
from core.utils.logging import write_results_to_a_file

def decision_tree(no_mass_detected, mass_size, risk_level, age):
    """Determine the clinical decision based on several criteria."""
    if no_mass_detected:
        return {
            "Findings": "NO MASS DETECTED ON CT",
            "Decision": "No further follow-up required"
        }
    if age < 35:
        return {
            "Findings": "Incidental, Asymptomatic, Solid Nodule; Limited life expectancy, comorbidities or age <35 years",
            "Decision": "Management depends on the clinical scenario"
        }
    if mass_size < 6:
        if risk_level == "low":
            return {
                "Findings": "Incidental, Asymptomatic, Solid Nodule; General population, Age ≥35 years; Low Risk (<5%); <6 mm",
                "Decision": "No further workup"
            }
        else:
            return {
                "Findings": "Incidental, Asymptomatic, Solid Nodule; General population, Age ≥35 years; High Risk (≥5%); <6 mm",
                "Decision": "No follow-up or CT at 12 months"
            }
    if 6 <= mass_size <= 8:
        if risk_level == "low":
            return {
                "Findings": "Incidental, Asymptomatic, Solid Nodule; General population, Age ≥35 years; Low Risk (<5%); 6–8 mm",
                "Decision": "CT at 6-12 months; then consider at 18-24 months"
            }
        else:
            return {
                "Findings": "Incidental, Asymptomatic, Solid Nodule; General population, Age ≥35 years; High Risk (≥5%); 6–8 mm",
                "Decision": "CT at 6-12 months; then at 18-24 months"
            }
    if mass_size > 8:
        return {
            "Findings": "Incidental, Asymptomatic, Solid Nodule; General population, Age ≥35 years; High Risk (≥5%); >8 mm",
            "Decision": "CT at 3 months or PET/CT and/or tissue sampling"
        }

def load_image(file_path):
    """Load NIFTI image from the given file path."""
    try:
        return nib.load(file_path)
    except Exception as e:
        raise FileNotFoundError(f"Could not load NIFTI image: {e}")

def simulate_risk_level():
    """Simulate a random risk level for the patient."""
    return "low" if random.random() < 0.5 else "high"

def run_clinical_procedure(scan_path, age, output_path, reuse_existing_segmentation):
    """Run the clinical procedure to determine diagnosis and recommendation."""
    organ = "lung"
    os.makedirs(output_path, exist_ok=True)
    
    segmentation_results = get_mass_segmentations(
        nifti_file=scan_path,
        output=os.path.join(output_path, "segmentation_output"),
        reuse_existing_segmentation=reuse_existing_segmentation,
        organ=organ
    )
    
    if segmentation_results['segmentation'].get_fdata().max() < 2:
        decision = decision_tree(no_mass_detected=True, mass_size=None, risk_level=None, age=age)
        return decision
    
    voxel_spacing = segmentation_results['segmentation'].header.get_zooms()
    individual_masks = split_masks(segmentation_results['segmentation'].get_fdata())
    
    mass_sizes = [MassSizeCalculator.calculate(mask, voxel_spacing, method="3d", unit="mm") for mask in individual_masks]
    
    largest_mass_size = max(mass_sizes)
    risk_level = simulate_risk_level()
    decision = decision_tree(no_mass_detected=False, mass_size=largest_mass_size, risk_level=risk_level, age=age)
    
    result = {
        "final_recommendation": decision['Decision'],
        "file_path": scan_path,
        "decision_path": decision['Findings'],
        "imaging_feature_type": "solid nodule",
        "lesion_size": largest_mass_size,
        "age": age,
        "other_patient_information": {},
        "imaging_features_similarities": [],
        "background_risk": risk_level
    }
    
    return result

def split_masks(segmentation):
    """Split the mass segmentation into individual masks."""
    labeled_array, num_features = label(segmentation)
    return [(labeled_array == tumor_label) for tumor_label in range(1, num_features + 1)]

def save_output(results, output_file_path):
    """Save the results to a JSON file."""
    with open(output_file_path, 'w') as f:
        json.dump(results, f, indent=4)

def main(input_file, output_folder, age_file, reuse_existing_segmentation):
    """Main function to run diagnostics pipeline."""
    os.makedirs(output_folder, exist_ok=True)

    try:
        with open(input_file, 'r') as f:
            scan_files = f.read().splitlines()
    except Exception as e:
        raise FileNotFoundError(f"Error reading input file: {e}")
    
    if age_file:
        try:
            with open(age_file, 'r') as f:
                ages = json.load(f)
        except Exception as e:
            raise FileNotFoundError(f"Error reading age file: {e}")
    else:
        ages = {}

    results = []
    for scan_file in scan_files:
        age = ages.get(scan_file, None)
        if age is None:
            print(f"No age data for scan file {scan_file}. Skipping.")
            continue
        try:
            result = run_clinical_procedure(scan_file, age, output_folder, reuse_existing_segmentation)
            results.append(result)
        except Exception as e:
            print(f"Error processing scan file {scan_file}: {e}. Skipping.")
    
    output_file_path = os.path.join(output_folder, "all_predictions.json")
    save_output(results, output_file_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CT Image Diagnostics Pipeline")
    parser.add_argument("-i", "--input", required=True, help="Input file containing list of NIFTI files")
    parser.add_argument("-o", "--output", required=True, help="Output folder to store the results")
    parser.add_argument("-a", "--age-file", required=False, help="File containing patient ages")
    parser.add_argument("-r", "--reuse-existing-segmentation", action="store_true", help="Reuse existing segmentations")

    args = parser.parse_args()
    main(input_file=args.input, output_folder=args.output, age_file=args.age_file, reuse_existing_segmentation=args.reuse_existing_segmentation)