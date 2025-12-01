# Git head hash: 883dacd0a6daae921b7c5ddb04c49ffd96f4f890

import os
import argparse
import json
import nibabel as nib
import pandas as pd
from scipy.ndimage import label
from core.integrations.mass_segmentation import get_mass_segmentations
from core.utils.logging import write_results_to_a_file
from core.integrations.visual_question_answering.CTAbdomenVLM import MerlinCTAbdomenVLM
from core.utils.mass_size_calculator import MassSizeCalculator

def parse_arguments():
    parser = argparse.ArgumentParser(description='Validate diagnostic pipeline in CT images.')
    parser.add_argument('-i', '--input', required=True, help='Input NIfTI index file')
    parser.add_argument('-o', '--output', required=True, help='Output directory for results and segmentations')
    parser.add_argument('-a', '--age-file', help='JSON file containing age information for each scan')
    parser.add_argument('-r', '--reuse-existing-segmentation', action='store_true', help='Reuse existing segmentations in output folder')

    return parser.parse_args()

def load_scan(path):
    return nib.load(path)

def simulate_patient_info(nifti_image):
    # Simulating patient risk information
    return {"risk_level": "low"}

def get_mass_info(nifti_file, output_folder, organ, reuse_existing_segmentation):
    segmentation_results = get_mass_segmentations(nifti_file, output=output_folder, reuse_existing_segmentation=reuse_existing_segmentation, organ=organ)
    masks = split_masks(segmentation_results["segmentation"].get_fdata())
    voxel_spacing = segmentation_results["segmentation"].header.get_zooms()
    mass_sizes = []
    for mask in masks:
        mass_size = MassSizeCalculator.calculate(mask, voxel_spacing, method="3d", unit="mm")
        mass_sizes.append(mass_size)
    return masks, mass_sizes

def split_masks(volume_data):
    individual_masks = []
    labeled_array, num_features = label(volume_data)
    for tumor_label in range(1, num_features + 1):
        individual_masks.append(labeled_array == tumor_label)
    return individual_masks

def make_decision_based_on_mass_size(mass_size, risk_level, age):
    if mass_size < 6:
        return "No further workup"
    elif 6 <= mass_size <= 8:
        return "CT at 6-12 months; then consider at 18-24 months"
    else:
        return "CT at 3 months or PET/CT and/or tissue sampling"

def main(args):
    if not os.path.exists(args.output):
        os.makedirs(args.output)

    scan_paths = open(args.input).readlines()
    scan_paths = [path.strip() for path in scan_paths]

    age_data = {}
    if args.age_file:
        with open(args.age_file) as f:
            age_data = json.load(f)

    model = MerlinCTAbdomenVLM()

    results = []

    for scan_path in scan_paths:
        scan = load_scan(scan_path)
        patient_info = simulate_patient_info(scan)

        age = age_data.get(scan_path)
        organ = "lung"
        masks, mass_sizes = get_mass_info(scan_path, args.output, organ, args.reuse_existing_segmentation)

        for mass_size in mass_sizes:
            decision = make_decision_based_on_mass_size(mass_size, patient_info["risk_level"], age)

            output = {
                "final_recommendation": decision,
                "file_path": scan_path,
                "decision_path": "Placeholder decision path based on size and risk",
                "lesion_size": mass_size,
                "age": age,
                "other_patient_information": "Placeholder other information",
                "imaging_features_similarities": "Placeholder imaging similarity",
                "background_risk": patient_info["risk_level"]
            }
            results.append(output)

    results_df = pd.DataFrame(results)
    results_df.to_json(os.path.join(args.output, 'all_predictions.json'), orient='records', indent=4)
    write_results_to_a_file(results, os.path.join(args.output,"ALL_RAW_RESULTS.json"))

if __name__ == '__main__':
    args = parse_arguments()
    main(args)