# Git head hash: e804c11fc205ae06fd649d37444d0a97c98a6a04

import argparse
import os
import json
import nibabel as nib
from scipy.ndimage import label
from core.integrations.organ_slicing import get_organ_segmentation
from core.integrations.mass_segmentation import get_mass_segmentations
from core.utils.mass_size_calculator import MassSizeCalculator
from core.integrations.visual_question_answering.CTAbdomenVLM import MerlinCTAbdomenVLM
from core.utils.logging import write_results_to_a_file
import pandas as pd

def load_ct_scans(index_file):
    with open(index_file, 'r') as f:
        return [line.strip() for line in f.readlines()]

def get_patient_age(patient_scan_path, age_data):
    return age_data.get(patient_scan_path, 'Unknown')

def split_masks(mass_segmentation):
    labeled_array, num_features = label(mass_segmentation)
    return [(labeled_array == tumor_label) for tumor_label in range(1, num_features + 1)]

def calculate_largest_mass(mass_properties, voxel_spacing):
    max_size = 0
    for mass in mass_properties:
        size = MassSizeCalculator.calculate(mask=mass, voxel_spacing=voxel_spacing, method="3d", unit="mm")
        if size > max_size:
            max_size = size
    return max_size

def diagnostic_decision(mass_size, risk_level, age):
    if age < 35 or risk_level == 'Limited life expectancy, comorbidities':
        return "Management depends on clinical scenario"
    if mass_size < 6:
        return "No further workup"
    elif 6 <= mass_size < 8:
        return "CT at 6-12 months; then consider at 18-24 months"
    else:
        return "CT at 3 months or PET/CT and/or tissue sampling"

def main(input_file, output_folder, age_file, reuse_existing_segmentation):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder, exist_ok=True)

    if age_file and os.path.exists(age_file):
        with open(age_file, 'r') as f:
            age_data = json.load(f)
    else:
        age_data = {}

    nifti_files = load_ct_scans(input_file)
    results = []
    model = MerlinCTAbdomenVLM()

    for nifti_file in nifti_files:
        patient_age = get_patient_age(nifti_file, age_data)
        risk_level = model.image_text_matching(nifti_image_paths=[nifti_file], questions=["What is the patient's risk level?"])[0].get("answer", "Unknown") 

        organ_segmentations = get_organ_segmentation(nifti_file, organ="lung", output=output_folder)
        mass_segmentations = get_mass_segmentations(nifti_file, output=output_folder, reuse_existing_segmentation=reuse_existing_segmentation, organ="lung")

        if mass_segmentations["segmentation"] is None:
            result = {
                "file_path": nifti_file,
                "final_recommendation": "Findings: NO MASS DETECTED ON CT; Decision: No further follow-up required.",
                "imaging_feature_type": None,
                "lesion_size": 0,
                "age": patient_age,
                "background_risk": risk_level,
                "decision_path": "Findings: NO LUNG FINDINGS MASS DETECTED ON CT; Decision: No further follow-up required."
            }
            results.append(result)
            continue

        individual_masks = split_masks(mass_segmentations["fdata"])
        voxel_spacing = mass_segmentations["segmentation"].header.get_zooms()
        max_mass_size = calculate_largest_mass(individual_masks, voxel_spacing)
        decision_path = diagnostic_decision(max_mass_size, risk_level, patient_age)

        result = {
            "file_path": nifti_file,
            "final_recommendation": decision_path,
            "imaging_feature_type": model.image_text_matching(nifti_image_paths=[nifti_file], questions=["What are the imaging feature types?"])[0].get("answer", "Unknown"),
            "lesion_size": max_mass_size,
            "age": patient_age,
            "background_risk": risk_level,
            "decision_path": decision_path
        }
        results.append(result)

    write_results_to_a_file(results, os.path.join(output_folder, 'all_predictions.json'))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Process CT scan files.')
    parser.add_argument('--input', required=True, help='Input file containing list of CT scan files')
    parser.add_argument('--output', required=True, help='Output directory for the results')
    parser.add_argument('--age', help='File containing patient age information')
    parser.add_argument('--reuse-existing-segmentation', action='store_true', help='Reuse existing segmentation files if available')
    args = parser.parse_args()

    main(input_file=args.input, output_folder=args.output, age_file=args.age, reuse_existing_segmentation=args.reuse_existing_segmentation)