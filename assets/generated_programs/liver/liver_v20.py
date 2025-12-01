# Git head hash: 5ab2844d7f4bbd584cba3d0edce230d8845ccc08

import argparse
import json
import os
import nibabel as nib
import numpy as np
import pandas as pd
import core.integrations.organ_slicing as organ_slicing
import core.integrations.mass_segmentation as mass_segmentation
import core.utils.mass_size_calculator as mass_size_calculator
from scipy.ndimage import label
from core.integrations.visual_question_answering.CTAbdomenVLM import MerlinCTAbdomenVLM
from core.utils.logging import write_results_to_a_file


# Defining imaging features sets for the VLM model
BENIGN_IMAGING_FEATURES = [
    "FINDINGS: sharp margin, homogeneous low attenuation (≤20 Hounsfield units [HU]) on noncontrast or portal venous–phase imaging, characteristic features of hemangiomas, focal nodular hyperplasia (FNH), focal fatty sparing or deposition, or perfusional changes."
]
SUSPICIOUS_IMAGING_FEATURES = [
    "FINDINGS: ill-defined margins, heterogeneous density, mural thickening or nodularity, thick septa, intermediate to high attenuation on portal venous–phase imaging (>20 HU, in the absence of pseudoenhancement)."
]
FLASH_FILLING_IMAGING_FEATURES = [
    "Uniform hyperenhancement relative to hepatic parenchyma on arterial-phase (including late arterial/early portal venous–phase) postcontrast imaging."
]


def is_high_risk(patient_info):
    conditions = ["known malignancy", "cirrhosis", "hepatic risk factors", "hepatitis", "nonalcoholic steatohepatitis", "alcoholism", "sclerosing cholangitis", "primary biliary cirrhosis", "choledochal cysts", "hemochromatosis", "hereditary hepatic conditions", "anabolic steroid use"]
    for condition in conditions:
        if condition in patient_info.lower():
            return True
    return False


def split_masks(mass_segmentation):
    individual_masks = []

    # Split connected components in the segmentation to individual masses
    labeled_array, num_features = label(mass_segmentation.get_fdata())
    print(f"Number of tumors detected: {num_features}")
    individual_masks = [(labeled_array == tumor_label) for tumor_label in range(1, num_features + 1)]
    
    return individual_masks


def main():
    parser = argparse.ArgumentParser(description="Liver Mass Detection Pipeline")
    parser.add_argument("-i", "--input", type=str, required=True, help="Input file containing list of NIFTI files.")
    parser.add_argument("-o", "--output", type=str, required=True, help="Output folder to store the results.")
    parser.add_argument("-a", "--age-file", type=str, help="File containing age information for each scan path.")
    parser.add_argument("-r", "--reuse-existing-segmentation", action="store_true", help="Reuse existing segmentations stored in the output folder.")
    args = parser.parse_args()

    # Ensure the output directory exists
    if not os.path.exists(args.output):
        os.makedirs(args.output)

    with open(args.input, 'r') as f:
        nifti_files = f.readlines()

    age_info = {}
    if args.age_file:
        with open(args.age_file, 'r') as f:
            age_info = json.load(f)

    results = []
    model = MerlinCTAbdomenVLM()

    for nifti_file in nifti_files:
        nifti_file = nifti_file.strip()
        has_mass_detected = False
        example_name = os.path.splitext(os.path.basename(nifti_file))[0]

        # Load scan
        scan = nib.load(nifti_file)

        # Obtain mass segmentation
        segmentation_results = mass_segmentation.get_mass_segmentations(
            nifti_file, 
            output=os.path.join(args.output, f"segmentation_output/{example_name}"), 
            reuse_existing_segmentation=args.reuse_existing_segmentation, 
            organ="liver"
        )
        
        # If no mass is detected or if detected lesions are smaller than 2 mm
        if segmentation_results.get("segmentation").get_fdata().max() == 0 or all(
            mass_size_calculator.MassSizeCalculator.calculate(mask, segmentation_results.get("voxel_spacing"), method="3d", unit="mm") < 2
            for mask in split_masks(segmentation_results.get("segmentation"))
        ):
            results.append({
                "final_recommendation": "Findings: NO MASS DETECTED ON CT; Decision: No further follow-up required",
                "file_path": nifti_file,
                "decision_path": "Findings: NO MASS DETECTED ON CT; Decision: No further follow-up required",
                "imaging_feature_type": None,
                "lesion_size": None,
                "age": age_info.get(nifti_file),
                "other_patient_information": None,
                "imaging_features_similarities": None,
                "background_risk": None
            })
            continue
        
        # Extract individual masks
        individual_masks = split_masks(segmentation_results.get("segmentation"))
        voxel_spacing = segmentation_results.get("voxel_spacing")
        lesion_sizes = [
            mass_size_calculator.MassSizeCalculator.calculate(mask, voxel_spacing, method="3d", unit="cm")
            for mask in individual_masks
        ]
        largest_size = max(lesion_sizes)

        # Simulate patient risk information
        patient_info = ""
        age = age_info.get(nifti_file)
        if age and age > 40:
            patient_info = "Older patient (>40 years of age)"
        background_risk = is_high_risk(patient_info)

        # Use Vision Language Model to determine imaging features type
        imaging_similarities = model.image_text_matching(
            nifti_image_paths=[nifti_file],
            questions=[BENIGN_IMAGING_FEATURES[0], SUSPICIOUS_IMAGING_FEATURES[0], FLASH_FILLING_IMAGING_FEATURES[0]]
        )

        similarities = list(map(lambda x: x.get("similarity"), imaging_similarities))
        max_index = np.argmax(similarities)
        imaging_features_type = ["Benign imaging features", "Suspicious imaging features", "Flash-filling imaging feature"][max_index]
        
        # Determine decision path based on clinical guidelines
        decision_path, final_recommendation = "", ""
        if largest_size < 1:
            decision_path += f"INCIDENTAL LIVER MASS DETECTED ON CT; <1 cm; "
            decision_path += "Low-risk patient; " if not background_risk else "High-risk patient; "
            final_recommendation = "Benign, no further follow-up" if not background_risk else "Follow-up MRI in 3-6 months"
        elif 1 <= largest_size <= 1.5:
            decision_path += f"INCIDENTAL LIVER MASS DETECTED ON CT; 1.0-1.5 cm; "
            if imaging_features_type == "Benign imaging features":
                decision_path += f"{imaging_features_type}; Decision: Benign, no further follow-up"
                final_recommendation = "Benign, no further follow-up"
            elif imaging_features_type == "Suspicious imaging features":
                decision_path += f"{imaging_features_type}; Decision: Hepatic MRI now"
                final_recommendation = "Hepatic MRI now"
            elif imaging_features_type == "Flash-filling imaging feature":
                decision_path += f"\"Flash-filling\" imaging feature; "
                decision_path += "Low-risk patient; " if not background_risk else "High-risk patient; "
                final_recommendation = "Benign, no further follow-up" if not background_risk else "Hepatic MRI now"
        elif largest_size > 1.5:
            decision_path += f"INCIDENTAL LIVER MASS DETECTED ON CT; >1.5 cm; "
            if imaging_features_type == "Benign imaging features":
                decision_path += f"{imaging_features_type}; Decision: Benign, no further follow-up"
                final_recommendation = "Benign, no further follow-up"
            elif imaging_features_type in ["Suspicious imaging features", "Flash-filling imaging feature"]:
                decision_path += f"{imaging_features_type}; "
                decision_path += "Low-risk patient; Decision: Hepatic MRI now" if not background_risk else "High-risk patient; Decision: Hepatic MRI now or biopsy"
                final_recommendation = "Hepatic MRI now" if not background_risk else "Hepatic MRI now or biopsy"

        results.append({
            "final_recommendation": final_recommendation,
            "file_path": nifti_file,
            "decision_path": decision_path,
            "imaging_feature_type": imaging_features_type,
            "lesion_size": largest_size,
            "age": age,
            "other_patient_information": patient_info,
            "imaging_features_similarities": similarities,
            "background_risk": background_risk
        })

    # Write the results to output file
    all_results_file = os.path.join(args.output, "all_predictions.json")
    write_results_to_a_file(results, all_results_file)


if __name__ == "__main__":
    main()

