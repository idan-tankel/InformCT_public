# Git head hash: 50146d81e12e6b63b7c4dd7fd43cf2875f9a7f9f

import os
import argparse
import nibabel as nib
import numpy as np
from core.integrations.mass_segmentation import get_mass_segmentations
from core.utils.mass_size_calculator import MassSizeCalculator
from core.integrations.visual_question_answering.CTAbdomenVLM import MerlinCTAbdomenVLM
from core.utils.logging import write_results_to_a_file
import json
import pandas as pd

BENIGN_IMAGING_FEATURES = ["sharp margin homogeneous low attenuation (less than 20 Hounsfield units [HU]) on noncontrast and/or portal venous–phase imaging, characteristic features of hemangiomas, FNH, focal fatty sparing or deposition, perfusional change"]
SUSPICIOUS_IMAGING_FEATURES = ["ill-defined margins, heterogeneous density, mural thickening or nodularity, thick septa, intermediate to high attenuation on portal venous–phase imaging (>20 HU, in the absence of pseudoenhancement), enhancement >20 HU"]
FLASH_FILLING_IMAGING_FEATURES = ["uniform hyperenhancement relative to hepatic parenchyma on arterial-phase postcontrast imaging"]
DECISION_PATHS = [
    "Age at presentation: <65 years; Size of cyst: <1.5 cm; Decision: Reimage every 1 year for 5 years; Stable over initial 5 years: Reimage every 2 years for 2 years; Stable over minimum 9 years: STOP.",
    "Age at presentation: <65 years; Size of cyst: <1.5 cm; Decision: Reimage every 1 year for 5 years; Interval growth: Cyst is <1.5 cm; Decision: Reimage every 1 year or EUS/FNA; Stable over minimum 10 years: STOP.",
    "Age at presentation: <65 years; Size of cyst: <1.5 cm; Decision: Reimage every 1 year for 5 years; Interval growth: Cyst is ≥1.5 cm; Decision: Move to Figure 2 or EUS/FNA.",
    "Age at presentation: 65-79 years; Size of cyst: <1.5 cm; Decision: Reimage every 2 years for 5 years; Stable over 10 years: STOP.",
    "Age at presentation: 65-79 years; Size of cyst: <1.5 cm; Interval growth: Cyst is <1.5 cm; Decision: Reimage every 1 year or EUS/FNA; Stable over minimum 10 years: STOP.",
    "Age at presentation: 65-79 years; Size of cyst: <1.5 cm; Interval growth: Cyst is ≥1.5 cm; Decision: Move to Figure 2 or EUS/FNA.",
    "Findings: NO MASS DETECTED ON CT; Decision: No further follow-up required."
]

def split_masks(mass_segmentation: np.ndarray):
    from scipy.ndimage import label
    individual_masks = []
    labeled_array, num_features = label(mass_segmentation)
    for tumor_label in range(1, num_features + 1):
        mask = (labeled_array == tumor_label)
        individual_masks.append(mask)
    return individual_masks

def process_ct_scan(scan_path, output, reuse_segmentation, measure_type, age=None):
    organ = "pancreas"
    # segmentation_map = "path/to/your/segmentation_map.json"
    segmentation_map = "files/filenames/PANCREAS/pancreas_small_map_to_seg_location.json"
    def load_segmentation_map(segmentation_map_path):
        with open(segmentation_map_path, 'r') as f:
            segmentation_map = json.load(f)
        return segmentation_map

    segmentation_map = load_segmentation_map(segmentation_map)
    existing_segmentation_path = segmentation_map.get(scan_path) 
    mass_segmentations = get_mass_segmentations(nifti_file=scan_path, output=output, reuse_existing_segmentation=reuse_segmentation, organ=organ,existing_segmentation_path=existing_segmentation_path)
    fdata = mass_segmentations["fdata"]
    voxel_spacing = mass_segmentations["voxel_spacing"]
    individual_masks = split_masks(fdata)
    mass_sizes = []
    hu_values = []

    for mask in individual_masks:
        mass_size = MassSizeCalculator.calculate(mask=mask, voxel_spacing=voxel_spacing, method=measure_type, unit="cm")
        mass_sizes.append(mass_size)
        hu_value = np.mean(fdata[mask])
        hu_values.append(hu_value)
    
    return mass_sizes, hu_values, individual_masks

def get_age_info(patient_scan_path, age_data):
    if age_data and patient_scan_path in age_data:
        return age_data[patient_scan_path]
    return None

def is_high_risk_vlm(scan_path):
    model = MerlinCTAbdomenVLM()
    similarities = model.image_text_matching(nifti_image_paths=[scan_path],questions=[
        SUSPICIOUS_IMAGING_FEATURES[0], "Are there any thick septa in the findings?", "Is there mural thickening?"])
    return any(similarity["similarity"] > 0.90 for similarity in similarities)

def process_scan_files(input_path, output_path, age_file=None, reuse_segmentation=False, measure_type="3d", verbose=False):
    with open(input_path, 'r') as f:
        scan_paths = f.readlines()
    age_data = None
    if age_file and os.path.isfile(age_file):
        with open(age_file, 'r') as f:
            age_data = json.load(f)
    
    results = []
    for scan_path in scan_paths:
        scan_path = scan_path.strip()
        if not os.path.isfile(scan_path):
            continue
        
        patient_age = get_age_info(scan_path, age_data)
        if verbose:
            print(f"Processing scan: {scan_path}, Age: {patient_age}")
        
        high_risk = is_high_risk_vlm(scan_path)
        mass_sizes, hu_values, masks = process_ct_scan(scan_path, output=output_path, reuse_segmentation=reuse_segmentation, measure_type=measure_type, age=patient_age)
        
        if not mass_sizes:
            recommendation = DECISION_PATHS[-1]
            results.append({
                "final_recommendation": recommendation,
                "file_path": scan_path,
                "decision_path": recommendation,
                "lesion_size": None,
                "age": patient_age,
                "other_patient_information": {},
                "background_risk": high_risk
            })
            continue
        
        for mass_size in mass_sizes:
            if mass_size < 0.2:
                recommendation = DECISION_PATHS[-1]
            elif patient_age and patient_age < 65:
                if mass_size < 1.5:
                    if high_risk:
                        recommendation = DECISION_PATHS[2]
                    else:
                        recommendation = DECISION_PATHS[0]
                else:
                    recommendation = DECISION_PATHS[1]
            else:
                if mass_size < 1.5:
                    if high_risk:
                        recommendation = DECISION_PATHS[5]
                    else:
                        recommendation = DECISION_PATHS[3]
                else:
                    recommendation = DECISION_PATHS[4]

            results.append({
                "final_recommendation": recommendation,
                "file_path": scan_path,
                "decision_path": recommendation,
                "lesion_size": mass_size,
                "age": patient_age,
                "other_patient_information": {},
                "background_risk": high_risk
            })
    
    os.makedirs(output_path, exist_ok=True)
    output_file = os.path.join(output_path, "all_predictions.json")
    df = pd.DataFrame(results)
    df.to_json(output_file, orient="records", indent=4)
    if verbose:
        print(f"Results saved to {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CT Diagnostic Pipeline")
    parser.add_argument('-i', '--input', type=str, required=True, help="Input .nii index file")
    parser.add_argument('-o', '--output', type=str, required=True, help="Output folder")
    parser.add_argument('-a', '--age-file', type=str, help="JSON file with patient ages")
    parser.add_argument('-r', '--reuse-existing-segmentation', action='store_true', help="Reuse existing segmentations")
    parser.add_argument('-v', '--verbose', action='store_true', help="Increase verbosity of output")
    parser.add_argument('-m', '--measure-type', type=str, choices=["3d", "2d", "bounding_circle"], default="3d", help="Measurement type for lesion size")
    
    args = parser.parse_args()
    process_scan_files(input_path=args.input, output_path=args.output, age_file=args.age_file, reuse_segmentation=args.reuse_existing_segmentation, measure_type=args.measure_type, verbose=args.verbose)