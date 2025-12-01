import argparse
import os
import json
import nibabel as nib
import numpy as np
from core.integrations.mass_segmentation import get_mass_segmentations
from core.utils.mass_size_calculator import MassSizeCalculator
from core.integrations.visual_question_answering.CTAbdomenVLM import MerlinCTAbdomenVLM
from core.utils.logging import write_results_to_a_file

BENIGN_IMAGING_FEATURES = [
    "FINDINGS: sharp margin homogeneous low attenuation (less than 20 Hounsfield units [HU]) on noncontrast and/or portal venous–phase imaging, characteristic features of hemangiomas, focal nodular hyperplasia (FNH), focal fatty sparing or deposition, perfusional change"
]
SUSPICIOUS_IMAGING_FEATURES = ["FINDINGS: ill-defined margins, heterogeneous density, mural thickening or nodularity, thick septa, intermediate to high attenuation on portal venous–phase imaging (>20 HU, in the absence of pseudoenhancement), If pre- and postcontrast CT is available, enhancement >20 HU is a suspicious feature."]
FLASH_FILLING_IMAGING_FEATURES = ["Uniform hyperenhancement relative to hepatic parenchyma on arterial-phase (including late arterial/early portal venous–phase) postcontrast imaging."]

def load_scan(scan_path):
    return nib.load(scan_path)

def split_masks(mass_segmentation):
    from scipy.ndimage import label
    individual_masks = []
    labeled_array, num_features = label(mass_segmentation)
    for tumor_label in range(1, num_features + 1):
        individual_masks.append((labeled_array == tumor_label).astype(int))
    return individual_masks

def main(input_file, output_folder, age_file=None, reuse_existing_segmentation=False, verbose=False, measure_type="3d"):
    # Load age information if available
    ages = {}
    if age_file:
        with open(age_file, 'r') as f:
            ages = json.load(f)

    model = MerlinCTAbdomenVLM()
    decisions = []

    with open(input_file, 'r') as f:
        scan_files = f.readlines()

    for scan_file in scan_files:
        scan_file = scan_file.strip()
        output_path = os.path.join(output_folder, f"{os.path.basename(scan_file)}_output.json")

        if not os.path.exists(output_folder):
            os.makedirs(output_folder)

        # Retrieve segmentations
        organ = "pancreas"
    # segmentation_map = "path/to/your/segmentation_map.json"
        segmentation_map = "files/filenames/PANCREAS/pancreas_small_map_to_seg_location.json"
        def load_segmentation_map(segmentation_map_path):
            with open(segmentation_map_path, 'r') as f:
                segmentation_map = json.load(f)
            return segmentation_map

        segmentation_map = load_segmentation_map(segmentation_map)
        existing_segmentation_path = segmentation_map.get(scan_file)
        segmentation_results = get_mass_segmentations(nifti_file=scan_file, output=output_folder, reuse_existing_segmentation=reuse_existing_segmentation, organ="pancreas",existing_segmentation_path=existing_segmentation_path)
        individual_masks = split_masks(mass_segmentation=segmentation_results["fdata"])
        voxel_spacing = segmentation_results["segmentation"].header.get_zooms()

        masses = []
        for mask in individual_masks:
            mass_size_mm = MassSizeCalculator.calculate(mask=mask, voxel_spacing=voxel_spacing, method=measure_type, unit="mm")
            masses.append(mass_size_mm)

        largest_mass_size = max(masses) if masses else 0
        patient_age = ages.get(scan_file, None)

        if largest_mass_size < 2:  # Consider as no lesion detected if smaller than 2mm.
            outcome = {
                "final_recommendation": "Findings: NO MASS DETECTED ON CT; Decision: No further follow-up required",
                "file_path": scan_file,
                "decision_path": "",
                "imaging_feature_type": None,
                "lesion_size": largest_mass_size,
                "age": patient_age,
                "other_patient_information": None,
                "imaging_features_similarities": None,
                "background_risk": False
            }
        else:
            # Simulate patient risk level and imaging feature extraction
            imaging_similarities = model.image_text_matching(nifti_image_paths=[scan_file], questions=BENIGN_IMAGING_FEATURES + SUSPICIOUS_IMAGING_FEATURES + FLASH_FILLING_IMAGING_FEATURES)
            similarities = list(map(lambda x: x.get("similarity"), imaging_similarities))
            max_index = np.argmax(similarities)
            imaging_features_type = ["Benign", "Suspicious", "Flash filling"][max_index]

            decision_path = "Not determined."  # Substitute with actual decision path logic.f

            outcome = {
                "final_recommendation": decision_path,
                "file_path": scan_file,
                "decision_path": decision_path,
                "imaging_feature_type": imaging_features_type,
                "lesion_size": largest_mass_size,
                "age": patient_age,
                "other_patient_information": "",  # Add other patient information if relevant.
                "imaging_features_similarities": similarities,
                "background_risk": imaging_features_type == "Suspicious"  # assumed risk determination.
            }

        decisions.append(outcome)

        # Write individual scan decision to file
        # with open(output_path, 'w') as of:
        #     json.dump(outcome, of, indent=4)

    # Write all decisions to consolidated file
    final_output_path = os.path.join(output_folder, "all_predictions.json")
    write_results_to_a_file(results=decisions, file_path=final_output_path)

    if verbose:
        print(f"Execution completed. Results saved to {final_output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Validate the diagnostic pipeline in CT images.')
    parser.add_argument('-i', '--input', type=str, required=True, help='Input NIfTI index file')
    parser.add_argument('-o', '--output', type=str, required=True, help='Output folder')
    parser.add_argument('-a', '--age-file', type=str, help='JSON file containing ages of patients by report path')
    parser.add_argument('-r', '--reuse-existing-segmentation', action='store_true', help='Reuse existing segmentation')
    parser.add_argument('-v', '--verbose', action='store_true', help='Increase verbosity of the run')
    parser.add_argument('-m', '--measure-type', choices=["3d", "2d", "bounding_circle"], default="3d", help='Measurement type for the lesion size')

    args = parser.parse_args()
    main(input_file=args.input, output_folder=args.output, age_file=args.age_file, reuse_existing_segmentation=args.reuse_existing_segmentation, verbose=args.verbose, measure_type=args.measure_type)