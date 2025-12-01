import sys
sys.path.insert(0, ".")

import core.integrations.organ_slicing
import core.integrations.mass_segmentation
import json
from pathlib import Path
import pandas as pd
import os
import scipy.ndimage as ndimage
from multiprocessing import freeze_support
import nibabel as nib
from utils.imaging_features_cheatsheet import BENIGN_IMAGING_FEATURES, FLASH_FILLING_IMAGING_FEATURES, SUSPICIOUS_IMAGING_FEATURES
from utils.imaging_features_long_cheatsheet import BENIGN_IMAGING_FEATURES, FLASH_FILLING_IMAGING_FEATURES, SUSPICIOUS_IMAGING_FEATURES
from scipy.ndimage import label
import numpy as np
import argparse
import logging






def get_patient_information():
    # Placeholder function to simulate the patient information retrieval
    return {
        'age': 45,
        'background_diseases': ['hepatitis', 'nonalcoholic steatohepatitis']
    }

def segment():
    # Placeholder function to simulate organ segmentation
    pass



def split_masks(mass_segmentation: np.ndarray):
    individual_masks = []
    
    # Iterate over each slice in the mass segmentation
    # the slice segmentation is a Nifti Image,
    image_data = mass_segmentation
    
    labeled_array, num_features = label(image_data)
    print(f"Number of tumors detected: {num_features}")
    individual_masks = [(labeled_array == tumor_label) for tumor_label in range(1, num_features + 1)]
    return individual_masks
    

def calculate_mass_size_cm(mask, voxel_spacing, origin):
    # Calculate the radius of the mass from the segmentation mask
    # Assuming mask is a binary 3D numpy array
    # Get the number of voxels
    voxel_volume = np.prod(voxel_spacing)
    tumor_volume_voxels = np.sum(mask)
    tumor_volume = tumor_volume_voxels * voxel_volume
    # # Typical values might be like [1.5, 1.5, 2.0] mm
    # voxel_spacing = [1.0, 1.0, 1.0]  # placeholder, should get from NIfTI header
    # # Convert voxel-space radius to physical space (multiply by average voxel spacing)
    radius_mm = (3 * tumor_volume / (4 * np.pi)) ** (1/3)
    radius_cm = radius_mm / 10
    return radius_cm 

def is_high_risk(patient_info):
    high_risk_factors = [
        'hepatitis',
        'alcoholism',
        'nonalcoholic steatohepatitis',
        'primary biliary cirrhosis',
        'sclerosing cholangitis',
        'choledochal cysts',
        'hemochromatosis',
        'anabolic steroid use'
    ]
    for disease in patient_info['background_diseases']:
        if disease in high_risk_factors:
            risk_level = True
    risk_level = False
    return risk_level

def validate_diagnostic_pipeline(nii_file: nib.nifti1.Nifti1Image,example_name: str = "0",output_folder:str = None):
    patient_info = get_patient_information()
    # loaded_nii_file = nib.load(nii_file)
    # print(loaded_nii_file.header)
    from core.integrations.visual_question_answering.CTAbdomenVLM import MerlinCTAbdomenVLM
    CTAbdomenVLM = MerlinCTAbdomenVLM()
    CTAbdomenVLM.load_model()
    # try:
    #     benign_scores = CTAbdomenVLM.image_text_matching(nifti_image_paths=nii_file, questions=BENIGN_IMAGING_FEATURES[0])
    # except Exception as e:
    #     logging.error(f"Error in image_text_matching for benign_scores: {str(e)}")
    #     benign_scores = 0  # or some default value
    # suspicious_scores = CTAbdomenVLM.image_text_matching(nifti_image_paths=nii_file, question=SUSPICIOUS_IMAGING_FEATURES[0])
    # flash_filling_scores = CTAbdomenVLM.image_text_matching(nifti_image_path=nii_file, question=FLASH_FILLING_IMAGING_FEATURES[0])
    imaging_feature_names = ['Benign', 'Suspicious', 'Flash-filling']
    # imaging_similarities = [benign_scores, suspicious_scores, flash_filling_scores]
    # imaging_similarities = [list(map(lambda x:x.get("similarity"),i)) for i in imaging_similarities]
    # imaging_similarities = np.array(imaging_similarities)
    # # other option
    # max_index = np.argmax(imaging_similarities, axis=0).item()
    imaging_similarities = CTAbdomenVLM.image_text_matching(nifti_image_paths=[nii_file],questions=[BENIGN_IMAGING_FEATURES[0],SUSPICIOUS_IMAGING_FEATURES[0],FLASH_FILLING_IMAGING_FEATURES[0]])
    similarities = list(map(lambda x:x.get("similarity"), imaging_similarities))
    max_index = np.argmax(similarities)
    imaging_features_type = imaging_feature_names[max_index]

    print(imaging_features_type)
    # slices = core.integrations.organ_slicing.get_organ_segmentation(nii_file, 'liver')
    # TODO add logging and progress after each step was done to the endpoint user
    try:
        segmentation_results = core.integrations.mass_segmentation.get_mass_segmentations(nii_file,output=os.path.join(output_folder,f"segmentation_output/{example_name}"))
    except Exception as e:
        print(e)
    # Split the mass segmentation into individual masks
    # Process each individual mask
    individual_masks = split_masks(segmentation_results.get("volume"))
    mass_sizes = []
    voxel_spacing = segmentation_results.get("segmentation").header.get_zooms()
    origin = segmentation_results.get("segmentation").affine[:3, 3]
    for mask in individual_masks:
        mass_size = calculate_mass_size_cm(mask, voxel_spacing, origin)
        mass_sizes.append(mass_size)

    # Rest of the code...
    # TODO later on split the volume into a few different masks, based on 1 areas in the scan
    # The masks are supposed to be 3D masks
    print(mass_sizes)
    if len(mass_sizes) == 0:
        # no masses found
        largest_mass_size = 0
    else:
        largest_mass_size = max(mass_sizes)
    if largest_mass_size <= 0.25:
        risk_level = "No further follow-up required"
    elif 0.25 < largest_mass_size < 1:
        if is_high_risk(patient_info):
            risk_level = "Follow-up MRI in 3-6 months"
        else:
            risk_level = "Benign, no further follow-up"
    elif 1 <= largest_mass_size < 1.5:
        # Placeholder for determining imaging features
        # test up the flash filling features in the image
        # calculate the imaging features based on argmax
        
        if imaging_features_type == 'Benign':
            risk_level = "Benign, no further follow-up"
        elif imaging_features_type == 'Suspicious':
            risk_level = "Hepatic MRI now"
        elif imaging_features_type == 'Flash-filling':
            if is_high_risk(patient_info):
                risk_level = "Hepatic MRI now"
            else:
                risk_level = "Benign, no further follow-up"
    else:
        # largest_mass_size >= 1.5
        if imaging_features_type == 'Benign':
            risk_level = "Benign, no further follow-up"
        elif imaging_features_type in ['Suspicious', 'Flash-filling']:
            if is_high_risk(patient_info):
                risk_level = "Hepatic MRI now or biopsy"
            else:
                risk_level = "Hepatic MRI now"
            
    imaging_similarities_explained = {k: v for (k, v) in zip(imaging_feature_names,imaging_similarities)}
    image_similarities = {k: float(v) for k,v in zip(imaging_feature_names,similarities)}
    output = {
        "risk_level": risk_level,
        "imaging_feature_type": imaging_features_type,
        "lesion_size": largest_mass_size,
        "imaging_features_similarities": image_similarities,
        "backgrond_risk": is_high_risk(patient_info),
        "file_path": list(imaging_similarities_explained.values())[0].get("image")
    }
    return output

def main():
    parser = argparse.ArgumentParser(description='Validate diagnostic pipeline for a given NIfTI file.')
    parser.add_argument("-i",'--nii-files', help='Path to one or more NIfTI files')
    parser.add_argument("-o",'--output-folder', type=str, default='outputs_test', help='Path to the output JSON file; folder')
    args = parser.parse_args()
    os.makedirs(args.output_folder,exist_ok=True)
    # TODO add this creation to the prompts for the script creation
    logging.basicConfig(
        filename=os.path.join(args.output_folder,'stdout.log'),
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    assert os.path.exists(args.nii_files)
    if args.nii_files.endswith('.nii'):
        nii_files = [args.nii_files]
    else:
        with open(args.nii_files) as f:
            nii_files = f.readlines()
    # trim the file name
    nii_files = [f.strip() for f in nii_files]
    print(nii_files[0])
    print(len(nii_files))
    df = pd.DataFrame({"file_path": nii_files})
    # df.set_index("file_path",inplace=True)
    results = []
    for nii_file in nii_files:
        logging.info(f"Starting analysis for file: {nii_file}")
        result = validate_diagnostic_pipeline(nii_file,example_name=nii_file.split('/')[-1].split('.')[0],output_folder=args.output_folder)
        os.makedirs(args.output_folder, exist_ok=True)
        if os.path.exists(os.path.join(args.output_folder, "output_predictions")):
            mode = "a"
        else:
            mode = "w"
        with open(os.path.join(args.output_folder, "output_predictions"),mode) as f:
            json.dump(result,f,indent=4)
            results.append(result)
            f.write(r"\n")
            print(f"Results saved to {os.path.join(args.output_folder, os.path.basename(nii_file).split('.')[0])}.json")
            # 
    # Configure logging
    # add results to the dataframe
    results_df = pd.DataFrame(results)
    # concatenate to the real df
    df = df.merge(results_df)
    # expand the image_features_similarities
    # that also should be not coded here but in the guidelines or in the postprocess phase or something
    # load the ground truth file
    df.to_json(os.path.join(args.output_folder,"results_with_gt.json"),orient="records", indent=4,index=False)


if __name__ == "__main__":
    # freeze_support()  # Add this line
    main()
