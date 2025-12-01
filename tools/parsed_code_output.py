import sys
sys.path.insert(0, ".")

import core.integrations.organ_slicing
import core.integrations.mass_segmentation
from core.integrations.visual_question_answering.merlin_vlm import query_image_with_questions
import scipy.ndimage as ndimage
from multiprocessing import freeze_support
import nibabel as nib
from scipy.ndimage import label
import numpy as np

def get_patient_information():
    # Placeholder function to simulate the patient information retrieval
    return {
        'age': 45,
        'background_diseases': ['hepatitis', 'nonalcoholic steatohepatitis']
    }

def segment():
    # Placeholder function to simulate organ segmentation
    pass



def split_masks(mass_segmentation):
    individual_masks = []
    
    # Iterate over each slice in the mass segmentation
    # the slice segmentation is a Nifti Image,
    image_data = mass_segmentation.get_fdata()
    
    labeled_array, num_features = label(image_data)
    print(f"Number of tumors detected: {num_features}")
    individual_masks = [(labeled_array == tumor_label) for tumor_label in range(1, num_features + 1)]
    return individual_masks

def calculate_mass_size(mask,voxel_spacing,origin):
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
    return radius_cm  # Simplified calculation, needs proper implementation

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
            return True
    return False

def validate_diagnostic_pipeline(nii_file: nib.nifti1.Nifti1Image):
    patient_info = get_patient_information()
    # loaded_nii_file = nib.load(nii_file)
    # print(loaded_nii_file.header)
    slices = core.integrations.organ_slicing.get_organ_segmentation(nii_file, 'liver')
    mass_segmentation = core.integrations.mass_segmentation.get_mass_segmentations(nii_file)
    # Split the mass segmentation into individual masks
    # Process each individual mask
    print(nii_file)
    individual_masks = split_masks(mass_segmentation)
    mass_sizes = []
    voxel_spacing = mass_segmentation.header.get_zooms()
    origin = mass_segmentation.affine[:3, 3]
    for mask in individual_masks:
        mass_size = calculate_mass_size(mask, voxel_spacing, origin)
        mass_sizes.append(mass_size)

    # Rest of the code...
    # TODO later on split the volume into a few different masks, based on 1 areas in the scan
    # The masks are supposed to be 3D masks
    print(mass_sizes)

    largest_mass_size = max(mass_sizes)
    largest_mask_index = np.argmax(mass_sizes)

    if largest_mass_size < 1:
        if is_high_risk(patient_info):
            return "Follow-up MRI in 3-6 months"
        else:
            return "Benign, no further follow-up"
    elif 1 <= largest_mass_size < 1.5:
        # Placeholder for determining imaging features
        # test up the flash filling features in the image
        questions = [
            "sharp margin",
            "ronded margin",
            "mild margin",
            "soft margin"
            # "homogeneous low attenuation (less than 20 Hounsfield units [HU]) on noncontrast and/or portal venous–phase imaging",
            # "characteristic features of hemangiomas",
            # "focal nodular hyperplasia (FNH)",
            # "focal fatty sparing or deposition",
            # "perfusional change"
        ]
        answer = query_image_with_questions(nifti_scan=mass_segmentation, questions=questions)
        print(answer)
        imaging_features = 'Benign'  # This should be determined by actual imaging data
        if imaging_features == 'Benign':
            return "Benign, no further follow-up"
        elif imaging_features == 'Suspicious':
            return "Hepatic MRI now"
        elif imaging_features == 'Flash-filling':
            if is_high_risk(patient_info):
                return "Hepatic MRI now"
            else:
                return "Benign, no further follow-up"
    else:
        # largest_mass_size >= 1.5
        imaging_features = 'Suspicious'  # This should be determined by actual imaging data
        if imaging_features == 'Benign':
            return "Benign, no further follow-up"
        elif imaging_features in ['Suspicious', 'Flash-filling']:
            if is_high_risk(patient_info):
                return "Hepatic MRI now or biopsy"
            else:
                return "Hepatic MRI now"


def main():
    nii_file = 'path_to_nii_file.nii'  # Replace with actual DICOM file path
    result = validate_diagnostic_pipeline(nii_file)
    print(result)

if __name__ == "__main__":
    # freeze_support()  # Add this line
    main()