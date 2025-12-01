import nibabel as nib
from totalsegmentator.python_api import totalsegmentator as totalsgementator_api
import totalsegmentator
totalsegmentator.config.nr_threads_torch = 1  # Adjust this number as needed
totalsegmentator.config.nr_threads_nifti = 1 
totalsegmentator.config.torch.set_num_threads(1)
import torch
torch.set_num_threads(1)

#  to make a difference between the module and the api in terms of names
import sys


def get_organ_segmentation(nifti_file, organ="liver", output: str = "output_segmentation_directory"):
    """Get slices of a specific organ from a DICOM file."""
    # Load the DICOM file
    dicom_image = nib.load(nifti_file)
    # can you load the patient information from the DICOM
    # Load patient information from the DICOM file
    dicom_header = dicom_image.header
    # Convert the DICOM image to a NIfTI image
    nifti_image = nib.Nifti1Image(dicom_image.get_fdata(), dicom_image.affine)
    # TODO test if to use the nifti image or the dicom image
    
    # Use TotalSegmentator to segment the organs
        
    # segmentation = totalsgementator_api(nifti_image, task="liver_vessels", output="output", verbose=True)
    if organ == "liver":
        roi_subset = ['liver', 'spleen']
    elif organ == "renal" or organ == "kidney":
        roi_subset = ['kidney_right', 'kidney_left']
    elif organ.lower() == "gallbladder":
        roi_subset = ["gallbladder"]
    elif organ.lower() == "lung":
        roi_subset = ["lung_upper_lobe_left", "lung_lower_lobe_left",
          "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right"]
    else:
        raise NotImplementedError(f"organ {organ} is not supported")
    try:
        organ_segmentation = totalsgementator_api(nifti_image, roi_subset=roi_subset, task="total", output=output, verbose=True, force_split=True)
    # liver_vessels
    except Exception as e:
        print("could not get organ segmentation because of " + e)
    # can I locate the differece
    
    # organ_segmentation
    # nifti_image
    
    # Extract the slices for the specified organ
    # Get the original image data and segmentation mask data
    original_data = nifti_image.get_fdata()
    # segmentation_mask = nib.load(f"{output}/{roi_subset[0]}.nii.gz").get_fdata()
    # Multiply the mask with original image to get organ intensities
    organ_intensities = original_data * organ_segmentation.get_fdata()
    
    # Create a new NIfTI image with the organ intensities
    organ_segmentation = nib.Nifti1Image(organ_intensities, nifti_image.affine)
    return organ_segmentation
    
