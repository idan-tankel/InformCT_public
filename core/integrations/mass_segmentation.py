import nibabel as nib
from totalsegmentator.python_api import totalsegmentator
from typing import Literal
import nibabel as nib
import os
import glob
import hashlib

def get_mass_segmentations(
    nifti_file: str,
    output: str = "segmentation_output",
    reuse_existing_segmentation: bool = False,
    organ: Literal["liver", "lung", "kidney", "renal", "total"] = "liver",
    existing_segmentation_path: str = None,
    verbose: bool = True
) -> dict:
    """
    Segment the specified organ from a DICOM file and calculate its volume and radius.
    Parameters:
    dicom_file (str): Path to the DICOM file or a loaded NIfTI image.
    output (str): Directory to save the segmentation output.
    reuse_existing_segmentation (bool): whenever to reuse existing nii.gz segmentation files that exist in the output folder
    organ (Literal["liver", "lung", "kidney", "renal"]): The organ to segment.
    Returns:
    dict: A dictionary containing:
        - "segmentation": The segmented NIfTI image.
        - "volume": The 3D volume of the segmented organ.
    """

    if (not isinstance(nifti_file, nib.Nifti1Image)) and (not isinstance(nifti_file, nib.Nifti2Image)):
        dicom_image = nib.load(nifti_file)
    else:
        dicom_image = nifti_file

    nifti_image = nib.Nifti1Image(dicom_image.get_fdata(), dicom_image.affine)
    
    if organ == "liver":
        task = "liver_vessels"
        layer_to_pick = 2
    elif organ == "kidney" or organ == "renal":
        task = "kidney_cysts"
        layer_to_pick = 1
    elif organ.lower() == "lung":
        task = "lung_nodules"
        layer_to_pick = 2
    elif organ.lower() == "gallbladder":
        task = "gallbladder"
    elif organ.lower() == "pancreas":
        # only while preprocessing for now
        task = "Task0007_pancreas" # nnunet based
        layer_to_pick = 2 # tumors
    elif organ.lower() == "total":
        task = "total"  # run all segmentations
        layer_to_pick = None
    else:
        raise NotImplementedError(f"organ {organ} is not supported")
    # segmentation = find_existing_nifty_files(output)
    unique_identifier = hashlib.sha256(os.path.normpath(nifti_file).replace(os.sep,"_").encode()).hexdigest()
    # other_unique_identifier = "/".join(os.path.normpath(nifti_file).split("/")[-3:-1])
    real_output = os.path.join(output, unique_identifier)
    if not (reuse_existing_segmentation):
        if os.path.exists(output):
            # create a unique indentifier form the output path
            print(f"segmentation is stored into {real_output}")
        else:
            real_output = output
        segmentation = totalsegmentator(nifti_image, task=task, output=real_output, verbose=verbose)
    else:
        # check if segmentation exists
        if existing_segmentation_path and os.path.exists(existing_segmentation_path):
            segmentation = nib.load(existing_segmentation_path)
            # layer_to_pick determined by organ  the mask is binary now after loading, there is no layer2
        elif not os.path.exists(real_output):
            segmentation = totalsegmentator(nifti_image, task=task, output=real_output, verbose=False)
        # segmentation exists, let's load it
        else:
            segmentation = nib.load(os.path.join(real_output,"segmentation.nii.gz"))
            layer_to_pick = 1  # the mask is binary now after loading, there is no layer2
    d3_volume_data = segmentation.get_fdata()
    if layer_to_pick is not None:
        d3_volume = (d3_volume_data == layer_to_pick).astype(int)

    return {"segmentation": segmentation, "fdata": d3_volume, "voxel_spacing": segmentation.header.get_zooms()}
    


def find_existing_nifty_files(directory):
    # Create search patterns for both .nii and .nii.gz files
    nii_pattern = os.path.join(directory, "**/*.nii")
    nii_gz_pattern = os.path.join(directory, "**/*.nii.gz")
    
    # Find all matching files recursively
    nii_files = glob.glob(nii_pattern, recursive=True)
    nii_gz_files = glob.glob(nii_gz_pattern, recursive=True)
    
    # Combine both lists
    all_nifti_files = nii_files + nii_gz_files
    if len(all_nifti_files) > 0:
        most_recent_file = max(all_nifti_files, key=os.path.getmtime)
        # open the most recent file using nib
        content = nib.load(most_recent_file)
        return content
    else:
        return None