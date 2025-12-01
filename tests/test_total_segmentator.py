import nibabel as nib
from totalsegmentator.python_api import totalsegmentator


def main():
    # Usage 
    # Replace with your actual input path
    input_path = "/path/to/your/data/volume.nii.gz"
    output_path = "outputs/totalsegmentator"
    input_img = nib.load(input_path) # task_type = "total"
    task_type = "total"
    output_img = totalsegmentator(input_img, output_path, task=task_type, fast=True) 
    nib.save(output_img, output_path)


if __name__ == "__main__":
    main()
