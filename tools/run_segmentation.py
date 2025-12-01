import sys
sys.path.insert(0, ".")

from core.integrations.mass_segmentation import get_mass_segmentations
from core.utils.mass_size_calculator import MassSizeCalculator
from scipy.ndimage import label
from tqdm import tqdm
import os
import pandas as pd
from argparse import ArgumentParser


def main():
    parser = ArgumentParser()
    parser.add_argument("--organ", type=str, choices=["liver", "lung", "renal","total"], required=True)
    parser.add_argument("-i", "--input", type=str, help="File index of scans to run on")
    parser.add_argument("-u", "--unit", type=str, choices=["mm", "cm"], help="On which unit to measure and report the lesion sizes")
    parser.add_argument("-o", "--output-path", type=str, help="output csv location")
    args = parser.parse_args()
    # files/filenames/ANEURYSM/lesion_size_mentioned_correlnation/lesion_size_mentioned_split.txt
    try:
        files_df = pd.read_csv(args.input, index_col=False, header=None)
        files_df.rename(columns={0: "file_path"}, inplace=True)
    except pd.errors.ParserError:
        with open(args.input) as f:
            files_list = f.readlines()
        files_list = [f.strip() for f in files_list]
        files_df = pd.DataFrame(files_list, columns=["file_path"])
    files_df['largest_lesion_size'] = 0.0

    for idx, row in tqdm(files_df.iterrows(), total=len(files_df), desc="Processing files"):
        file = row["file_path"]
        try:
            output = os.path.join(args.output_path, "output_segments", f"segmentation_{idx}_{os.path.normpath(os.path.basename(os.path.dirname(file)))}")
            os.makedirs(output, exist_ok=True)
            # create in the segmentation output folder also a link for the farther scan to prevent matches and so on
            os.symlink(src=file,dst=os.path.join(output,"original_scan.nii"))
            segmentation_results = get_mass_segmentations(nifti_file=file, organ=args.organ, output=output)
            
            individual_masks = split_masks(segmentation_results["fdata"])
            mass_sizes = []
            
            for mask in individual_masks:
                size = MassSizeCalculator.calculate(
                    mask=mask,
                    voxel_spacing=segmentation_results["voxel_spacing"],
                    method="3d",
                    unit=args.unit
                )
                mass_sizes.append(size)
            
            largest_mass_size = max(mass_sizes) if mass_sizes else 0
            files_df.at[idx, 'largest_lesion_size'] = largest_mass_size
            print(f"largest_mass_size for {file} is {largest_mass_size}")
        except Exception as e:
            print(f"failed on index {idx} with file {file}")
            print(e)
    # Output CSV path, e.g.: "outputs/liver/totalsegmentator_validation/lesion_size_mentioned.csv"
    # write with the index since the results are used in the output as such....
    # until I will find something better
    files_df.to_csv(os.path.join(args.output_path, f"segmentation_{args.organ}_results.csv"))
    
def split_masks(mass_segmentation):
    labeled_array, num_features = label(mass_segmentation)
    return [(labeled_array == tumor_label) for tumor_label in range(1, num_features + 1)]

if __name__ == "__main__":
    main()
