#!/bin/bash

# Set DATA_DIR to your data directory containing .nii files
# Example: export DATA_DIR=/path/to/your/Liver_Data
DATA_DIR="${DATA_DIR:-/path/to/your/data}"

for file in `find "$DATA_DIR" -iname '*.nii' -type f -not -path '*segmentation*'`
do
    python tools/hand_crafted_code_output.py --nii-files "$file" --output volume_0_segmentation
done
