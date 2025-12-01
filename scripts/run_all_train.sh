#!/bin/bash

# Set DATA_DIR to your data directory containing .nii files
# Example: export DATA_DIR=/path/to/your/Liver_Data
DATA_DIR="${DATA_DIR:-/path/to/your/data}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/exps}"

array=`find "$DATA_DIR" -iname "*.nii"`
"$(echo "${array[@]}" | tr '\n' ' ')"
# python hand_crafted_code_output.py "$(echo "${array[@]}" | tr '\n' ' ')" -o "$OUTPUT_DIR"
find  "$DATA_DIR" -iname "*.nii" -type f -print0 | xargs -0 -I {} python hand_crafted_code_output.py -i {}
find  "$DATA_DIR" -iname "*.nii" -type f -print0 | xargs -0 -I {} python outputs/parsed_guidelines_scripts/pancreas/v1.py -i {}
