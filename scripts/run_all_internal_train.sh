#!/bin/bash

# Set OUTPUT_DIR to your output directory
# Example: export OUTPUT_DIR=/path/to/your/output
OUTPUT_DIR="${OUTPUT_DIR:-outputs/exps}"

array=`cat internal_dataset_filenames.txt`                                                                                                                                                    
"$(echo "${array[@]}" | tr '\n' ' ')"                                                                                                                                                         
for file in $array                                                                                                                                                                             
do                                                                                                                                                                                            
    name=$(basename "$(dirname "$file")")
	echo $name
	PYTHONPATH="." python outputs/parsed_guidelines_scripts/liver/v4.py --input $file --output "$OUTPUT_DIR/internal_dataset_script_v4/$name/liver"
	# remove the nii extension from the filename
		# python outputs/parsed_guidelines_scripts/adrenal/v4.py --input $file --output "$OUTPUT_DIR/internal_dataset_script_v4/$(basename "$file" .nii)/adrenal"  # remove the nii extension from the 

done
# Set DATA_DIR to your data directory containing .nii files
# find  "$DATA_DIR" -iname "*.nii" -type f -print0 | xargs -0 -I {} python hand_crafted_code_output.py -i {}                                                            
# find  "$DATA_DIR" -iname "*.nii" -type f -print0 | xargs -0 -I {} python outputs/parsed_guidelines_scripts/pancreas/v1.py -i {}    
