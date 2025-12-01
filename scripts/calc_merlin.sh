#!/bin/bash


#ORGANS=("liver")
#ORGANS=("renal")
ORGANS=("pancreas")

LABEL_PATH="assets/decision_paths_labels_20_02_25"
GT_DIR="assets/synthetic_ground_truth_validated_pydantic_24_02_25"
MERLIN_OUTPUT_DIR="outputs/merlin_baseline_24_02_25"

# Increase the maximum number of open file descriptors
ulimit -n 2048

# env
export PYTHONPATH="."


# Create the output directory if it doesn't exist
mkdir -p $MERLIN_OUTPUT_DIR

# Run Merlin Baseline for each organ
for ORGAN in "${ORGANS[@]}"; do
  FILENAMES="ABDOMENGE_c2c_validated_out_of_${ORGAN}_scan"
  FILE_PATH="files/filenames/ABDOMENGE/$FILENAMES.txt"

  # check if $MERLIN_OUTPUT_DIR/${ORGAN}/${FILENAMES}_${ORGAN}.json does not exists
  if [ ! -f $MERLIN_OUTPUT_DIR/${ORGAN}/${FILENAMES}_${ORGAN}.json ]; then
    echo "Running Merlin Baseline for $ORGAN..."
    python tools/merlin_baseline.py \
      --nii_file $FILE_PATH \
      --patient_info $GT_DIR/${ORGAN}/${ORGAN}_{}.json \
      --prompts_path $LABEL_PATH/${ORGAN}.txt \
      --output_folder $MERLIN_OUTPUT_DIR/${ORGAN}
  fi

  # Get statistics for the GE-ANEURYSM dataset
  echo "Getting statistics for $ORGAN..."
  python tools/get_stats.py \
    --results $MERLIN_OUTPUT_DIR/${ORGAN}/${FILENAMES}_${ORGAN}.json \
    --gt_csv $GT_DIR/${ORGAN}/${ORGAN}.csv
done