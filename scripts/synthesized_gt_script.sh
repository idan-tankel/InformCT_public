#!/bin/bash

ORGANS=("adnexal_cystic" "gallbladder" "liver" "lung" "pancreas" "bowel" "renal_mass" "splenic" "vascular")
ORGANS=("lung")

#BASE_PATH="assets/baseline_paths"
BASE_PATH="assets/decision_paths_labels_10_02_25"
FILANEMS="files/filenames/ANEURYSM/ANEURYSM_full.txt"
OUTPUT_DIR="assets/synthetic_ground_truth_10_02_25"

for ORGAN in "${ORGANS[@]}"; do
  echo "Processing $ORGAN..."
  python tools/synthesize_ground_truth.py \
    --filenames $FILANEMS \
    --prompt $PROMPT_FOR_GT \
    --decision-paths $BASE_PATH/${ORGAN}.txt \
    --reports $REPORTS \
    --output $OUTPUT_DIR/synthesized_ground_truth_${ORGAN}.csv \
    --organ $ORGAN
done
