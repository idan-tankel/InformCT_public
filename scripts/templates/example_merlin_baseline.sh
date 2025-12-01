#!/bin/bash
# Example script for running MERLIN baseline evaluation
# Copy this file and modify the paths for your dataset

# Define organs to process
ORGANS=("liver" "pancreas" "renal")

# Configuration paths - UPDATE THESE FOR YOUR SETUP
LABEL_PATH="assets/decision_paths_labels"
GT_DIR="assets/synthetic_ground_truth"
MERLIN_OUTPUT_DIR="outputs/merlin_baseline"

# Increase the maximum number of open file descriptors
ulimit -n 2048

# Set Python path
export PYTHONPATH="."

# Create the output directory if it doesn't exist
mkdir -p $MERLIN_OUTPUT_DIR

# Process each organ
for ORGAN in "${ORGANS[@]}"; do
  echo "Processing $ORGAN..."
  
  # Update these paths to point to your data
  FILENAMES_FILE="files/filenames/${ORGAN}/test.txt"
  DECISION_PATHS="${LABEL_PATH}/${ORGAN}.txt"
  GROUND_TRUTH="${GT_DIR}/${ORGAN}.csv"
  OUTPUT_DIR="${MERLIN_OUTPUT_DIR}/${ORGAN}"
  
  # Run MERLIN baseline
  python tools/merlin_baseline.py \
    --input-filenames "$FILENAMES_FILE" \
    --decision-paths "$DECISION_PATHS" \
    --output "$OUTPUT_DIR"
    
  echo "Completed $ORGAN"
done

echo "All organs processed successfully!"
