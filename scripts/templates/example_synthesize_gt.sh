#!/bin/bash
# Example script for running text inference over all reports
# This generates structured ground truth annotations from radiology reports
# Copy this file and modify the paths for your setup

export PYTHONPATH="."

# Configuration - UPDATE THESE PATHS FOR YOUR SETUP
CSV_PATH="data/reports/reports.csv"
MODEL_NAME="azure"  # or "openai", "anthropic", etc.
PROMPT_FILE="files/prompts/example_prompt.j2"
SCHEMA_FILE="files/schemas/schema.yaml"
ID_COLUMN="nii_file"
FILES_LIST="files/filenames/your_dataset/training_filenames.txt"
SPLIT="train"  # or "val", "test"
OUTPUT_DIR="outputs/annotations"

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Run the text inference pipeline
# This processes all reports in the CSV and generates structured annotations
python third_party/AbdominalCT_dataset/run_text_inference_over_all_reports.py \
  --csv-path "$CSV_PATH" \
  --model-name "$MODEL_NAME" \
  --prompt-file "$PROMPT_FILE" \
  --schema-file "$SCHEMA_FILE" \
  --id-column "$ID_COLUMN" \
  --files-list "$FILES_LIST" \
  --split "$SPLIT" \
  --output-dir "$OUTPUT_DIR"

echo "Text inference completed. Structured annotations saved to: $OUTPUT_DIR"
