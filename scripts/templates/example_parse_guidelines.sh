#!/bin/bash
# Example script for generating all programs from guidelines
# Copy this file and modify the paths for your setup

export PYTHONPATH="."

# Define guideline PDF files and output paths
# UPDATE THESE PATHS FOR YOUR GUIDELINES
GUIDELINES_DIR="samples/guidelines"
OUTPUT_DIR="outputs/parsed_guidelines"

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Parse each guideline
echo "Parsing Adrenal masses guideline..."
python tools/parse_guidelines.py \
  --pdf "$GUIDELINES_DIR/adrenal_guideline.pdf" \
  --output "$OUTPUT_DIR/adrenal/parsed_tree.txt"

echo "Parsing Liver lesions guideline..."
python tools/parse_guidelines.py \
  --pdf "$GUIDELINES_DIR/liver_guideline.pdf" \
  --output "$OUTPUT_DIR/liver/parsed_tree.txt"

echo "Parsing Pancreatic cysts guideline..."
python tools/parse_guidelines.py \
  --pdf "$GUIDELINES_DIR/pancreas_guideline.pdf" \
  --output "$OUTPUT_DIR/pancreas/parsed_tree.txt"

# Add more guidelines as needed

echo "All guidelines parsed successfully!"
echo "Parsed trees saved to: $OUTPUT_DIR"
