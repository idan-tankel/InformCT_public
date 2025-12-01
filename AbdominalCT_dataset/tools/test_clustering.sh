#!/bin/bash

# Test script for cluster_up_labels.py utility
# This script demonstrates how to use the clustering utility

echo "Testing cluster_up_labels.py utility..."

# Set the paths
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROMPT_FILE="${SCRIPT_DIR}/../files/prompts/clustering.j2"
CONFIG_FILE="${SCRIPT_DIR}/example_clustering_config.yaml"
OUTPUT_FILE="${SCRIPT_DIR}/test_output.txt"

# Check if required files exist
if [[ ! -f "$PROMPT_FILE" ]]; then
    echo "Error: Prompt file not found at $PROMPT_FILE"
    exit 1
fi

if [[ ! -f "$CONFIG_FILE" ]]; then
    echo "Error: Config file not found at $CONFIG_FILE"
    exit 1
fi

echo "Using prompt file: $PROMPT_FILE"
echo "Using config file: $CONFIG_FILE"
echo "Output will be saved to: $OUTPUT_FILE"
echo ""

# Test with liver organ
echo "Testing with liver findings..."
python "${SCRIPT_DIR}/cluster_up_labels.py" \
    --prompt-file "$PROMPT_FILE" \
    --config-file "$CONFIG_FILE" \
    --organ liver \
    --model-name medgemma \
    --output-file "$OUTPUT_FILE"

echo ""
echo "Test completed. Check $OUTPUT_FILE for results."

# Show first few lines of output if file exists
if [[ -f "$OUTPUT_FILE" ]]; then
    echo ""
    echo "First 20 lines of output:"
    head -20 "$OUTPUT_FILE"
fi
