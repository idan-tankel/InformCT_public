---
layout: default
title: Examples
---

# Examples

This page provides practical examples of using InformCT tools for various tasks.

## Table of Contents

- [Tools Overview](#tools-overview)
- [Parsing Medical Guidelines](#parsing-medical-guidelines)
- [Generating Executable Code](#generating-executable-code)
- [Ground Truth Generation](#ground-truth-generation)
- [Running Predictions](#running-predictions)
- [Analysis and Evaluation](#analysis-and-evaluation)
- [FAISS Indexing](#faiss-indexing)

---

## Tools Overview

The `tools/` folder contains utilities for the InformCT pipeline. These tools support the code generation framework that uses the core folder APIs.

### Key Tools

- **`parse_guidelines.py`** - Extracts decision trees from medical guideline PDFs
- **`orchestration_agent.py`** - Generates organ-specific executable code using LLM agents
- **`get_stats.py`** - Calculates accuracy metrics and performance statistics
- **`results_analysis_postprocess_with_gt.py`** - Analyzes predictions against ground truth
- **`encode_everything_by_faiss.py`** - Creates FAISS indexes for efficient image retrieval
- **`search_faiss_info.py`** - Searches and retrieves information from FAISS indexes
- **`generate_baseline_paths.py`** - Creates baseline decision paths from guidelines
- **`synthesize_ground_truth.py`** - Generates ground truth labels using LLMs

---

## Parsing Medical Guidelines

### Extract Decision Trees from PDF

Use `parse_guidelines.py` to extract structured decision trees from medical guideline documents:

```bash
python tools/parse_guidelines.py \
  --input-pdf samples/guidelines/Liver_lesions.pdf \
  --output-file assets/parsed_guidelines/liver/decision_tree.txt \
  --organ liver
```

**What it does:**
- Extracts full text from PDF documents
- Uses multimodal LLM to generate decision tree structure
- Extracts information from figures and diagrams
- Validates and refines the decision tree
- Outputs structured text for downstream processing

**Key Arguments:**
- `--input-pdf`: Path to the medical guideline PDF
- `--output-file`: Where to save the parsed decision tree
- `--organ`: Target organ (liver, pancreas, kidney, etc.)

---

## Generating Executable Code

### Create Organ-Specific Programs

Use `orchestration_agent.py` to generate executable Python programs from decision trees:

```bash
python tools/orchestration_agent.py \
  --input-pdf samples/guidelines/Pancreas_guidelines.pdf \
  --organ-name pancreas \
  --parsed-decision-tree-file assets/parsed_guidelines/pancreas/final_pipeline.txt \
  --parsed-code-output pancreas_v1.py \
  --prompts-folder files/prompts/code_gen_0128/ \
  --decision-paths assets/decision_paths_labels_10_02_25/pancreas.txt
```

**What it does:**
- Takes parsed decision trees and guideline PDFs
- Uses LLM planner-executor framework to generate code
- Creates executable programs that implement decision logic
- Generates code using the core API from `core/` folder
- Outputs ready-to-run Python programs

**Key Arguments:**
- `--input-pdf`: Original guideline PDF
- `--organ-name`: Target organ for code generation
- `--parsed-decision-tree-file`: Input decision tree (from parse_guidelines.py)
- `--parsed-code-output`: Output Python file name
- `--prompts-folder`: Directory with code generation templates
- `--decision-paths`: File with organ-specific decision path labels

**Generated Code Structure:**
The output program will use APIs from the `core/` folder for:
- Organ segmentation (TotalSegmentator)
- Lesion size calculation
- Image feature extraction (MERLIN VLM)
- Decision path traversal
- Recommendation generation

---

## Ground Truth Generation

### Generate Labels from Reports

Use the AbdominalCT_dataset tools to create ground truth labels:

```bash
python third_party/AbdominalCT_dataset/run_text_inference_over_all_reports.py \
  --csv-path path/to/reports.csv \
  --model-name azure \
  --prompt-file third_party/AbdominalCT_dataset/files/prompts/example_prompt.j2 \
  --schema-file third_party/AbdominalCT_dataset/files/schemas/schema.yaml \
  --id-column nii_file \
  --files-list third_party/AbdominalCT_dataset/files/splits/filenames/training_filenames.txt \
  --split train
```

**What it does:**
- Processes radiology reports from CSV files
- Runs structured LLM pipeline with Pydantic validation
- Extracts decision paths, lesion sizes, and recommendations
- Writes structured outputs for each report

### Create Baseline Decision Paths

Use `generate_baseline_paths.py` to create baseline paths from guidelines:

```bash
python tools/generate_baseline_paths.py \
  --guideline-file assets/parsed_guidelines/liver/decision_tree.txt \
  --output-file assets/decision_paths_labels/liver.txt
```

---

## Running Predictions

### Execute Generated Programs

Once you have generated organ-specific code, run predictions:

```bash
# Example: Running generated pancreas code
python assets/generated_programs/pancreas_v6.py \
  --input-files files/filenames/test_files.txt \
  --output-dir outputs/pancreas_predictions/
```

### Batch Processing

Process multiple scans using generated programs:

```bash
# Create a file list
find /path/to/scans -name "*.nii.gz" > filenames.txt

# Run predictions
python assets/generated_programs/liver_v20.py \
  --input-files filenames.txt \
  --output-dir outputs/liver/
```

**Output Format:**
Each prediction generates a JSON file with:
- `decision_path_pred`: Predicted decision tree path
- `final_recommendation_pred`: Clinical recommendation
- `lesion_size_pred`: Calculated lesion size
- `segmentation_path`: Path to segmentation file
- `report`: Original report text (if available)

---

## Analysis and Evaluation

### Calculate Accuracy Metrics

Use `get_stats.py` to evaluate predictions:

```bash
python tools/get_stats.py \
  --results outputs/pancreas_predictions/output.json \
  --gt_csv files/filenames/PANCREAS/filenames_gt.csv
```

**What it does:**
- Loads predictions and ground truth
- Performs inner join on file paths
- Calculates per-path and per-leaf accuracy
- Computes weighted F1 score
- Outputs matched rows and summary metrics

**Output Files:**
- `<basename>_stats.csv`: Matched predictions and ground truth
- `<basename>_metrics.json`: Accuracy, F1, class distribution

### Advanced Analysis with Ground Truth

Use `results_analysis_postprocess_with_gt.py` for detailed analysis:

```bash
python tools/results_analysis_postprocess_with_gt.py \
  --predictions outputs/predictions.json \
  --ground-truth-csv data/ground_truth.csv \
  --metadata third_party/AbdominalCT_dataset/files/metadata/metadata.csv \
  --output-dir analysis_results/ \
  --output-prefix pancreas_analysis
```

**What it does:**
- Joins predictions, ground truth, and metadata
- Generates confusion matrix heatmap
- Outputs merged data as CSV and JSON
- Provides detailed per-case analysis

**Output Files:**
- `<prefix>_merged.csv`: Complete merged dataset
- `<prefix>_merged.json`: JSON format
- `<prefix>_confusion_matrix.png`: Visualization

---

## FAISS Indexing

### Create FAISS Index for Image Retrieval

Use `encode_everything_by_faiss.py` to index CT scans:

```bash
python tools/encode_everything_by_faiss.py \
  --scan-dir /path/to/scans \
  --index-output faiss_indexes/ct_scans.index \
  --model merlin
```

**What it does:**
- Encodes entire dataset through MERLIN image encoder
- Saves embeddings in FAISS index for efficient retrieval
- Enables fast similarity search during inference
- Reduces runtime by pre-computing image embeddings

### Search FAISS Index

Use `search_faiss_info.py` to query the index:

```bash
python tools/search_faiss_info.py \
  --index-file faiss_indexes/ct_scans.index \
  --query-image path/to/query_scan.nii \
  --top-k 10
```

**What it does:**
- Searches for similar images in the index
- Returns top-k most similar scans
- Useful for finding similar cases or validating predictions

---

## Complete Pipeline Example

### End-to-End Workflow

Here's a complete example for processing liver lesions:

```bash
# Step 1: Parse guidelines
python tools/parse_guidelines.py \
  --input-pdf samples/guidelines/Liver_lesions.pdf \
  --output-file assets/parsed_guidelines/liver/decision_tree.txt \
  --organ liver

# Step 2: Generate baseline paths
python tools/generate_baseline_paths.py \
  --guideline-file assets/parsed_guidelines/liver/decision_tree.txt \
  --output-file assets/decision_paths_labels/liver.txt

# Step 3: Generate executable code
python tools/orchestration_agent.py \
  --input-pdf samples/guidelines/Liver_lesions.pdf \
  --organ-name liver \
  --parsed-decision-tree-file assets/parsed_guidelines/liver/decision_tree.txt \
  --parsed-code-output liver_v1.py \
  --prompts-folder files/prompts/code_gen_0128/ \
  --decision-paths assets/decision_paths_labels/liver.txt

# Step 4: Create FAISS index (optional, for efficiency)
python tools/encode_everything_by_faiss.py \
  --scan-dir /path/to/liver_scans \
  --index-output faiss_indexes/liver.index

# Step 5: Run predictions
python assets/generated_programs/liver_v1.py \
  --input-files files/filenames/test_files.txt \
  --output-dir outputs/liver/

# Step 6: Evaluate results
python tools/get_stats.py \
  --results outputs/liver/output.json \
  --gt_csv files/filenames/LIVER/filenames_gt.csv
```

---

## Additional Tools

### Ground Truth Verification

Verify ground truth labels:

```bash
python tools/ground_truth_verification.py \
  --ground-truth data/ground_truth.csv \
  --reports data/reports.csv
```

### Categorize by Outcome

Categorize cases by clinical outcome:

```bash
python tools/categorize_ground_truth_by_outcome.py \
  --input data/ground_truth.csv \
  --output categorized_outcomes.csv
```

---

For more information about the core API used by these tools, see the [Core API Documentation](core_api.html).

[Back to Documentation](README.md) | [Back to Home](index.md)
