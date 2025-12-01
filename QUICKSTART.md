# Quick Start Guide

This guide will help you get InformCT up and running quickly.

## Prerequisites

- Python 3.8 or higher
- Git
- Basic understanding of medical imaging and CT scans
- Access to Azure OpenAI API (or compatible LLM service)

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/idan-tankel/InformCT.git
cd InformCT
git submodule update --init --recursive
```

### 2. Create Virtual Environment (Recommended)

```bash
# Using conda
conda create -n informct python=3.10
conda activate informct

# OR using venv
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Install Additional Components

#### TotalSegmentator (Required for segmentation)
```bash
pip install TotalSegmentator
```

#### nnU-Net (Optional, for advanced segmentation)
```bash
pip install nnunetv2
```

#### MERLIN (Optional, for vision-language features)
See [third_party/README.md](third_party/README.md) for detailed installation instructions.

#### Mayavi (Optional, for 3D visualization)
```bash
pip install mayavi
```

**Note:** Some dependencies like MERLIN require special setup. Check the documentation for detailed instructions.

### 5. Configure API Access

Copy the configuration template and set up your API keys:

```bash
# Option 1: Using environment variables (recommended)
export AZURE_OPENAI_API_KEY="your-api-key-here"
export AZURE_OPENAI_ENDPOINT="your-endpoint-here"
export AZURE_OPENAI_DEPLOYMENT_MODEL="gpt-4"

# Option 2: Create a keys module
mkdir -p keys
# Create keys/azure_keys.py following CONFIG_TEMPLATE.md
```

See [CONFIG_TEMPLATE.md](CONFIG_TEMPLATE.md) for detailed configuration options.

## Quick Test

### Test Your Installation

```bash
# Test basic imports
python -c "import nibabel; import torch; import transformers; print('✓ Basic dependencies OK')"

# Test LLM connection (requires API key configured)
python tools/test_llm_langchain.py
```

### Run a Simple Example

```bash
# Parse a medical guideline (if you have a PDF)
python tools/parse_guidelines.py \
  --pdf samples/guidelines/your_guideline.pdf \
  --output outputs/parsed_guidelines/test/

# Generate decision paths
python tools/generate_baseline_paths.py \
  --input-guidelines outputs/parsed_guidelines/test/parsed_tree.txt \
  --output outputs/decision_paths/test_paths.txt
```

## Working with Your Data

### 1. Organize Your Data

Follow the structure described in [docs/DATA_STRUCTURE.md](docs/DATA_STRUCTURE.md):

```
data/
├── scans/          # Your CT scans in .nii or .nii.gz format
├── reports/        # CSV file with radiology reports
└── metadata/       # Additional patient/scan metadata
```

### 2. Create Data Splits

```bash
# Create a file listing your CT scan paths
ls data/scans/*.nii.gz > files/filenames/my_dataset/all_files.txt
```

### 3. Run the Pipeline

#### Stage 1: Generate Annotations from Reports

```bash
python tools/synthesize_ground_truth.py \
  --filenames files/filenames/my_dataset/all_files.txt \
  --reports data/reports/reports.csv \
  --decision-paths assets/decision_paths/liver.txt \
  --organ liver \
  --output outputs/annotations/my_dataset_liver.csv
```

#### Stage 2: Generate Analysis Programs

```bash
python tools/orchestration_agent.py \
  --input-pdf samples/guidelines/liver_guideline.pdf \
  --organ-name liver \
  --parsed-decision-tree-file assets/parsed_guidelines/liver/final_pipeline.txt \
  --parsed-code-output outputs/generated_programs/liver_program.py
```

#### Stage 3: Run Analysis on Scans

```bash
python outputs/generated_programs/liver_program.py \
  --input data/scans/patient_001.nii.gz \
  --output outputs/predictions/patient_001/
```

## Next Steps

- Review the [full documentation](README.md) for detailed pipeline information
- Explore the [example scripts](scripts/templates/) for common workflows
- Check out the [core API documentation](docs/core_api.md) for advanced usage
- Read about [metadata and annotations](docs/IFS_ANNOTATIONS.md)

## Troubleshooting

### Common Issues

**"Module keys.azure_keys not found"**
- Solution: Configure environment variables as described in CONFIG_TEMPLATE.md

**"CUDA out of memory"**
- Solution: Reduce batch size or use CPU-only mode for testing

**"Failed to load NIfTI file"**
- Solution: Ensure your CT scans are in valid NIfTI format (.nii or .nii.gz)

**API rate limiting errors**
- Solution: The code includes retry mechanisms, but you may need to adjust rate limits in your Azure configuration

### Getting Help

- Check [docs/](docs/) for detailed documentation
- Review [scripts/templates/](scripts/templates/) for working examples
- Open an issue on GitHub with:
  - Error message
  - Steps to reproduce
  - Your environment (OS, Python version, etc.)

## Development Setup

If you want to contribute or modify the code:

```bash
# Install development dependencies
pip install -e ".[dev]"

# Run tests (if available)
pytest tests/

# Format code
black .

# Lint code
flake8 .
```

## What's Next?

1. **Customize for your use case**: Modify schemas and prompts in `files/`
2. **Add new organs**: Extend the framework to analyze different anatomical regions
3. **Integrate custom models**: Add your own segmentation or classification models
4. **Benchmark performance**: Use the evaluation tools to assess accuracy

Happy analyzing! 🔬
