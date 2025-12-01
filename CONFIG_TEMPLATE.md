# Configuration Template for InformCT

This file provides a template for setting up your API keys and configuration.
Copy this file to create your own configuration.

## API Keys Setup

### Option 1: Environment Variables (Recommended)

Set the following environment variables:

```bash
export AZURE_OPENAI_API_KEY="your-api-key-here"
export AZURE_OPENAI_ENDPOINT="your-endpoint-here"
export AZURE_OPENAI_DEPLOYMENT_MODEL="gpt-4"
export AZURE_OPENAI_API_VERSION="2023-05-15"
```

### Option 2: Configuration File

Create a file `keys/azure_keys.py` with the following structure:

```python
# Azure OpenAI Configuration
APIM_KEY = "your-apim-key-here"
APP_CLIENT_ID = "your-client-id-here"
APP_CLIENT_SECRET = "your-client-secret-here"
IDAM_TOKEN_URL = "your-token-url-here"
LLM_APP_AUDIENCE = "your-audience-here"
OPENAI_AZURE_API_VERSION = "2023-05-15"
OPENAI_DEPLOYMENT_MODEL = "gpt-4"
OPENAI_ENDPOINT = "https://your-endpoint.openai.azure.com/"
```

**Important:** Never commit this file to version control. The `keys/` directory is already in `.gitignore`.

## Model Configuration

### TotalSegmentator
- Install: `pip install TotalSegmentator`
- Documentation: https://github.com/wasserth/TotalSegmentator

### MERLIN
- Follow installation instructions in `third_party/README.md`
- Repository: https://github.com/louisblankemeier/merlin

### nnU-Net
- Install: `pip install nnunet`
- Documentation: https://github.com/MIC-DKFZ/nnUNet

## Data Setup

Place your medical imaging data in the following structure:

```
data/
├── scans/
│   └── *.nii or *.nii.gz files
├── reports/
│   └── reports.csv
└── metadata/
    └── metadata.csv
```

Update file paths in your scripts accordingly.
