---
layout: default
title: InformCT - Integrating LLMs and VLMs for Incidental Findings Management
---

# InformCT
## Integrating LLMs and VLMs for Incidental Findings Management in Abdomen CT

<div style="text-align: center; margin: 30px 0;">
  <img src="https://raw.githubusercontent.com/idan-tankel/InformCT/main/figures/pipeline_overview.png" alt="InformCT Pipeline" style="max-width: 100%; height: auto;">
</div>

---

## Overview

InformCT is a research project that develops a system for identifying and managing incidental findings using Retrieval-Augmented Generation with Vision-Language Models (RAG-VLM). The goal is to enhance the accuracy and efficiency of detecting incidental findings in medical images.

### Key Features

- 🔍 **Automated Incidental Findings Detection** - Identifies findings from CT scans using state-of-the-art vision-language models
- 📊 **Decision Tree Generation** - Automatically parses medical guidelines into structured decision trees
- 🤖 **LLM-Based Labeling** - Generates ground truth labels using large language models
- 🎯 **Multi-Organ Support** - Handles various organs including liver, pancreas, kidney, and lung
- 📈 **Comprehensive Evaluation** - Includes tools for accuracy measurement and performance analysis

---

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/idan-tankel/InformCT.git
cd InformCT
git submodule update --init --recursive

# Create virtual environment
conda create -n ifs python=3.10
conda activate ifs

# Install dependencies
pip install -r requirements.txt
```

### Basic Usage

```python
# Example: Process a CT scan
from core import process_ct_scan

result = process_ct_scan(
    nii_file="path/to/scan.nii",
    organ="liver",
    decision_tree="path/to/guidelines.txt"
)

print(f"Recommendation: {result['final_recommendation_pred']}")
```

---

## Pipeline Architecture

The InformCT pipeline consists of three main stages:

### Stage 1: Data to Meaningful Labels
- Extract structured information from radiology reports
- Generate decision path labels using LLM-based agents
- Create ground truth annotations with validated schema

### Stage 2: Program Generation
- Parse medical guidelines from PDFs
- Extract decision trees using multimodal LLMs
- Generate executable programs using planner-executor framework

### Stage 3: Execution & Prediction
- Process CT scans through generated programs
- Leverage vision-language models (MERLIN) for imaging features
- Generate clinical recommendations with decision paths

---

## Documentation

- [Installation Guide](https://github.com/idan-tankel/InformCT#quickstart-for-installation-and-dependencies)
- [Examples & Tutorials](examples.html)
- [API Documentation](core_api.html)
- [IFS Annotations Schema](IFS_ANNOTATIONS.html)
- [Metadata Documentation](METADATA.html)

---

## Citation

If you use InformCT in your research, please cite our paper:

```bibtex
@article{informct2025,
  title={InformCT: Integrating LLMs and VLMs for Incidental Findings Management in Abdomen CT},
  author={Your Name and Others},
  journal={Journal Name},
  year={2025}
}
```

---

## Contributing

We welcome contributions! Please see our [Contributing Guidelines](https://github.com/idan-tankel/InformCT/blob/main/CONTRIBUTING.md) for details.

---

## License

This project is licensed under the MIT License - see the [LICENSE](https://github.com/idan-tankel/InformCT/blob/main/LICENSE) file for details.

---

## Contact

For questions or collaboration opportunities, please open an issue on [GitHub](https://github.com/idan-tankel/InformCT/issues).

---

<div style="text-align: center; margin-top: 50px; padding: 20px; background-color: #f5f5f5;">
  <p><strong>InformCT</strong> - Advancing Medical Imaging Analysis with AI</p>
  <p>
    <a href="https://github.com/idan-tankel/InformCT">GitHub</a> |
    <a href="https://github.com/idan-tankel/InformCT/blob/main/README.md">Documentation</a> |
    <a href="https://github.com/idan-tankel/InformCT/issues">Issues</a>
  </p>
</div>
