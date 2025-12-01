---
layout: default
title: Documentation
---

# InformCT Documentation

Welcome to the InformCT documentation! This page provides links to all available documentation resources.

## Getting Started

- [Home](index.md) - Project overview and quick start guide
- [Installation Guide](https://github.com/idan-tankel/InformCT#quickstart-for-installation-and-dependencies) - Detailed installation instructions
- [Examples](examples.md) - Practical code examples and usage patterns
- [FAQ](faq.md) - Frequently asked questions

## Technical Documentation

### Core Components

- [Core API Documentation](core_api.md) - API reference for the core modules
- [IFS Annotations Schema](IFS_ANNOTATIONS.md) - Schema for incidental findings annotations
- [Metadata Documentation](METADATA.md) - Data fields and metadata specifications

### Pipeline Stages

1. **Stage I: Data to Meaningful Labels**
   - Extract structured information from radiology reports
   - Generate decision path labels using LLM-based agents
   - Create ground truth annotations

2. **Stage II: Program Generation**
   - Parse medical guidelines from PDFs
   - Extract decision trees using multimodal LLMs
   - Generate executable programs

3. **Stage III: Execution & Prediction**
   - Process CT scans through generated programs
   - Leverage vision-language models for imaging features
   - Generate clinical recommendations

## User Guides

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

### Configuration

The system uses YAML-based configuration for schemas and decision trees. See the `files/schemas/` directory for examples.

### Tools and Scripts

- `tools/parse_guidelines.py` - Parse medical guidelines
- `tools/orchestration_agent.py` - Generate organ-specific code
- `tools/get_stats.py` - Calculate accuracy measures
- `tools/results_analysis_postprocess_with_gt.py` - Generate analysis reports

## Research & Publications

- **Paper**: [Link to paper] *(to be added)*
- **Citation**: See [CITATION.cff](https://github.com/idan-tankel/InformCT/blob/main/CITATION.cff)

## Contributing

- [Contributing Guidelines](https://github.com/idan-tankel/InformCT/blob/main/CONTRIBUTING.md)
- [Code of Conduct](https://github.com/idan-tankel/InformCT/blob/main/CODE_OF_CONDUCT.md)

## Support

If you encounter issues or have questions:
- [GitHub Issues](https://github.com/idan-tankel/InformCT/issues)
- [GitHub Discussions](https://github.com/idan-tankel/InformCT/discussions)

---

[Back to Home](index.md)
