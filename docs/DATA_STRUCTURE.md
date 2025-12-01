# Data Structure and Organization

This document describes the expected data structure and organization for using InformCT.

## Directory Structure

```
InformCT/
├── data/                       # Your data directory (not included in repo)
│   ├── scans/                  # CT scan files
│   │   └── *.nii.gz            # NIfTI format CT scans
│   ├── reports/                # Radiology reports
│   │   └── reports.csv         # CSV with report texts
│   └── metadata/               # Additional metadata
│       └── metadata.csv        # Patient info, scan parameters, etc.
├── files/                      # Configuration and schemas
│   ├── prompts/                # Prompt templates
│   ├── schemas/                # Output schemas
│   └── filenames/              # Data splits
├── outputs/                    # Generated outputs
│   ├── annotations/            # Structured annotations
│   ├── segmentations/          # Segmentation masks
│   └── predictions/            # Model predictions
├── assets/                     # Generated programs and resources
│   ├── generated_programs/     # Auto-generated analysis code
│   ├── parsed_guidelines/      # Parsed clinical guidelines
│   └── decision_paths/         # Decision tree paths
└── samples/                    # Example data
    └── guidelines/             # Sample clinical guidelines
```

## Data Formats

### CT Scans

- **Format**: NIfTI (`.nii` or `.nii.gz`)
- **Orientation**: Axial preferred
- **Spacing**: Variable (handled by preprocessing)
- **Phases**: Arterial, portal venous, delayed, or non-contrast

**Example naming**:
```
patient_001_arterial.nii.gz
patient_001_portal_venous.nii.gz
```

### Reports CSV

The reports CSV file should contain at minimum:

| Column | Type | Description | Required |
|--------|------|-------------|----------|
| `report` | string | Full text of radiology report | Yes |
| `nii_file` | string | Path to corresponding CT scan | Yes |
| `patient_id` | string | Unique patient identifier | Recommended |
| `scan_date` | date | Date of the scan | Recommended |
| `scan_type` | string | Scan protocol/phase | Recommended |

**Example**:
```csv
report,nii_file,patient_id,scan_date,scan_type
"CT abdomen shows...",data/scans/patient_001.nii.gz,P001,2024-01-15,ARTERIAL
```

### Metadata CSV

Additional patient and scan information:

| Column | Type | Description |
|--------|------|-------------|
| `patient_id` | string | Unique patient identifier |
| `age` | int | Patient age in years |
| `gender` | string | Patient gender |
| `protocol` | string | Imaging protocol (LIVER, PANCREAS, etc.) |
| `slice_thickness` | float | Slice thickness in mm |
| `contrast_phase` | string | Contrast enhancement phase |

## File Splits

Organize your data splits in `files/filenames/`:

```
files/filenames/
├── ORGAN_NAME/
│   ├── train.txt          # Training set file paths
│   ├── val.txt            # Validation set file paths
│   └── test.txt           # Test set file paths
```

Each `.txt` file contains one file path per line:
```
data/scans/patient_001.nii.gz
data/scans/patient_002.nii.gz
```

## Output Formats

### Annotations JSON

Structured annotations for each report:

```json
{
  "path_nii": "data/scans/patient_001.nii.gz",
  "decision_tree_path_gt": "lesion > 2cm -> solid -> biopsy",
  "final_recommendation_gt": "biopsy",
  "NormalizedPatientAgeYears": 55,
  "patient_lesion_size_gt": "[2.5]",
  "report": "Full report text..."
}
```

### Predictions JSON

Model predictions:

```json
{
  "path_nii": "data/scans/patient_001.nii.gz",
  "decision_path_pred": "lesion > 2cm -> solid -> biopsy",
  "final_recommendation_pred": "biopsy",
  "lesion_size_pred": 2.3685803869,
  "segmentation_path": "outputs/segmentations/patient_001_seg.nii.gz",
  "confidence": 0.95
}
```

## Getting Started with Your Data

1. **Organize your CT scans** in NIfTI format in `data/scans/`
2. **Create a reports CSV** with the required columns
3. **Create file splits** for train/val/test in `files/filenames/`
4. **Configure schemas** in `files/schemas/` based on your use case
5. **Run the pipeline** following the README instructions

## Privacy and Security

⚠️ **Important**: 
- Never commit actual patient data to the repository
- Remove or anonymize all Protected Health Information (PHI)
- Use the `.gitignore` file to exclude data directories
- Follow your institution's IRB and data handling protocols

## Example Datasets

For testing and development, you can use publicly available datasets:
- [Medical Segmentation Decathlon](http://medicaldecathlon.com/)
- [TCIA Collections](https://www.cancerimagingarchive.net/)
- [Grand Challenge](https://grand-challenge.org/) datasets

Make sure to comply with each dataset's license and usage terms.
