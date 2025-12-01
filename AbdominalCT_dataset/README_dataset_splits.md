# Dataset Splitting Script

This script (`create_dataset_splits.py`) creates stratified train/validation/test splits (75%:15%:10%) for medical imaging datasets based on:
1. **BodyRegion field** - ensures balanced representation across body regions
2. **Finding density** - the proportion of non-NA findings in the `*_findings` columns

## Key Features

- **Group Preservation**: Records with the same `Report`, `PatientID`, and `AccessionNumber` are kept in the same split
- **Stratified Splitting**: Maintains distribution of body regions and finding densities across splits
- **Flexible Configuration**: Customizable split ratios and random seeds
- **Robust Error Handling**: Falls back to random splitting if stratification fails

## Usage

### Command Line Interface

```bash
# Basic usage with default splits (75%/15%/10%)
python create_dataset_splits.py your_dataset.csv

# Custom split ratios
python create_dataset_splits.py your_dataset.csv --test_size 0.2 --val_size 0.15

# Specify output file
python create_dataset_splits.py your_dataset.csv -o dataset_with_splits.csv

# Set random seed for reproducibility
python create_dataset_splits.py your_dataset.csv --random_state 123
```

### Python API

```python
from create_dataset_splits import create_stratified_splits
import pandas as pd

# Load your dataset
df = pd.read_csv('your_dataset.csv')

# Create splits
df_with_splits = create_stratified_splits(
    df, 
    test_size=0.10, 
    val_size=0.15, 
    random_state=42
)

# Save results
df_with_splits.to_csv('output_with_splits.csv', index=False)
```

## Required Dataset Format

Your CSV must contain these columns:
- `Report` - Report identifier
- `PatientID` - Patient identifier  
- `AccessionNumber` - Accession number
- `BodyRegion` - Body region (used for stratification)
- `*_findings` columns - Any columns ending with `_findings` (used for density calculation)

Example columns from your dataset:
```
AccessionNumber, PatientID, Report, BodyRegion, 
adrenal_gland_left_findings, adrenal_gland_right_findings, 
bladder_findings, bones_findings, colon_findings, ...
```

## Output

The script adds a `split` column with values:
- `train` - Training set (~75%)
- `validation` - Validation set (~15%)  
- `test` - Test set (~10%)

## Stratification Strategy

1. **Finding Density Calculation**: For each record, calculates the proportion of non-NA values in `*_findings` columns
2. **Density Binning**: Groups records into 5 density bins (very_low, low, medium, high, very_high)
3. **Stratification Key**: Combines `BodyRegion` + `density_bin` for balanced splitting
4. **Group Preservation**: Records with same `Report`+`PatientID`+`AccessionNumber` use the modal stratification key

## Example Usage

Run the example script to test with synthetic data:

```bash
python example_usage.py
```

This creates sample files:
- `sample_dataset.csv` - Synthetic dataset for testing
- `sample_dataset_with_splits.csv` - Results with splits assigned

## Verification

The script performs several checks:
- ✅ Ensures all groups stay within single splits
- ✅ Reports split distribution by records and groups
- ✅ Shows stratification key distribution
- ⚠️ Warns if any groups are split across multiple sets

## Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `test_size` | 0.10 | Fraction of data for test set |
| `val_size` | 0.15 | Fraction of data for validation set |
| `random_state` | 42 | Random seed for reproducibility |

## Error Handling

- **Missing Columns**: Script validates required columns exist
- **Stratification Failure**: Falls back to random splitting if stratified split fails
- **Group Validation**: Checks that groups aren't split across multiple sets

## Dependencies

```bash
pip install pandas scikit-learn numpy
```
