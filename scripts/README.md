# Scripts Directory

This directory contains utility scripts for running various InformCT pipeline components.

## ⚠️ Important Notice

The shell scripts in the root of this directory (`*.sh`) contain **internal paths and are provided as examples only**. They will not work directly in your environment.

## Using the Scripts

### Step 1: Copy Template Scripts

Copy the template scripts from the `templates/` subdirectory:

```bash
cp scripts/templates/example_merlin_baseline.sh scripts/my_merlin_baseline.sh
cp scripts/templates/example_parse_guidelines.sh scripts/my_parse_guidelines.sh
cp scripts/templates/example_synthesize_gt.sh scripts/my_synthesize_gt.sh
```

### Step 2: Customize for Your Data

Edit the copied scripts and update the paths to match your data structure:

```bash
# Example: Edit paths in your custom script
nano scripts/my_merlin_baseline.sh

# Update these variables:
LABEL_PATH="path/to/your/decision_paths_labels"
GT_DIR="path/to/your/synthetic_ground_truth"
MERLIN_OUTPUT_DIR="path/to/your/outputs"
```

### Step 3: Make Scripts Executable

```bash
chmod +x scripts/my_*.sh
```

### Step 4: Run Your Custom Scripts

```bash
./scripts/my_merlin_baseline.sh
```

## Available Templates

### example_merlin_baseline.sh
Runs MERLIN baseline evaluation on multiple organs. Useful for benchmarking.

### example_parse_guidelines.sh
Parses medical guideline PDFs into structured decision trees.

### example_synthesize_gt.sh
Runs text inference over all reports to generate structured ground truth annotations. This is the recommended approach for processing batches of radiology reports.

## Best Practices

1. **Never commit scripts with real data paths** - Use the `.gitignore` to exclude your custom scripts
2. **Use relative paths** when possible
3. **Document any custom modifications** in comments
4. **Test on small datasets first** before running on full data

## Adding Custom Scripts

If you create useful scripts, consider:
1. Generalizing them with configurable parameters
2. Removing any sensitive paths
3. Contributing them as templates to the project

## See Also

- [DATA_STRUCTURE.md](../docs/DATA_STRUCTURE.md) - Data organization guidelines
- [CONFIG_TEMPLATE.md](../CONFIG_TEMPLATE.md) - API configuration
- [README.md](../README.md) - Main project documentation
