# Cluster Up Labels Utility

This utility uses the clustering prompt template to process medical findings and generate clustered labels using a Large Language Model.

## Usage

```bash
python cluster_up_labels.py --prompt-file <prompt_file> --config-file <config_file> --organ <organ_name> [options]
```

### Required Arguments

- `--prompt-file`: Path to the Jinja2 prompt template file (e.g., `../files/prompts/clustering.j2`)
- `--config-file`: Path to the configuration file containing findings and parameters
- `--organ`: Name of the organ to process (must exist in the config file)

### Optional Arguments

- `--model-name`: Name of the LLM model to use (default: "medgemma")
- `--output-file`: Optional output file to save the response

## Configuration File Formats

### YAML Format (Recommended)

```yaml
findings:
  liver:
    - "hepatic steatosis"
    - "liver fatty infiltration"
    - "fatty liver disease"
  pancreas:
    - "pancreatic cyst"
    - "pancreatic pseudocyst"
    - "pancreatic mass"
    
# Additional template variables
max_categories: 10
merge_threshold: 0.8
```

### INI-like Format

```ini
# Liver findings (comma-separated)
liver_findings=hepatic steatosis,liver fatty infiltration,fatty liver disease

# Pancreas findings (comma-separated)  
pancreas_findings=pancreatic cyst,pancreatic pseudocyst,pancreatic mass

# Additional parameters
max_categories=10
merge_threshold=0.8
```

### JSON Format

```json
{
  "findings": {
    "liver": ["hepatic steatosis", "liver fatty infiltration", "fatty liver disease"],
    "pancreas": ["pancreatic cyst", "pancreatic pseudocyst", "pancreatic mass"]
  },
  "max_categories": 10,
  "merge_threshold": 0.8
}
```

## Examples

### Process liver findings with YAML config

```bash
python cluster_up_labels.py \
  --prompt-file ../files/prompts/clustering.j2 \
  --config-file example_clustering_config.yaml \
  --organ liver \
  --output-file liver_clusters.txt
```

### Process pancreas findings with INI config

```bash
python cluster_up_labels.py \
  --prompt-file ../files/prompts/clustering.j2 \
  --config-file example_clustering_config.ini \
  --organ pancreas \
  --model-name medgemma
```

### Using Azure OpenAI model

```bash
python cluster_up_labels.py \
  --prompt-file ../files/prompts/clustering.j2 \
  --config-file example_clustering_config.yaml \
  --organ kidney \
  --model-name azure \
  --output-file kidney_clusters.yaml
```

## Output

The utility will:

1. Load the specified LLM model
2. Read the configuration file and extract findings for the specified organ
3. Render the Jinja2 prompt template with the organ and findings data
4. Send the prompt to the LLM
5. Display the response and optionally save it to a file

The response should contain clustered labels in YAML format as specified in the clustering prompt template.

## Dependencies

The utility depends on the existing project structure:
- `models/` - For loading LLM models
- `utils/load_prompt.py` - For prompt template handling
- Standard libraries: `argparse`, `yaml`, `json`, `os`, `sys`, `pathlib`

## Model Support

The utility supports the same models as the main inference script:
- `medgemma` - Google's MedGemma model
- `azure` - Azure OpenAI
- `local` - Local OpenAI-compatible server

Make sure the required model dependencies are installed and configured.
