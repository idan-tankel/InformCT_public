# AbdominalCT_dataset
Analysis of handling of the CT_Abdomen dataset, 9000 cases

## This repo includes

- [x] Single datasample example and calculated fields information
- [x] A tool to extend synthetic fields generation
- [x] Text inference pipeline for CT abdominal reports

## Text Inference Pipeline

The `run_text_inference_over_all_reports.py` script processes CT abdominal reports to extract structured information using LLMs. The pipeline:

1. Loads a dataset of CT reports from a CSV file
2. Processes each report using a specified LLM (Azure OpenAI, MedGemma, etc.)
3. Generates structured JSON output according to a defined schema
4. Saves the processed results back to CSV


### Key Features

- **Flexible LLM Integration**: Compatible with various LLM providers (Azure OpenAI, MedGemma, etc.)
- **Customizable Prompts**: Use Jinja2 templates to create specialized prompting strategies tailored to your specific needs
- **Adaptable Schema**: Define your own output schema in YAML format to extract exactly the structured data you need
- **Batch Processing**: Efficiently process large collections of reports with support for parallel execution (that is partly integrated, future).
- **Dataset Splitting**: Built-in support for train/test/validation splits to facilitate model evaluation or other filtering strategies (based on hf.datasets.filter)

### How to run



#### Using the VS Code debug configuration:

 Use the "Python Debugger: Run text inference" launch configuration
 This configures the script to:
 - Load reports from [metadata.csv](http://_vscodecontentref_/1)
 - Use Azure OpenAI as the LLM
 - Apply a custom prompt template (exmaple_prompt.j2)
 - Structure output according to GEHC9K_schema_bottom_up.yaml
 - Process only training files from the specified split files

#### Using command line

```bash
python run_text_inference_over_all_reports.py \
  --csv-path files/metadata/metadata.csv \
  --model-name azure \
  --prompt-file ./exmaple_prompt.j2 \
  --schema-file files/GEHC9K_schema_bottom_up.yaml \
  --id-column nii_file \
  --files-list files/splits/filenames/training_filenames.txt \
  --split train \
  --train-file files/splits/patient_ids/training_ids.txt \
  --test-file files/splits/patient_ids/testing_ids.txt \
  --validation-file files/splits/patient_ids/validation_ids.txt

```



  ## Data Analysis Tools

  The repository now includes several analysis scripts to help understand the distribution and characteristics of findings in the dataset:

  ### Statistics and Visualization

  **`nontrivial_findings.py`**: Analyzes the percentage of non-trivial findings by anatomy across all reports. A "non-trivial finding" is defined as any extracted finding that is not null/empty/"normal", indicating the presence of actual medical observations rather than normal or absent findings. Generates a bar chart showing which anatomical regions have the highest incidence of significant findings.

  - **`nontrivial_findings.py`**: Analyzes the percentage of non-trivial findings by anatomy across all reports. Generates a bar chart showing which anatomical regions have the highest incidence of significant findings.

  - **`statistics_if.py`**: Creates detailed heatmaps showing the distribution of incidental findings by body region and anatomy. Provides both count-based analysis and visual representation of finding patterns across different imaging protocols.

  ### Data Cleaning

  - **`clean_findings_extraction_data.py`**: Cleans extracted findings data by removing common false positive phrases like "normal", "doesn't appear", etc. Helps improve data quality by filtering out non-meaningful findings.

  ### Ground Truth Generation

  - **`generate_ground_truth.ps1`**: PowerShell script for batch processing multiple iterations of the text inference pipeline. Useful for generating consistent ground truth datasets across different runs with identical parameters.

  These tools complement the main text inference pipeline by providing insights into data quality, finding distributions, and facilitating reproducible analysis workflows.


  ### Generated Visualizations

  The analysis scripts generate several visualization outputs saved in the `plots/` directory:

  - **`IF_heatmap.png`**: Heatmap visualization showing the distribution of incidental findings across different body regions and anatomical structures
  - **`NonTrivial_findings_density.png`**: Bar chart displaying the percentage of non-trivial findings by anatomical region across the entire dataset
  - **`NonTrivial_findings_density_test_set.png`**: Bar chart showing the percentage of non-trivial findings by anatomical region specifically for the test set, allowing comparison with overall dataset patterns

