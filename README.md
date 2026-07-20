# InformCT: Integrating LLMs and VLMs for Incidental Findings Management in Abdomen CT

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![arXiv](https://img.shields.io/badge/arXiv-2512.14732-b31b1b.svg)](https://arxiv.org/abs/2512.14732)
[![PaperTalk](https://img.shields.io/badge/PaperTalk-brightgreen?style=plastic&logo=target)](https://papertalk.org/papertalks/37786)

This is the official implementation of InformCT framework for identifying and managing incidental findings using agantic pipeline. The examplified downstream task is to enhance the accuracy and efficiency of detecting incidental findings in medical images. For additional details refer the arXiv paper link above 


## Updates June 2026

Added documentation changes to complete details already in the paper. The code is going thorugh improvements and documentation updates to make it more accesible and deployable. For any further support you may open here an issue/discussion or contact the correspondig author directly [via Email](mailto:itankel@outlook.com)

## Table of Contents

- [QuickStart](#quickstart-for-installation-and-dependencies)
- [Pipeline Overview](#pipeline)
- [Stage 1: Data to Meaningful Labels](#stage-1-data-to-meaningful-labels)
- [Stage 2: Generate Program](#stage-ii---generate-program-using-the-planner-executor-framework)
- [Stage 3: Executor Framework](#stage-iii---executor-framework-arguments)
- [Contributing](#contributing)
- [License](#license)


## QuickStart for installation and dependencies


### Cloning and installation

To get started with the project, follow these steps:

1. Clone the repository:

```bash
  #!/bin/bash
  git clone https://github.com/idan-tankel/InformCT_public.git
  cd InformCT_public
  # that is mainly for totalsegmentator and nnunet submodules
  # and for the INFORMCT dataset (custom submodule) 
  git submodule update --init --recursive
```

2. Create a conda virtual environment (optional but recommended):

  ```bash
  conda create -n ifs python=3.10
  conda activate ifs
  ```

3. Install the required dependencies:

   ```bash
   pip install -r requirements.txt
   ```

   **Note:** If you're running scripts from the tools directory, the package structure is set up to support imports from `core`, `utils`, and other local modules. The scripts use `sys.path.insert(0, ".")` to ensure proper import resolution.

4. Download the necessary models and datasets, which include
    - **TotalSegmentator** - Install via: `pip install TotalSegmentator`
    - **nnU-Net v2** (optional) - Install via: `pip install nnunetv2`
    - **MERLIN** vision language model - See [Third_party README](third_party/README.md) for setup



### Third-party Dependencies

For MERLIN installation and setup, please refer to the [Third_party README](third_party/README.md), which contains detailed instructions for:

- MERLIN model installation
- Required dependencies
- Configuration steps
- Troubleshooting common issues

- [`AbdominalCT_dataset`](third_party/AbdominalCT_dataset): Tools and scripts for processing abdominal CT datasets, including an LLM-based text inference pipeline, schema-driven structured outputs, and analysis utilities for incidental findings statistics.




## Pipeline



The InformCT pipeline consists of several interconnected stages designed to process medical imaging data and generate clinical recommendations:

![InformCT Pipeline](figures/pipeline_overview.png)



First, we extracted the full text from the PDF documents using tools like PyMuPDF or pdfplumber. The full text was passed to a multimodal LLM for generating a first draft decision tree. Afterwards, a MultiModal model extracted information from the paper figures to enrich the decision tree with important visual information. Afterwards, the generated decision tree was automatically reviewed and refined to ensure accuracy and completeness. Finally, a manual review was conducted to validate the decision tree against the original guidelines.



## Stage 1: Data to meaningful labels



### Generating Decision Path Labels

To label each CT report according to a specific decision tree path, we need to identify descriptions within the reports that correspond to the chosen clinical guidelines and decision paths (refer to Section 3.1 in the paper). To achieve this, we first generate a comprehensive list of all possible decision paths derived from the parsed decision tree. We then utilize a language model (AZURE platform, GPT-4o) to match each report with the most suitable decision path.

The output of this process should generate for each report a final recommendation (e.g., 'to do biopsy'), and the decision path that led to this recommendation (e.g., 'lesion > 2cm -> solid -> biopsy').

Technically, the implementation contains a langchain-based agent that receives the report and generates a structured output containing a recommendation, the decision path, and other relevant information and factors that led to the decision  (i.e., if the exact lesion size is mentioned in the report, lesion imaging features, classification etc.).

For instance, here is a ground truth entry for a report about a pancreatic cyst:

```jsonc
{
  "decision_tree_path_gt": "pancreas -> cystic lesion -> 1.5-2.5 cm -> MPD communication established by imaging -> Reimage q6mo x 4, then q1y x 2 then q2y x 3",
  "final_recommendation_gt":"Reimage q6mo x 4, then q1y x 2 then q2y x 3",
  "NormalizedPatientAgeYears":51.0,
  // The age of the patient in years, from background information mentioned in the report or dataset.
}
```

This part is _automatically parsed and generated_ and extracted by the LLM. For that, a structured output pipeline is implemented, where you can insert your own scheme, depending on your own guidelines, specifications, and use cases. The output scheme is enforced and validated using Pydantic models to ensure 100% compliance with the expected format and enable the pipeline flow.


The output scheme now supports

- Simple properties [strings, ints]
- Closed form properties (with allowed values)
- Nested objects (subproperties, e.g. `lesion.size`)
- Optional properties [required or not]
- Flexible number of instances of properties (e.g. multiple values for `lesion`, `risk_factors` etc.)

We had noticed that running this model once with flexible properties is far more efficient and reliable than running multiple passes for each lesion detected separately. 


For a detailed example of the output scheme configuration, see [schema_example.yaml](files/schemas/schema_example.yaml).


As we said earlier, you can configure your OWN custom scan, with supported flags (e.g. `required`, `type`, `default`, `properties`, `allow_multiple`, `allowed_values` etc.) and the Pydantic model that would be built under the hood would enforce the expected output format. Further, if a syntax error is created by the LLM, the agent would get that feedback and regenerate the output until it syntaxically and semantically correct.



For that we assume to have a CSV file which contains at least two columns:
- `report`: The actual radiology report text
- `nii_file`: The path to the corresponding CT scan in NIfTI format.

Note that in some cases, there are multiple scans matching the same report. The ground truth is generated for each report once, not for each NIfTI series.



### Using Your Own Dataset

#### Preparing Your Data

The pipeline expects CT scan data in NIfTI format along with corresponding radiology reports. Your dataset should be organized as follows:

1. **CT Scans**: NIfTI files (`.nii` or `.nii.gz`)
2. **Reports**: CSV file with at least two columns:
   - `report`: The actual radiology report text
   - `nii_file`: The path to the corresponding CT scan in NIfTI format

#### Running Text Inference

To process radiology reports and generate structured outputs:

```bash
python tools/text_inference.py \
  --csv-path path/to/your_reports.csv \
  --model-name azure \
  --prompt-file files/prompts/example_prompt.j2 \
  --schema-file files/schemas/schema_example.yaml \
  --id-column nii_file \
  --output-dir outputs/annotations/
```

For a complete list of all metadata fields and their descriptions, see the [metadata schema documentation](docs/METADATA.md).

#### Annotation Labels

The [IFS annotations guide](docs/IFS_ANNOTATIONS.md) explains how metadata rows become lesion-level incidental findings labels, outlining the normalized schema and field definitions used by downstream evaluation.




## Stage II - Generate Program using the planner executor framework



### Parse document guidelines


This is the first step along the way, to parse the medical guidelines documents into a structured decision tree format.

First, we extracted the full text from the PDF documents using tools like PyMuPDF or pdfplumber. The full text was passed to a multimodal LLM for generating a first draft decision tree. Afterwards, a MultiModal model extracted information from the paper figures to enrich the decision tree with important visual information. Afterwards, the generated decision tree was automatically reviewed and refined to ensure accuracy and completeness. Finally, a manual review was conducted to validate the decision tree against the original guidelines.


Relevant files and scripts
- `tools/parse_guidelines.py`: Script to parse guidelines using LLMs.
- `files/prompts/pdf_parsing/langchain_prompt.txt`: Prompt template for guiding the LLM during parsing.

- `files/prompts/pdf_parsing/langchain_verification_prompt.txt`: Prompt for verifying and validating the extracted decision tree structure.
- `files/prompts/pdf_parsing/langchain_image_figure_prompt.txt`: Prompt for extracting and interpreting visual information from guideline figures.


To generate the program that would be used for incidental findings detection, classification and mitigation for a given organ, we use the planner-executor framework that knows the entire API available at `core` folder, and generate the program that would use the API to implement the decision tree logic.


### Running the planner agent


Based on prompts located in [code_gen](#file:files/prompts/code_gen_0128/)

#### Usage example

```commandline
python tools/orchestration_agent.py \
  --input-pdf samples/guidelines/Liver\ lesions\ PIIS154614401730889X.pdf \
  --organ-name liver \
  --parsed-decision-tree-file assets/parsed_guidelines/liver/final_pipeline.txt \
  --parsed-code-output liver_v1.py \
  --prompts-folder files/prompts/code_gen_0128/ \
  --decision-paths assets/decision_paths_labels_10_02_25/liver.txt
```


Key parameters explained:
- `--input-pdf`: PDF file with liver lesion guidelines
- `--organ-name`: Specifies target organ ("liver")
- `--parsed-decision-tree-file`: Input file containing parsed decision tree
- `--parsed-code-output`: Output Python file ("liver_v1.py")
- `--prompts-folder`: Directory with code generation templates
- `--decision-paths`: File containing liver-specific decision path labels

These parameters would be help to steer the orchestration agent to generate the organ-specific code.




## Stage III - Executor framework arguments

Executing the program on CT scans and generating predictions



### Predictions file format

A single entry in the jsonc predictions file represent a single example in our pipeline (a CT image of a given study)

```jsonc
{
  "path_nii":"niifile.nii",
  "decision_path_pred": "1.5-2.5 cm Incidental pancreatic cyst. MPD communication established by imaging; 2.0-2.5 cm cyst; Reimage q6mo x 4, then q1y x 2 then q2y x 3",
  // The path for the decision tree that was predicted by the model. In this example, pancreas.
  "final_recommendation_pred":"Reimage q6mo x 4, then q1y x 2 then q2y x 3",
  // The last node of the path i.e. the final recommendation
  // In this example, the final recommendation is to reimage the patient at specified intervals.
  "lesion_size_pred":2.3685803869,
  // The size of the lesion as predicted by the segmentation tool
  "segmentation_path":"pancreas/pancreas_174.nii.gz",
  // The path to the segmentation file for the scan, if present from previous executions
  "NormalizedPatientAgeYears":51.0,
  // The age of the patient in years, as was used by the prediction model.
  "report": "report string" // The actual report as a STR
}
```





### Calculating accuracy mesures

`tools/get_stats.py` is a lightweight, deprecated statistics helper that still ships with the repo for quick validation of matched prediction outputs against ground-truth CSVs. Expect a `DeprecationWarning` when you run it; the script is superseded by the main analysis flow but remains useful for ad-hoc checks.

- `--results/-r` accepts either a directory containing nested `output.json` files or a single JSON artifact; both paths are normalized into a flat table with `file_path`, `final_decision`, and `imaging_feature_type` fields.
- `--gt_csv/-g` points to the reference CSV (for example `files/filenames/ANEURYSM/filenames_gt.csv`); only rows sharing a `file_path` with the predictions survive the inner join.
- The script strips and normalizes decision paths, derives leaf labels via `parse_path`, and reports per-path and per-leaf accuracy alongside a weighted F1 (`sklearn.metrics.f1_score`).
- Matched rows land in `<basename>_stats.csv`, while summary metrics, class balance (`data_distribution`), and prediction bias counts (`bias`) are persisted in a companion JSON.
- Quick run example: `python tools/get_stats.py -r outputs/run_01/output.json -g files/filenames/ANEURYSM/filenames_gt.csv`.


`tools/results_analysis_postprocess_with_gt.py` joins predictions, ground truth, and metadata (plus optional segmentation indexes) into a single table, then renders a confusion matrix heatmap. Required flags are `--predictions`, `--ground-truth-csv`, and `--metadata`; supply `--segmentations-index` when a JSON map from `path_nii` to segmentation paths exists. The merged frame keeps the canonical columns (`decision_path_pred`, `decision_tree_path_gt`, `final_recommendation_pred`, lesion sizes, patient age, report text, and segmentation path when present) so you can audit every match. A confusion matrix PNG is emitted with generous font spacing for long guideline labels, and the raw merged data is written out as both CSV and JSON to the directory given via `--output-dir` (default `.`) using the provided `--output-prefix`.

### Evaluating VANILLA MERLIN for Incidental Findings
For detailed instructions on evaluating VANILLA MERLIN for incidental findings, refer to the [VANILLA_MERLIN_IF.md](#file:VANILLA_MERLIN_IF.md-context) file.


## Uncategorized comments

### Comments regarding merlin efficiency




In order to run merlin model more efficiently, 
since there were issues with batching the images together (we could only batch the texts)
We encoded the entire dataset through the image encoder of Merlin, and saved it in an index
Afterwards, during inference, we only need to encode the text inputs, and retrieve the image encoding for the exact image embeddings in the index.

you can do it also using numpy arrays [because there is no actual search during inference, only encoding] but we thought that indexing the entire dataset would be meaningful to locate and find trends

see also 

./tools/encode_everything_by_faiss.py
./tools/search_faiss_info.py




### Comments on filenames and splits



We don't have an actual dataclass or dataloader for the project.  The way we have handled this in the project is creating splits files (located in `files/filenames` folder) and then loading the nifti files from there using `nibabel` or similar python packages for the execution.

You may create some debug splits, add or remove files from the filenames folder for your own convenienve.

As mentioned above, for the execution phase and making the predictions only the nifti files themselves are required.


Note that each model (e.g. the segmentations submodule by the totalsegmentator, the Merlin model) have their own preprocessing steps and transforms, and further their own dataloaders. 

For future use, I would suggest to load the data using frameworks such as ImageFolder (with the correct transform on the images). could be from HF datasets, Torchvision, torch or any other frameworks you would find useful.



#### meaningful splits


Beside random splits and balancing, we have created splits based on some clinical criterions important to the problem. For instance:
- Scan phases (out of arterial, portal vein phase, delayed, non contrast). Could be important for matching the training set of the merlin model and subsegmentation modules in some cases
- Axial / coronal / segital scans. We used axial scans, since these are the frequent ones in totalsegmentator and merlin training sets
- Medical protocol being conducted. Different imaging protocols may be used:
  - ABDOMEN
  - BLADDER
  - COLON
  - INTESTINE
  - KIDNEY
  - LIVER
  - PANCREAS
  - SPLEEN
  - STOMACH

- Nontrivial findings presence. As most of the scans represent normal cases, it was important to test the pipeline on cases where there are actually a non trivial incidental findings.

- Segmentation and merlin accuracy based splits. was useful for ablation studies and testing the impact of segmentation and merlin accuracy on the final results.


#### Nontrivial findings


That is for a deeper analysis of the dataset and noise cleaning process of the labels that we have conducted. We define a non trivial finding as a finding which is actually there, not like a "liver:unchanged" tagging. 
This one tends to be tricky in the context of *reimaing*, since the radiologist would mention a lesion that was already there, "not new", and therefore it might not be considered as a finding.  

## Contributing

We welcome contributions from the community! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines on how to contribute to this project.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- TotalSegmentator for segmentation capabilities
- MERLIN for vision-language modeling
- nnU-Net for medical image segmentation

## Support

For questions, issues, or discussions:
- Open an issue on GitHub
- Check existing documentation in the `docs/` directory
- Review configuration templates in `CONFIG_TEMPLATE.md`

## Disclaimer

This software is provided for research purposes only. It is not intended for clinical use or medical decision-making. Always consult with qualified healthcare professionals for medical advice.


## Citation

If you use this code or methodology in your research, please cite our work:

```bibtex
@InProceedings{pmlr-v315-tankel26a,
  title = 	 {INFORM-CT: INtegrating LLMs and VLMs FOR Incidental Findings Management in Abdominal CT},
  author =       {Tankel, Idan and Mazor, Nir and Brada, Rafi and Lebedis, Christina and Ben-Yosef, Guy},
  booktitle = 	 {Proceedings of The 9th International Conference on Medical Imaging with Deep Learning},
  pages = 	 {2461--2473},
  year = 	 {2026},
  editor = 	 {Huo, Yuankai and Gao, Mingchen and Kuo, Chang-Fu and Jin, Yueming and Deng, Ruining},
  volume = 	 {315},
  series = 	 {Proceedings of Machine Learning Research},
  month = 	 {08--10 Jul},
  publisher =    {PMLR},
  pdf = 	 {https://raw.githubusercontent.com/mlresearch/v315/main/assets/tankel26a/tankel26a.pdf},
  url = 	 {https://proceedings.mlr.press/v315/tankel26a.html}
```
