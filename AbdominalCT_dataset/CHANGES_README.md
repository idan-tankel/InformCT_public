# Recent Changes and Enhancements

## Table of Contents
1. [Schema Loader Enhancements](#schema-loader-enhancements)
2. [Dynamic Model Creation with Filtering](#dynamic-model-creation-with-filtering)
3. [Validation Utilities](#validation-utilities)
4. [Dataset Splits](#dataset-splits)
5. [JMESPath Query System](#jmespath-query-system)
6. [Usage Examples](#usage-examples)


## Exmaples

### BUTD annotations

Generating up synthetic abnormalities annotation on a specific organ

```bash
python run_text_inference_over_all_reports.py \
    --csv-path files/metadata/latest_cleaned_v2.csv \
        # Main dataset CSV file containing CT scan metadata and reports. Not required for CTRATE
    --model-name azure \
        # LLM model to use for inference (medical-domain optimized Gemma,azure)
    --prompt-file files/prompts/BUTD.j2 \
        # Jinja2 template file for Bottom-Up Template-Driven prompting
    --schema-file files/schemas/V1/GEHC9K_schema_bottom_up_v1_without_colon.yaml \
        # Schema definition file (v1 of the dataset)
    --id-column nii_file \
        # Column name used as unique identifier for each scan
    --split test \
        # Dataset split to process (test/train/validation)
    --train-file files/splits/patient_ids/training_ids.txt \
        # File containing training set patient IDs
    --test-file files/splits/patient_ids/testing_ids.txt \
        # File containing test set patient IDs  
    --validation-file files/splits/patient_ids/validation_ids.txt \
        # File containing validation set patient IDs
    -m 10 \
        # Maximum number of samples to process (for testing/debugging)
    --output-path ./assets/butd/schema_clustered_v1_100_medgemma_liver.csv \
        # Output CSV file path for generated annotations
    --organs_to_consider liver \
        # Specific organ(s) to focus on during annotation generation
    --required-columns liver_findings
        # Required data columns that must be present in input CSV
```
```


## BUTD prompt engineering


### Bottom-Up Template-Driven (BUTD) Prompt Engineering

**🚀 NEW**: A sophisticated Jinja2-based prompt template system for generating structured annotations from radiology reports.

#### Key Features

1. **Template-Driven Architecture**
    - Jinja2 templating for dynamic prompt generation
    - Flexible organ selection through `organs_to_consider` parameter
    - Conditional inclusion of parsed findings when available
    - Schema will focus only on the required organ, including pydantic enforcemet as before

2. **Multi-Modal Input Support**
    ```jinja
    ORGANS TO ANALYZE:
    {{ organs_to_consider }}
    
    CT REPORT:
    {{ report }}
    
    {% if organ_based_findings %}
    PARSED FINDINGS (if available):
    {% for organ in organs_to_consider %}
    {{ organ }}_findings:
    {{ organ_based_findings.get(organ ~ '_findings', organ_based_findings) }}
    {% endfor %}
    {% endif %}
    ```

#### Template Usage

Example output structure:
```json
[{
     "organ": "renal",
     "finding": "renal_cysts",
     "present": true,
     "description": "The exact citation out of the findings"
}]
```

## Schema Loader Enhancements



### Dynamic Model Creation with Filtering

**🚀 NEW**: The most significant enhancement is the ability to create filtered Pydantic models from a single schema file, eliminating the need for multiple schema files. That is important to run with "only liver labels" or "only renal labels" and so on


#### New Functions for Dynamic Model Creation

1. **`load_output_model()` with JMESPath Filtering**
   ```python
   # Create liver-only model
   liver_model = load_output_model(
       "schema.yaml", 
       jmespath_query="schema.properties | keys(@)[? starts_with(@, 'liver_')]"
   )
   
   # Create model by complex query
   steatosis_model = load_output_model(
       "schema.yaml",
       jmespath_query="schema.properties | keys(@)[? contains(@, 'steatosis')]"
   )
   ```

2. **Convenience Functions**
   ```python
   # Specialized convenience functions
   liver_model = create_liver_model("schema.yaml")
   kidney_model = create_organ_model("schema.yaml", organ=["kidney"])
   cancer_model = create_cancer_model("schema.yaml")
   ```

3. **`filter_schema_before_model_creation()`**
   - Filters schema properties before Pydantic model creation
   - Supports JMESPath queries for complex filtering
   - Returns a new schema with only matching properties

#### Benefits

- **Single Source of Truth**: One comprehensive schema file for all models
- **Dynamic Specialization**: Create organ-specific or condition-specific models on demand
- **Maintainability**: No need to sync multiple schema files
- **Flexibility**: Use JMESPath for complex filtering patterns
- **Performance**: Only include relevant fields in models for specific use cases

### Traditional Filtering Functions

1. **Enhanced `load_output_schema_organs()`**
   - Added optional `filter_organ` parameter
   - Can now filter properties by specific organ
   ```python
   # Get all organ mappings
   all_organs = load_output_schema_organs("schema.yaml")
   
   # Get only liver properties
   liver_only = load_output_schema_organs("schema.yaml", filter_organ="liver")
   ```

2. **New `filter_schema_properties()`**
   - Flexible filtering by any property attribute
   - Supports multiple filter conditions (AND logic)
   ```python
   # Filter by organ
   liver_props = filter_schema_properties("schema.yaml", {"organ": "liver"})
   
   # Multiple filters
   liver_strings = filter_schema_properties("schema.yaml", {
       "organ": "liver", 
       "type": "string"
   })
   ```

3. **Convenience function `get_properties_by_organ()`**
   ```python
   kidney_props = get_properties_by_organ("schema.yaml", "kidney")
   ```

## Dataset Splits

### create_dataset_splits.py

Enhanced dataset splitting functionality with advanced features:

#### Key Features

1. **Stratified Splitting**
   - Maintains distribution across train/validation/test sets
   - Configurable split ratios

2. **Findings-based Filtering**
   - Minimum findings density thresholds
   - Schema-aware abnormality filtering

3. **Visualization**
   - Findings distribution histograms
   - Abnormality correlation matrices
   - Split distribution analysis

4. **Abnormality Integration**
   - Schema-based abnormality filtering
   - Minimum abnormality density control

#### Usage

```python
from create_dataset_splits import create_stratified_splits

# Create splits with filtering
df_with_splits = create_stratified_splits(
    df=grouped_df,
    test_size=0.10,
    val_size=0.15,
    min_findings_density=0.10,
    abnormality_file="files/abnormality_labels_fixed_organ_field.csv",
    min_abnormality_density=0.05,
    schema_file="files/schemas/GEHC9K_schema_bottom_up_v1.yaml" # To figure out based on abnormality name which organ it's associated with
)
```

## Usage Examples

### 1. Dynamic Model Creation (NEW)

```python
from schema_loader.load_output_schema import (
    create_liver_model, create_organ_model, create_cancer_model, 
    create_custom_model, load_output_model
)

# Create specialized models from single schema
liver_model = create_liver_model("schema.yaml")
kidney_model = create_organ_model("schema.yaml", organ="kidney") 
cancer_model = create_cancer_model("schema.yaml")

# Custom model with specific properties
targeted_model = create_custom_model(
    "schema.yaml",
    property_names=["liver_cancer", "pancreatic_cancer", "kidney_cyst"],
    model_name="TargetedFindingsModel"
)

# Using JMESPath for advanced filtering
steatosis_model = load_output_model(
    "schema.yaml",
    jmespath_query="schema.properties | keys(@)[? contains(@, 'steatosis')]",
    model_name="SteatosisModel"
)

# Create instances (all fields are optional in filtered models)
liver_instance = liver_model(
    liver_cancer=False,
    liver_steatosis=True
    # Other liver fields default to None
)

cancer_instance = cancer_model(
    pancreatic_cancer=False,
    liver_cancer=True,
    colorectal_cancer=False
)
```


