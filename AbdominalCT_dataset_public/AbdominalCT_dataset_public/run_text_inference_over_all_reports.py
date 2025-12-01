import argparse
import os
from datasets import load_dataset, Dataset
from models import load_llm
from schema_loader.load_output_schema import load_output_model
from schema_loader.load_output_schema import create_organ_model
from langchain.prompts import PromptTemplate
from langchain.output_parsers import PydanticOutputParser
from langchain.output_parsers import RetryWithErrorOutputParser

import json
import re
import ast
import pandas as pd
from utils.dataest_expansion import expand_dataset, recursive_expand
from utils.load_prompt import load_prompt
from utils.load_files import load_files_from_list
from schema_loader.load_output_schema import schema_with_allowed_values
import warnings

RETRY_OUTPUT_PYDANTIC_ERROR = """Prompt:
{prompt}
Completion:
{completion}

Above, the Completion did not satisfy the constraints given in the Prompt.
Probably a Pydantic validation error for some of the findings. Consider removing the problematic findings.
Details: {error}
Please try again:"""

# THE VARIABLES ARE SET WITHIN THE RETRYOUTPUTPARSER LOOP
# the prompt is the original prompt
# the completion object is the LLM output.to_string
# the error is just the Error caused the OutputParserException (it's description)

# in our pipeline, this error is generally raised by the validator function of the schemas, which is set to be parsing Error and not validation error on purpose


def retry_until_parsed(original_prompt, llm_output, output_parser, retry_parser: RetryWithErrorOutputParser):
    """Function to parse the LLM output"""
    try:
        parsed_output = output_parser.invoke(llm_output)
        gen_dict = parsed_output.model_dump()
        return gen_dict
    except Exception as e:
        print(f"Failed to parse output: {e}")
        # Try to parse with the retry parser instead
        
        print("Attempting to parse with retry parser...")
        if hasattr(llm_output,"content"):
            parsed_output = retry_parser.parse_with_prompt(llm_output.content, original_prompt)
        elif isinstance(llm_output, str):
            parsed_output = retry_parser.parse_with_prompt(llm_output, original_prompt)
        if parsed_output:
            gen_dict = parsed_output.model_dump()
            return gen_dict
        else:
            print(f"Raw output: {llm_output}")
            warnings.warn("Failed to parse LLM output even with retry parser. This may indicate a fundamental issue with the model output format or schema validation.", UserWarning)
            return None

def generate_response(example, prompt_template, langchain_based_llm, output_parser, retry_parser, schema_class=None, template_vars=None):
    """
    Generate and parse LLM response for a given example.

    This function also extracts 'organ_based_findings' from the example dictionary,
    which includes all key-value pairs where the key ends with '_findings'.
    """
    # Format the prompt with the report
    organ_based_findings = {k :v for k,v in example.items() if k.endswith("_findings")}
    
    # Prepare template variables
    template_context = {
        "example": example,
        "report": example["report"], 
        "organ_based_findings": organ_based_findings
    }
    
    # Add custom template variables if provided
    if template_vars:
        template_context.update(template_vars)
    
    full_prompt = prompt_template.format(**template_context)
    full_prompt_value = prompt_template.format_prompt(**template_context)
    # Print the prompt before usage for debugging
    print("="*50)
    print("PROMPT BEING SENT TO LLM:")
    print("="*50)
    print(full_prompt)
    print("="*50)
    try:
        # Check if the model supports response_format or structured output
        if hasattr(langchain_based_llm, "with_structured_output"):
            try:
                # For models that support structured output with Pydantic
                structured_llm = langchain_based_llm.with_structured_output(schema=schema_class)
                result = structured_llm.invoke(full_prompt)
                
                # Check if result is already a Pydantic object
                if hasattr(result, 'model_dump'):
                    # Direct structured output - already parsed
                    example["parsed_response"] = result.model_dump()
                    example["response"] = json.dumps(result.model_dump())
                    return example
                else:
                    # Fall back to parsing the response
                    response = result.content if hasattr(result, "content") else str(result)
                    
            except Exception as e:
                # Fall back to standard invocation if structured output fails
                print(f"Structured output failed: {e}, falling back to standard invoke")
                result = langchain_based_llm.invoke(full_prompt)
                response = result.content if hasattr(result, "content") else str(result)
                
        elif hasattr(langchain_based_llm, 'client') and hasattr(langchain_based_llm.client, 'chat'):
            # For OpenAI and compatible models that support response_format
            result = langchain_based_llm.invoke(full_prompt, response_format={"type": "json_object"})
            response = result.content if hasattr(result, "content") else str(result)
        else:
            # Fallback for models that don't support structured formats
            result = langchain_based_llm.invoke(full_prompt)
            response = result.content if hasattr(result, "content") else str(result)
        
        # Parse the response output using the parsers
        parsed_data = retry_until_parsed(full_prompt_value, result, output_parser, retry_parser)
        if parsed_data:
            example["parsed_response"] = parsed_data
            example["response"] = response  # Keep the original response text too
        else:
            example["parsed_response"] = None
            example["response"] = response
            
    except Exception as e:
        # Handle any errors that might occur during inference
        print(f"Error processing report: {e}")
        example["parsed_response"] = None
        example["response"] = f"Error generating response: {str(e)}"
    
    return example

def create_dataset_splits(full_dataset, id_column, train_file, test_file, validation_file):
    """Create and return train/test/validation dataset splits"""
    train_files = load_files_from_list(train_file) if train_file else []
    test_files = load_files_from_list(test_file) if test_file else []
    validation_files = load_files_from_list(validation_file) if validation_file else []
    
    print(f"Loaded file lists: {len(train_files)} training, {len(test_files)} testing, {len(validation_files)} validation")
    
    dataset_splits = {}
    
    # Filter dataset for each split
    if train_files:
        dataset_splits["train"] = full_dataset.filter(lambda x: x[id_column] in train_files)
        print(f"Created train split with {len(dataset_splits['train'])} examples")
    
    if test_files:
        dataset_splits["test"] = full_dataset.filter(lambda x: x[id_column] in test_files)
        print(f"Created test split with {len(dataset_splits['test'])} examples")
    
    if validation_files:
        dataset_splits["validation"] = full_dataset.filter(lambda x: x[id_column] in validation_files)
        print(f"Created validation split with {len(dataset_splits['validation'])} examples")
    
    return dataset_splits

def main():
    """Main function to run the text inference"""
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Run text inference on CT report dataset")
    parser.add_argument("--csv-path", type=str, 
                        default="/shared-data6/Abdominal_CT/Datasets/CT_ABDOMEN/metadata/09_06_35/with_parsed_reports_and_split_version_09_06.csv",
                        help="Path to the CSV file containing the dataset")
    parser.add_argument("--output-path", type=str,
                        default="/shared-data6/Abdominal_CT/Datasets/CT_ABDOMEN/metadata/with_summaries_version.csv",
                        help="Path to save the output CSV file")
    parser.add_argument("--model-name", type=str, default="medgemma",
                        help="Name of the LLM model to use")
    parser.add_argument("--prompt-file", type=str, default="example_prompt.j2",
                        help="Path to the prompt template file")
    parser.add_argument("--schema-file", type=str, default="files/schema.yaml",
                        help="Path to the schema file")
    parser.add_argument("--id-column", type=str, default="nii_file",
                        help="Name of the column containing file identifiers")
    parser.add_argument("--files-list", type=str, default=None, required=False,
                        help="Path to a file containing list of files to process")
    parser.add_argument("--split", type=str, choices=["train", "test", "validation", "all"],
                        help="Dataset split to use for inference",default="all")
    parser.add_argument("--create-splits", action="store_true",
                        help="Create train/test/validation splits")
    parser.add_argument("--train-file", type=str, default=None, required=False, help="Path to file with train set filenames")
    parser.add_argument("--test-file", type=str, default=None, required=False, help="Path to file with test set filenames")
    parser.add_argument("--validation-file", type=str, default=None, required=False, help="Path to file with validation set filenames")
    parser.add_argument("-m", "--max-items", type=int, default=20,
                        help="Maximum number of items to process (default: 20)")
    parser.add_argument("--required-columns", type=str, nargs='+', default=["report"],
                        help="List of columns that must be present and not empty for processing")
    parser.add_argument("--organs-to-consider", type=str, nargs='+', default=None,
                        help="List of organs to consider for processing")
    parser.add_argument("--dataset-name", type=str, default="GE", choices=["GE", "CTRATE"],
                        help="Dataset name: 'CTRATE' for HuggingFace dataset, 'GE' to load from CSV")
    
    # Parse known arguments and capture unknown ones for template variables
    args, unknown_args = parser.parse_known_args()
    
    # Parse template variables from unknown arguments
    # Parse template variables from unknown arguments
    template_vars = {}
    for i in range(0, len(unknown_args), 2):
        if i + 1 < len(unknown_args):
            key = unknown_args[i].lstrip('-')
            value = unknown_args[i + 1]
            template_vars[key] = value
    
    # Print help information about template variables
    if template_vars:
        print("Using template variables:")
        for var_name, var_value in template_vars.items():
            print(f"  {var_name}: {var_value} (type: {type(var_value).__name__})")
    else:
        print("Template variable usage: @{var_name: var_value}")
    
    # Load HF dataset
    if args.dataset_name == "GE":
        full_dataset = load_dataset("csv", data_files=args.csv_path)["train"]
    else:
        full_dataset = load_dataset("ibrahimhamamci/CT-RATE",'reports')["validation"]

    # Convert all column names to lowercase
    def snake_case_converter(name):
        # Insert underscore before uppercase letters that are not at the start
        s1 = re.sub('(.)([A-Z][a-z]+)', r'\1_\2', name)
        # Handle sequences of uppercase letters
        return re.sub('([a-z0-9])([A-Z])', r'\1_\2', s1).lower()

    full_dataset = full_dataset.rename_columns({col: snake_case_converter(col) for col in full_dataset.column_names})
    
    # Print available columns to debug
    print(f"Available columns: {full_dataset.column_names}")
    
    # Use the correct column name for the file identifier
    id_column = args.id_column.lower()
    if id_column not in full_dataset.column_names:
        alternative_columns = ['filename', 'file', 'id']
        for col in alternative_columns:
            if col in full_dataset.column_names:
                id_column = col
                print(f"Column '{args.id_column}' not found, using '{id_column}' instead")
                break
        else:
            raise ValueError(f"Could not find ID column. Available columns: {full_dataset.column_names}")

    assert len(full_dataset) == len(full_dataset.unique(column=id_column)), f"The id column {id_column} is not unique! Change the --id-column argument or the data"

    # Handle dataset splitting
    dataset_splits = create_dataset_splits(
        full_dataset, 
        id_column, 
        args.train_file, 
        args.test_file, 
        args.validation_file
    )
    
    # Save the splits to disk for future use
    os.makedirs("dataset_splits", exist_ok=True)
    for split_name, split_dataset in dataset_splits.items():
        split_dataset.save_to_disk(f"dataset_splits/{split_name}")
    
    # Use the specified split for inference
    if args.split and args.split != "all":
        if args.split in dataset_splits:
            hf_dataset = dataset_splits[args.split]
            print(f"Using {args.split} split for Textual inference with {len(hf_dataset)} examples")
        else:
            raise ValueError(f"Split '{args.split}' not found in created splits")
    else:
        # Use all data
        hf_dataset = full_dataset
        print(f"Using full dataset for inference with {len(hf_dataset)} examples")
    if args.files_list and os.path.exists(args.files_list):
        files = load_files_from_list(args.files_list)
        hf_dataset = hf_dataset.filter(lambda x: x[id_column] in files)
        print(f"Filtered dataset to {len(hf_dataset)} examples from file list")
    else:
        print(f"No filenames filtering {len(hf_dataset)} examples")
    
    # Store the original dataset for later merging
    original_dataset = hf_dataset
    
    # Create unique dataset based on report and findings columns
    print(f"Original dataset size: {len(hf_dataset)}")
    
    # Convert to pandas for easier duplicate handling
    pandas_df = hf_dataset.to_pandas()
    
    # Identify findings columns (columns ending with '_findings')
    findings_columns = [col for col in pandas_df.columns if col.endswith('_findings')]
    print(f"Found findings columns: {findings_columns}")
    
    # Create deduplication columns: report + all findings columns
    dedup_columns = ['report'] + findings_columns
    available_dedup_columns = [col for col in dedup_columns if col in pandas_df.columns]
    print(f"Using columns for deduplication: {available_dedup_columns}")
    
    # Keep track of original indices before deduplication
    pandas_df['original_index'] = range(len(pandas_df))
    
    # Drop duplicates based on report and findings, keeping the first occurrence
    unique_pandas_df = pandas_df.drop_duplicates(subset=available_dedup_columns, keep='first').reset_index(drop=True)
    print(f"Unique dataset size after deduplication: {len(unique_pandas_df)} (removed {len(pandas_df) - len(unique_pandas_df)} duplicates)")

    # Filter out rows with missing required columns before processing
    if args.required_columns:
        cols = set(args.required_columns)
        original_len = len(unique_pandas_df)
        assert cols.issubset(unique_pandas_df.columns), f"Required columns {args.required_columns} not found in dataset columns {unique_pandas_df.columns}"
        unique_pandas_df = unique_pandas_df.dropna(subset=args.required_columns)
        print(f"Removed {original_len - len(unique_pandas_df)} rows with missing required values. New unique dataset size: {len(unique_pandas_df)}")

    # Convert back to HuggingFace dataset
    unique_dataset = Dataset.from_pandas(unique_pandas_df)
    
    # Load the language model
    langchain_based_llm = load_llm(args.model_name)
    
    # Load prompt template
    # Determine which organ to filter for based on template variables or default to liver
    organ_filter = args.organs_to_consider if args.organs_to_consider else None
    
    # Use the simpler create_organ_model function instead of complex JMESPath queries
    
    
    try:
        schema_class = create_organ_model(args.schema_file, organs=organ_filter)
    except Exception as e:
        print(f"Warning: Could not create organ-specific model for '{organ_filter}': {e}")
        print("Falling back to full schema model")
        schema_class = load_output_model(args.schema_file)
    
    # Import the schema_with_allowed_values function
    from schema_loader.load_output_schema import schema_with_allowed_values
    prompt_template = load_prompt(args.prompt_file, schema_with_allowed_values(schema_class))
    
    # Create output parsers
    NAIVE_RETRY_WITH_ERROR_PROMPT = PromptTemplate.from_template(
    RETRY_OUTPUT_PYDANTIC_ERROR)
    output_parser = PydanticOutputParser(pydantic_object=schema_class)
    retry_parser = RetryWithErrorOutputParser.from_llm(parser=output_parser, llm=langchain_based_llm,prompt=NAIVE_RETRY_WITH_ERROR_PROMPT,max_retries=10)

    # Define a named function for proper hashing
    # when running map the example should be without any additional arguemnts.
    # patch
    template_vars["organs_to_consider"] = args.organs_to_consider
    
    def process_example(example):
        return generate_response(example, prompt_template, langchain_based_llm, output_parser, retry_parser, schema_class=schema_class, template_vars=template_vars)
        
    # Limit unique dataset size if specified
    MAX_PROCESSED_ITEMS = args.max_items
    if MAX_PROCESSED_ITEMS > 0 and MAX_PROCESSED_ITEMS < len(unique_dataset):
        # Use a random subset instead of just the first N items
        unique_dataset = unique_dataset.select(range(MAX_PROCESSED_ITEMS))
        print(f"Limited unique dataset to {MAX_PROCESSED_ITEMS} examples for processing")
    
    # Apply the function to all unique examples in the dataset with progress bar
    print(f"Processing {len(unique_dataset)} unique reports...")
    processed_unique_dataset = unique_dataset.map(
        process_example,
        desc="Processing unique reports", 
        with_indices=False,
        batched=False
    )
    
    # Convert processed results to pandas for merging
    processed_df = processed_unique_dataset.to_pandas()
    
    # Merge results back to original dataset
    print("Merging processed results back to original dataset...")
    
    # Create merge columns for joining
    merge_df = processed_df[available_dedup_columns + ['parsed_response', 'response']].copy()
    
    # Merge back to original pandas dataframe
    merged_df = pandas_df.merge(
        merge_df,
        on=available_dedup_columns,
        how='left',
        suffixes=('_original', '')
    )
    
    # Use processed results where available
    # Drop temporary columns
    cols_to_drop = [col for col in merged_df.columns if col.endswith('_original')]
    merged_df = merged_df.drop(columns=cols_to_drop + ['original_index'])
    
    # Convert back to HuggingFace dataset
    summarized_dataset = Dataset.from_pandas(merged_df)
    
    print(f"Successfully merged results. Final dataset size: {len(summarized_dataset)}")
    print(f"Processed {len(processed_unique_dataset)} unique reports and applied to {len(summarized_dataset)} total examples")
    
    # Start with the dataset and drill down features from parsed_response
    # Save a copy of the dataset before expansion
    pre_expansion_path = args.output_path.replace('.csv', '_pre_expansion.csv')
    summarized_dataset.to_csv(pre_expansion_path)
    print(f"Pre-expansion dataset saved to {pre_expansion_path}")
    
    current_dataset = expand_dataset(dataset=summarized_dataset)
    # Print the changes in dataset length
    print(f"Dataset length before expansion: {len(original_dataset)}")
    print(f"Dataset length after expansion: {len(current_dataset)}")
    print(f"Dataset expanded by: {len(current_dataset) - len(original_dataset)} rows")
    
    # Update the summarized_dataset with the processed version
    summarized_dataset = current_dataset
    
    # Display a sample of the results
    if len(summarized_dataset) > 0:
        print("Sample response:", summarized_dataset[0]["response"])
    
    # Save the results
    summarized_dataset.to_csv(args.output_path)
    print(f"Results saved to {args.output_path}")

if __name__ == "__main__":
    main()

