import pandas as pd
from ast import literal_eval
import json
import warnings
import argparse
import sys
import os
from tqdm import tqdm

# Add the parent directory to sys.path to import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import load_llm
from schema_loader.load_output_schema import load_output_model
from langchain.prompts import PromptTemplate
from langchain.output_parsers import PydanticOutputParser
from langchain.output_parsers import RetryWithErrorOutputParser
from utils.load_prompt import load_prompt

RETRY_OUTPUT_PYDANTIC_ERROR = """Prompt:
{prompt}
Completion:
{completion}

Above, the Completion did not satisfy the constraints given in the Prompt.
Details: {error}
Please try again:"""

def retry_until_parsed(original_prompt, llm_output, output_parser, retry_parser: RetryWithErrorOutputParser):
    """Function to parse the LLM output"""
    try:
        parsed_output = output_parser.invoke(llm_output)
        gen_dict = parsed_output.model_dump()
        return gen_dict
    except Exception as e:
        print(f"Failed to parse output: {e}")
        print("Attempting to parse with retry parser...")
        if hasattr(llm_output, "content"):
            parsed_output = retry_parser.parse_with_prompt(llm_output.content, original_prompt)
        elif isinstance(llm_output, str):
            parsed_output = retry_parser.parse_with_prompt(llm_output, original_prompt)
        if parsed_output:
            gen_dict = parsed_output.model_dump()
            return gen_dict
        else:
            print(f"Raw output: {llm_output}")
            warnings.warn("Failed to parse LLM output even with retry parser.", UserWarning)
            return None

def clean_findings_with_llm(findings_text, langchain_llm, prompt_template, output_parser, retry_parser, max_connection_retries=3):
    """Clean findings using structured LLM approach"""
    if pd.isna(findings_text):
        return pd.NA
    
    # Parse the findings list if it's a string representation of a list
    if isinstance(findings_text, str):
        try:
            findings_list = literal_eval(findings_text)
        except (ValueError, SyntaxError):
            findings_list = [findings_text]
    else:
        findings_list = findings_text
    
    # Format the prompt
    full_prompt = prompt_template.format(findings_list=findings_list)
    full_prompt_value = prompt_template.format_prompt(findings_list=findings_list)
    
    # Retry logic for connection errors
    for attempt in range(max_connection_retries):
        try:
            # Get LLM response
            result = langchain_llm.invoke(full_prompt)
            
            # Parse the response
            parsed_data = retry_until_parsed(full_prompt_value, result, output_parser, retry_parser)
            
            if parsed_data and parsed_data.get('is_valid', False):
                cleaned_findings = parsed_data.get('cleaned_findings', [])
                if cleaned_findings and len(cleaned_findings) > 0:
                    # Only return findings if there are actual valid findings
                    return str(cleaned_findings)
                else:
                    # No valid findings found, return pd.NA for statistics
                    return pd.NA
            else:
                # LLM determined findings are not valid, return pd.NA for statistics
                return pd.NA
                
        except (ConnectionError, TimeoutError, Exception) as e:
            # Check if this is a connection-related error that should be retried
            error_str = str(e).lower()
            is_connection_error = any(keyword in error_str for keyword in [
                'connection', 'timeout', 'network', 'socket', 'ssl', 'tls', 
                'connectionerror', 'timeouterror', 'httperror', 'requests'
            ])
            
            if is_connection_error and attempt < max_connection_retries - 1:
                print(f"Connection error on attempt {attempt + 1}: {e}")
                print(f"Retrying in 2 seconds... (attempt {attempt + 2}/{max_connection_retries})")
                import time
                time.sleep(2)  # Wait 2 seconds before retry
                continue
            elif is_connection_error:
                print(f"Max connection retries ({max_connection_retries}) exceeded for findings '{findings_text}': {e}")
                return pd.NA
            else:
                # Non-connection error, don't retry
                print(f"Non-connection error processing findings '{findings_text}': {e}")
                return pd.NA
    
    # If we get here, all retries failed
    return pd.NA

def main():
    parser = argparse.ArgumentParser(description="Clean findings extraction data using structured LLM")
    parser.add_argument("--input-csv", type=str, default="files/metadata/latest_cleaned.csv",
                        help="Path to input CSV file")
    parser.add_argument("--output-csv", type=str, default="files/metadata/latest_cleaned_v2.csv",
                        help="Path to output CSV file")
    parser.add_argument("--model-name", type=str, default="azure",
                        help="Name of the LLM model to use")
    parser.add_argument("--prompt-file", type=str, default="files/prompts/clean_findings.j2",
                        help="Path to the prompt template file")
    parser.add_argument("--schema-file", type=str, default="files/schemas/clean_findings.yaml",
                        help="Path to the schema file")
    parser.add_argument("--max-items", type=int, default=-1,
                        help="Maximum number of items to process (-1 for all)")
    parser.add_argument("--organs", type=str, default=None,
                        help="Comma-separated list of organs to process (e.g., 'adrenal gland,liver'). If not specified, all finding columns will be processed.")
    
    args = parser.parse_args()
    
    # Load data
    print(f"Loading data from {args.input_csv}")
    df = pd.read_csv(args.input_csv)
    df.dropna(subset=["nii_file"], inplace=True)
    df.query('nii_file != "nan.nii"', inplace=True)
    
    print(f"Dataset size: {len(df)}")
    
    # Load LLM and parsers
    print(f"Loading LLM model: {args.model_name}")
    langchain_llm = load_llm(args.model_name)
    
    # Load schema and prompt
    schema_class = load_output_model(args.schema_file)
    prompt_template = load_prompt(args.prompt_file, json.dumps(schema_class.model_json_schema()))
    
    # Create output parsers
    NAIVE_RETRY_WITH_ERROR_PROMPT = PromptTemplate.from_template(RETRY_OUTPUT_PYDANTIC_ERROR)
    output_parser = PydanticOutputParser(pydantic_object=schema_class)
    retry_parser = RetryWithErrorOutputParser.from_llm(
        parser=output_parser, 
        llm=langchain_llm, 
        prompt=NAIVE_RETRY_WITH_ERROR_PROMPT,
        max_retries=3
    )
    
    # Find columns ending with "_findings"
    COLUMNS_LIST = [c for c in df.columns if c.endswith("_findings")]
    print(f"Found {len(COLUMNS_LIST)} columns with findings: {COLUMNS_LIST}")
    
    # Filter columns based on specified organs if provided
    if args.organs:
        # Parse the organs argument
        specified_organs = [organ.strip().lower().replace(' ', '_') for organ in args.organs.split(',')]
        print(f"Filtering for organs: {specified_organs}")
        
        # Filter columns that contain any of the specified organs
        filtered_columns = []
        for organ in specified_organs:
            matching_cols = [c for c in COLUMNS_LIST if organ in c.lower()]
            filtered_columns.extend(matching_cols)
        
        # Remove duplicates while preserving order
        COLUMNS_LIST = list(dict.fromkeys(filtered_columns))
        
        if not COLUMNS_LIST:
            print(f"Warning: No findings columns found for specified organs: {args.organs}")
            print("Available columns:", [c for c in df.columns if c.endswith("_findings")])
            return
        
        print(f"Filtered to {len(COLUMNS_LIST)} columns: {COLUMNS_LIST}")
    else:
        print("Processing all findings columns (use --organs to filter specific organs)")
    
    # Limit processing if specified (apply to original df first)
    if args.max_items > 0:
        df = df.head(args.max_items)
        print(f"Limited processing to {len(df)} rows")
    
    # Create a subset for deduplication that includes report and findings columns
    # Check if 'Report' column exists (with capital R)
    report_column = None
    if 'Report' in df.columns:
        report_column = 'Report'
        print("Using 'Report' column (capital R)")
    elif 'report' in df.columns:
        report_column = 'report'
        print("Using 'report' column (lowercase)")
    else:
        print("Warning: 'Report' or 'report' column not found. Looking for alternative report columns...")
        report_candidates = [c for c in df.columns if 'report' in c.lower() or 'text' in c.lower()]
        if report_candidates:
            report_column = report_candidates[0]
            print(f"Using '{report_column}' as report column")
        else:
            raise ValueError("No report column found! Cannot proceed with deduplication.")
    
    dedup_columns = [report_column] + COLUMNS_LIST
    
    print(f"Original dataset size: {len(df)}")
    
    # Create deduplicated subset for processing - deduplicate only on the report column
    # since findings should be the same for each report
    df_dedup = df[dedup_columns].drop_duplicates(subset=[report_column])
    print(f"Deduplicated dataset size: {len(df_dedup)} (saved {len(df) - len(df_dedup)} redundant LLM calls)")
    
    # Store original df for merging back later
    df_original = df.copy()
    
    # Process each findings column on the deduplicated data
    for c in COLUMNS_LIST:
        print(f"\nProcessing column: {c}")
        print("Before cleaning - value counts (deduplicated data):")
        before_counts = df_dedup[c].value_counts(normalize=True, dropna=False).apply(lambda x: round(x * 100, 2)).head(5)
        print(before_counts.to_json(indent=4))
        
        # Track statistics on deduplicated data
        total_before = len(df_dedup[c])
        na_before = df_dedup[c].isna().sum()
        valid_before = total_before - na_before
        
        # Apply LLM cleaning to deduplicated data only with progress bar
        tqdm.pandas(desc=f"Cleaning {c}")
        df_dedup[c] = df_dedup[c].progress_apply(lambda x: clean_findings_with_llm(x, langchain_llm, prompt_template, output_parser, retry_parser, max_connection_retries=3))
        
        # Track statistics after cleaning
        total_after = len(df_dedup[c])
        na_after = df_dedup[c].isna().sum()
        valid_after = total_after - na_after
        
        print("After cleaning - value counts (deduplicated data):")
        after_counts = df_dedup[c].value_counts(normalize=True, dropna=False).apply(lambda x: round(x * 100, 2)).head(5)
        print(after_counts.to_json(indent=4))
        
        print(f"Statistics for {c} (on deduplicated data):")
        print(f"  Before: {valid_before}/{total_before} valid entries ({valid_before/total_before*100:.1f}%)")
        print(f"  After:  {valid_after}/{total_after} valid entries ({valid_after/total_after*100:.1f}%)")
        print(f"  Dropped: {valid_before - valid_after} entries converted to pd.NA")
    
    # Merge the cleaned findings back to the original dataset
    print(f"\nMerging cleaned findings back to original dataset...")
    
    # Drop the findings columns from original df to avoid conflicts
    df_original = df_original.drop(columns=COLUMNS_LIST)
    
    # Merge back the cleaned findings using only the report column
    print(f"Merging on report column: {report_column}")
    df = df_original.merge(df_dedup[[report_column] + COLUMNS_LIST], on=report_column, how='left')
    
    print(f"Final dataset size after merge: {len(df)}")
    
    # Show final statistics for the complete dataset
    for c in COLUMNS_LIST:
        total_final = len(df[c])
        na_final = df[c].isna().sum()
        valid_final = total_final - na_final
        print(f"Final statistics for {c}: {valid_final}/{total_final} valid entries ({valid_final/total_final*100:.1f}%)")
    
    # Save results
    df.to_csv(args.output_csv, index=False)
    print(f"\nResults saved to {args.output_csv}")

if __name__ == "__main__":
    main()

# labels_df = 