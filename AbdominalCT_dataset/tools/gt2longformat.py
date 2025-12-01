import pandas as pd
from argparse import ArgumentParser
from schema_loader.load_output_schema import load_output_schema_organs
import os

def main():
    """
    Convert a CSV file with abnormalities in wide format (one column per abnormality) to long format (one row per abnormality).
    This script processes a CSV file containing medical image data with columns representing different abnormalities.
    It transforms the data from wide format (where each abnormality is a separate column) to long format
    (where each row represents a single abnormality for a specific file).
    The script identifies abnormality columns either by looking for column names ending with "abnormality"
    or by excluding common non-abnormality columns. It then creates a new row for each abnormality in each file,
    recording whether the abnormality exists (1.0) or not (0.0).
    Usage:
        python gt2longformat.py --input INPUT_CSV_PATH --output OUTPUT_CSV_PATH
    Arguments:
        -i, --input : str
            Path to the input CSV file with abnormalities in wide format.
        -o, --output : str
            Path where the output CSV file with abnormalities in long format will be saved.
    Output format:
        The output CSV will have columns:
        - nii_file: Path to the image file
        - organ: Organ extracted from the abnormality column name
        - abnormality: Full abnormality name with underscores replaced by spaces
        - exists: Binary indicator (1.0 or 0.0) of whether the abnormality exists
    """
    parser = ArgumentParser()
    parser.add_argument("-i","--input",type=str,help="The file with the abnormalities columns to process")
    parser.add_argument("-y","--schema",type=str,default="../schema.yaml",help="The schema file to use to resolve the organs for each abnormality")
    parser.add_argument("-o","--output",type=str,help="The path to the new CSV to save")
    args = parser.parse_args()

    dirname = os.path.dirname(args.output)
    if dirname:  # Check if the directory path is not empty
        os.makedirs(dirname, exist_ok=True)
    df = pd.read_csv(args.input)
    abnormalities_columns = [c for c in df.columns if c.startswith("parsed_response")]
    if len(abnormalities_columns) == 0:
        abnormalities_columns = [c for c in df.columns if c not in ["nii_file", "PatientAge", "raw_response"] and not c.endswith("explanation")]
    df[abnormalities_columns] = df[abnormalities_columns].astype(float)
    rows = []
    
    organs_dict = load_output_schema_organs(args.schema)
    unique_files = df.nii_file.unique()
    for nii_file in unique_files:
        file_df = df[df["nii_file"] == nii_file]
    
        for abnormality in abnormalities_columns:
            # organ = file_df['organ'].values[0]
            # There is a relative connection between the parsed response of the organ and the parsed response of the abnormality
            organ = organs_dict.get(abnormality.split(".")[-1], "Unknown")
            exists = float(file_df[abnormality].fillna(0).astype('boolean').values[0])
            rows.append({
                "nii_file": nii_file,
                "organ": organ,
                "abnormality": abnormality.split(".")[-1].replace("_", " ").strip(),
                "exists": exists
            })
    new_df = pd.DataFrame(rows)
    
    new_df.to_csv(args.output, index=False)
    print(f"Saved new CSV to {args.output}")

if __name__ == "__main__":
    main()
#     # Save the model to a file
