import pandas as pd
import argparse
from schema_loader.load_output_schema import load_output_schema_organs

def main():
    parser = argparse.ArgumentParser(description="Validate parsed reports against ground truth")
    parser.add_argument("--meta-file", type=str, default="files/metadata/latest_cleaned_v2.csv",
                        help="Path to the metadata CSV file with cleaned findings")
    parser.add_argument("--gt-file", type=str, default="assets/butd/dataset_labels_v1_combined_long_format_extended.csv",
                        help="Path to the ground truth CSV file in long format")
    parser.add_argument("--schema-file", type=str, default="files/schemas/GEHC9K_schema_bottom_up_v1.yaml",
                        help="Path to the schema file for organ mapping")
    parser.add_argument("--sample-size", type=int, default=15,
                        help="Number of samples to display from wrong files")
    parser.add_argument("--view-abnormality", action="store_true",
                        help="Include abnormality details in the output")
    parser.add_argument("--organ", type=str, default=None,
                        help="Filter validation to a specific organ (e.g., 'liver', 'adrenal gland'). If not specified, all organs will be validated.")
    
    args = parser.parse_args()
    
    pd.set_option('display.max_colwidth', 300)
    
    print(f"Loading metadata from: {args.meta_file}")
    print(f"Loading ground truth from: {args.gt_file}")
    
    meta = pd.read_csv(args.meta_file)
    df = pd.read_csv(args.gt_file)
    # the abnormality_ground_truth assumed to be long format, as an output of a gt2long script
    # as a result, we will merge on file_path
    # in case of collisions, we will take the value from the metadata which is assumed to be more reliable.
    # that is because there are differences between the latest and latest_cleaned
    # fix the organ field in the df for each abnormality
    organs_map = load_output_schema_organs(schema_path=args.schema_file)
    organs_map = {k.replace("_", " "): v for k, v in organs_map.items()}  # remove underscores from keys
    print(organs_map)
    df['organ'] = df['abnormality'].map(organs_map).fillna('Unknown')
    
    # Filter by specific organ if provided
    if args.organ:
        # Normalize the organ name for matching
        target_organ = args.organ.lower().strip()
        
        # Find matching organs in the organs_map
        matching_organs = []
        for mapped_organ in organs_map.values():
            if target_organ in mapped_organ.lower() or mapped_organ.lower() in target_organ:
                matching_organs.append(mapped_organ)
        
        if not matching_organs:
            print(f"Warning: No organs found matching '{args.organ}'")
            print(f"Available organs: {list(set(organs_map.values()))}")
            return
        
        print(f"Filtering for organ(s): {matching_organs}")
        df = df[df['organ'].isin(matching_organs)]
        print(f"Filtered ground truth data to {len(df)} rows for organ: {args.organ}")
        
        if len(df) == 0:
            print("No data found for the specified organ.")
            return
    
    # if there are unknown values warn and output the relevant abnormality valuies
    unassigned_abnormalities = df[df['organ'] == 'Unknown']['abnormality'].unique()
    if len(unassigned_abnormalities) > 0:
        print(f"Warning: The following abnormalities have unknown organ: {unassigned_abnormalities}")

    # for each organ find the relevant _findings column....since that is not exploded
    meta.rename(columns={"nii_file": "file_path"}, inplace=True)
    df.rename(columns={"nii_file": "file_path"}, inplace=True)
    # Filter out rows from meta where any _findings column has "normal" value
    findings_cols = [col for col in meta.columns if col.endswith('_findings')]

    def contains_only_normal(cell_value):
        """Check if all values in a comma-separated string contain 'normal'"""
        if pd.isna(cell_value):
            return False
        str_val = str(cell_value)
        values = [v.strip() for v in str_val.split(',')]
        return all('"normal"' in v for v in values if v)

    normal_mask = meta[findings_cols].apply(lambda col: col.apply(contains_only_normal)).any(axis=1)
    meta = meta[~normal_mask]
    combined = df.merge(meta, on="file_path", how="left", suffixes=("_left", ""))
    combined_filtered = combined[[c for c in combined.columns if not c.endswith('_left')]]
    organ_to_findings_cols = {
        organ: [c for c in combined_filtered.columns if organ in c and c.endswith('_findings')]
        for organ in organs_map.values()
    }
    combined_filtered['relevant_findings'] = combined_filtered.apply(
        lambda row: '|'.join([str(row[col]) for col in organ_to_findings_cols.get(row['organ'], []) if pd.notna(row[col])]),
        axis=1
    )
    # test on how many rows the relevant_findings column has values
    num_rows_with_findings = (combined_filtered['relevant_findings'].str.len() > 0).sum()
    print(f"Number of rows with relevant findings: {num_rows_with_findings}")
    # Drop rows where there are no relevant findings
    combined_filtered = combined_filtered[combined_filtered['relevant_findings'].str.len() > 0]
    print(f"Number of rows after filtering: {len(combined_filtered)}")
    # print the rows where the relevant_findings are not none and all the exists values are zero, for each combination of 'Report','organ','file_path'
    zero_exists_groups = combined_filtered.groupby(['Report', 'organ','relevant_findings'])[['exists','abnormality']].aggregate({'exists':'sum','abnormality': lambda x: list(x)})
    wrong_files = zero_exists_groups[zero_exists_groups['exists'] == 0]
    print(f"Number of wrong files (groups with 0 exists): {len(wrong_files)}")
    
    if args.view_abnormality:
        print(wrong_files.reset_index().drop(columns=['Report']).sample(min(args.sample_size, len(wrong_files))))
    else:
        print(wrong_files.reset_index().drop(columns=['Report', 'abnormality']).sample(min(args.sample_size, len(wrong_files))))

if __name__ == "__main__":
    main()