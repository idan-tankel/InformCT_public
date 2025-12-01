import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from collections import defaultdict
import argparse
import os
import matplotlib.pyplot as plt
import seaborn as sns

try:
    from schema_loader.load_output_schema import load_output_schema_organs
    SCHEMA_LOADER_AVAILABLE = True
except ImportError:
    SCHEMA_LOADER_AVAILABLE = False
    print("Warning: schema_loader not available. Schema filtering will be disabled.")

def create_findings_histogram(df_with_splits, output_dir=None):
    """
    Create a grouped bar chart showing the distribution of findings columns across splits.
    
    Args:
        df_with_splits: DataFrame with splits and findings columns
        output_dir: Directory to save the plot (optional)
    """
    findings_columns = get_findings_columns(df_with_splits)
    
    if len(findings_columns) == 0:
        print("No findings columns found for histogram creation.")
        return
    
    print(f"\nCreating findings distribution histogram for {len(findings_columns)} findings columns...")
    
    # Calculate counts for each findings column by split
    findings_data = []
    
    # Get actual split sizes for normalization
    total_records = len(df_with_splits)
    split_sizes = {}
    for split in ['train', 'validation', 'test']:
        split_size = len(df_with_splits[df_with_splits['split'] == split])
        split_sizes[split] = split_size
        print(f"{split.title()} split size: {split_size} records ({split_size/total_records*100:.1f}%)")
    
    for split in ['train', 'validation', 'test']:
        split_df = df_with_splits[df_with_splits['split'] == split]
        split_proportion = len(split_df) / total_records
        
        for col in findings_columns:
            # Count non-empty findings in this split for this column
            non_empty_count = ((split_df[col].notna()) & (split_df[col].astype(str).str.strip() != '')).sum()
            
            # Normalize by the split proportion to account for different split sizes
            normalized_count = non_empty_count / split_proportion
            
            findings_data.append({
                'findings_column': col.replace('_findings', '').replace('_', ' ').title(),
                'split': split.title(),
                'count': normalized_count,
                'raw_count': non_empty_count
            })
    
    # Create DataFrame for plotting
    plot_df = pd.DataFrame(findings_data)
    
    # Create the grouped bar chart
    plt.figure(figsize=(15, 8))
    
    # Use seaborn for better-looking grouped bars
    sns.barplot(data=plot_df, x='findings_column', y='count', hue='split', 
                palette=['#2E86AB', '#A23B72', '#F18F01'])  # Blue, Purple, Orange
    
    plt.title('Normalized Distribution of Findings Across Train/Validation/Test Splits', 
              fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Findings Columns', fontsize=12, fontweight='bold')
    plt.ylabel('Normalized Count (Adjusted for Split Size)', fontsize=12, fontweight='bold')
    
    # Rotate x-axis labels for better readability
    plt.xticks(rotation=45, ha='right')
    
    # Improve legend
    plt.legend(title='Split', title_fontsize=12, fontsize=11, 
               bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # Add grid for better readability
    plt.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Adjust layout to prevent label cutoff
    plt.tight_layout()
    
    # Save plot if output directory provided
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        plot_path = os.path.join(output_dir, 'findings_distribution_by_splits.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"Histogram saved to: {plot_path}")
    
    # Show plot
    plt.show()
    
    # Print summary statistics
    print("\nNormalized findings distribution summary:")
    pivot_table = plot_df.pivot(index='findings_column', columns='split', values='count')
    pivot_table['Total'] = pivot_table.sum(axis=1)
    pivot_table = pivot_table.sort_values('Total', ascending=False)
    
    print("Normalized counts (adjusted for split proportions):")
    print(pivot_table.round(2).to_string())
    
    # Also show raw counts for comparison
    print("\nRaw findings distribution summary:")
    raw_pivot = plot_df.pivot(index='findings_column', columns='split', values='raw_count')
    raw_pivot['Total'] = raw_pivot.sum(axis=1)
    raw_pivot = raw_pivot.sort_values('Total', ascending=False)
    
    print("Raw counts (actual observations):")
    print(raw_pivot.to_string())
    
    # Calculate percentages within each split (based on raw counts)
    print("\nFindings distribution as percentages within each split (raw counts):")
    split_totals = plot_df.groupby('split')['raw_count'].sum()
    
    percentage_data = []
    for _, row in plot_df.iterrows():
        split_total = split_totals[row['split']]
        percentage = (row['raw_count'] / split_total * 100) if split_total > 0 else 0
        percentage_data.append({
            'findings_column': row['findings_column'],
            'split': row['split'],
            'percentage': percentage
        })
    
    pct_df = pd.DataFrame(percentage_data)
    pct_pivot = pct_df.pivot(index='findings_column', columns='split', values='percentage')
    pct_pivot = pct_pivot.sort_values('Train', ascending=False)
    
    print(pct_pivot.round(2).to_string())

def create_abnormality_histogram(df_with_splits, output_dir=None):
    """
    Create a grouped bar chart showing the distribution of abnormalities and findings across splits.
    
    Args:
        df_with_splits: DataFrame with splits and binary abnormality/findings columns (has_*, has_finding_*)
        output_dir: Directory to save the plot (optional)
    """
    # Look for binary abnormality columns (has_*) and findings columns (has_finding_*)
    abnormality_cols = [col for col in df_with_splits.columns if col.startswith('has_') and not col.startswith('has_finding_')]
    findings_cols = [col for col in df_with_splits.columns if col.startswith('has_finding_')]
    
    if not abnormality_cols and not findings_cols:
        print("No abnormality or findings columns found for histogram creation.")
        print("Available columns:", [col for col in df_with_splits.columns if col.startswith('has')])
        return
    
    print(f"\nCreating abnormality and findings distribution histogram...")
    if abnormality_cols:
        print(f"Using {len(abnormality_cols)} binary abnormality columns")
    if findings_cols:
        print(f"Using {len(findings_cols)} binary findings columns")
    
    abnormality_data = []
    
    # Get actual split sizes for normalization
    for split, split_proportion in zip(['train', 'validation', 'test'], [0.75, 0.15, 0.1]):
        split_df = df_with_splits[df_with_splits['split'] == split]
        
        # Count each abnormality in this split
        for col in abnormality_cols:
            abnorm_name = col.replace('has_', '').replace('_', ' ').title()
            count = split_df[col].sum()  # Count where abnormality is present (value = 1)
            
            if count > 0:  # Only include abnormalities that are present
                # Normalize by the split proportion to account for different split sizes
                normalized_count = count / split_proportion
                
                abnormality_data.append({
                    'item': f"Abnorm: {abnorm_name}",
                    'split': split.title(),
                    'count': normalized_count,
                    'raw_count': count,
                    'type': 'abnormality'
                })
        
        # Count each finding in this split
        for col in findings_cols:
            finding_name = col.replace('has_finding_', '').replace('_', ' ').title()
            count = split_df[col].sum()  # Count where finding is present (value = 1)
            
            if count > 0:  # Only include findings that are present
                # Normalize by the split proportion to account for different split sizes
                normalized_count = count / split_proportion
                
                abnormality_data.append({
                    'item': f"Finding: {finding_name}",
                    'split': split.title(),
                    'count': normalized_count,
                    'raw_count': count,
                    'type': 'finding'
                })
    
    if not abnormality_data:
        print("No abnormalities or findings found.")
        return
    
    # Create DataFrame for plotting
    plot_df = pd.DataFrame(abnormality_data)
    
    # Get top items by total count for better visualization
    total_counts = plot_df.groupby('item')['raw_count'].sum().sort_values(ascending=False)
    top_items = total_counts.head(15).index.tolist()  # Show top 15
    
    plot_df_filtered = plot_df[plot_df['item'].isin(top_items)].copy()
    
    if len(plot_df_filtered) == 0:
        print("No items to plot after filtering.")
        return
    
    # Create the grouped bar chart
    plt.figure(figsize=(18, 10))
    
    # Use different colors for abnormalities vs findings
    unique_types = plot_df_filtered['type'].unique()
    if len(unique_types) > 1:
        # Create custom palette
        type_colors = {'abnormality': ['#2E86AB', '#1A5A7A', '#0F3B4F'], 
                      'finding': ['#A23B72', '#7A2C56', '#521D3A']}
        
        # Plot abnormalities and findings separately
        for i, item_type in enumerate(['abnormality', 'finding']):
            type_data = plot_df_filtered[plot_df_filtered['type'] == item_type]
            if not type_data.empty:
                colors = type_colors[item_type]
                sns.barplot(data=type_data, x='item', y='count', hue='split', 
                           palette=colors, alpha=0.8)
    else:
        # Single type, use standard palette
        sns.barplot(data=plot_df_filtered, x='item', y='count', hue='split', 
                    palette=['#2E86AB', '#A23B72', '#F18F01'])  # Blue, Purple, Orange
    
    plt.title('Normalized Distribution of Abnormalities and Findings Across Train/Validation/Test Splits', 
              fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Abnormalities and Findings', fontsize=12, fontweight='bold')
    plt.ylabel('Normalized Count (Adjusted for Split Size)', fontsize=12, fontweight='bold')
    
    # Rotate x-axis labels for better readability
    plt.xticks(rotation=45, ha='right')
    
    # Improve legend
    plt.legend(title='Split', title_fontsize=12, fontsize=11, 
               bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # Add grid for better readability
    plt.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Adjust layout to prevent label cutoff
    plt.tight_layout()
    
    # Save plot if output directory provided
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        plot_path = os.path.join(output_dir, 'abnormality_and_findings_distribution_by_splits.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"Abnormality and findings histogram saved to: {plot_path}")
    
    # Show plot
    plt.show()
    
    # Print summary statistics
    print(f"\nNormalized distribution summary (top {len(top_items)}):")
    pivot_table = plot_df_filtered.pivot(index='item', columns='split', values='count')
    pivot_table = pivot_table.fillna(0)
    pivot_table['Total'] = pivot_table.sum(axis=1)
    pivot_table = pivot_table.sort_values('Total', ascending=False)
    
    print("Normalized counts (adjusted for split proportions):")
    print(pivot_table.round(2).to_string())
    
    # Also show raw counts for comparison
    print("\nRaw distribution summary:")
    raw_pivot = plot_df_filtered.pivot(index='item', columns='split', values='raw_count')
    raw_pivot = raw_pivot.fillna(0)
    raw_pivot['Total'] = raw_pivot.sum(axis=1)
    raw_pivot = raw_pivot.sort_values('Total', ascending=False)
    
    print("Raw counts (actual observations):")
    print(raw_pivot.to_string())
    
    # Calculate percentages within each split (based on raw counts)
    print("\nDistribution as percentages within each split (raw counts):")
    split_totals = plot_df_filtered.groupby('split')['raw_count'].sum()
    
    percentage_data = []
    for _, row in plot_df_filtered.iterrows():
        split_total = split_totals[row['split']]
        percentage = (row['raw_count'] / split_total * 100) if split_total > 0 else 0
        percentage_data.append({
            'item': row['item'],
            'split': row['split'],
            'percentage': percentage
        })
    
    pct_df = pd.DataFrame(percentage_data)
    pct_pivot = pct_df.pivot(index='item', columns='split', values='percentage')
    pct_pivot = pct_pivot.fillna(0).sort_values('Train', ascending=False)
    
    print(pct_pivot.round(2).to_string())

def get_findings_columns(df):
    """Extract all columns that end with '_findings'."""
    findings_cols = [col for col in df.columns if col.endswith('_findings')]
    return findings_cols

def load_schema_abnormalities(schema_file):
    """
    Load abnormalities from a YAML schema file.
    
    Args:
        schema_file: Path to YAML schema file
        
    Returns:
        set: Set of abnormalities mentioned in the schema
    """
    if not SCHEMA_LOADER_AVAILABLE:
        print("ERROR: Schema loader not available. Cannot filter by schema.")
        return set()
    
    try:
        print(f"Loading schema from: {schema_file}")
        
        # Load the organs mapping from schema
        organs_map = load_output_schema_organs(schema_path=schema_file)
        
        # Get all abnormalities mentioned in the schema
        schema_abnormalities = set(organs_map.keys())
        
        # Also include variations with underscores replaced by spaces
        expanded_abnormalities = set()
        for abnorm in schema_abnormalities:
            expanded_abnormalities.add(abnorm)
            expanded_abnormalities.add(abnorm.replace('_', ' '))
            expanded_abnormalities.add(abnorm.replace(' ', '_'))
        
        print(f"Found {len(schema_abnormalities)} abnormalities in schema:")
        print(f"Schema abnormalities: {sorted(list(schema_abnormalities))}")
        
        return expanded_abnormalities
        
    except Exception as e:
        print(f"Error loading schema file {schema_file}: {e}")
        return set()

def filter_abnormalities_by_schema(abnorm_df, schema_abnormalities):
    """
    Filter abnormality DataFrame to only include abnormalities mentioned in schema.
    
    Args:
        abnorm_df: DataFrame with abnormality data
        schema_abnormalities: Set of abnormalities from schema
        
    Returns:
        Filtered DataFrame
    """
    if not schema_abnormalities:
        print("No schema abnormalities provided. Returning original data.")
        return abnorm_df
    
    initial_count = len(abnorm_df)
    initial_unique = abnorm_df['abnormality'].nunique()
    
    print(f"Filtering abnormalities based on schema...")
    print(f"Before schema filtering: {initial_count} records, {initial_unique} unique abnormalities")
    
    # Filter abnormalities that are in the schema
    filtered_df = abnorm_df[abnorm_df['abnormality'].isin(schema_abnormalities)].copy()
    
    final_count = len(filtered_df)
    final_unique = filtered_df['abnormality'].nunique()
    
    print(f"After schema filtering: {final_count} records, {final_unique} unique abnormalities")
    print(f"Filtered out: {initial_count - final_count} records ({(initial_count - final_count)/initial_count*100:.1f}%)")
    
    # Show which abnormalities were kept
    kept_abnormalities = set(filtered_df['abnormality'].unique())
    print(f"Abnormalities kept from schema: {sorted(list(kept_abnormalities))}")
    
    # Show which abnormalities from original data were filtered out
    original_abnormalities = set(abnorm_df['abnormality'].unique())
    filtered_out = original_abnormalities - kept_abnormalities
    if filtered_out:
        print(f"Abnormalities filtered out (not in schema): {sorted(list(filtered_out))}")
    
    return filtered_df

def load_and_process_abnormalities(abnormality_file, grouped_df, merge_col, min_abnormality_density=0.05, schema_abnormalities=None):
    """
    Load abnormality data from CSV and process it for stratification.
    Calculates density at the group level (after grouping by Report+PatientID+AccessionNumber).
    
    Args:
        abnormality_file: Path to CSV with columns [file_path, organ, abnormality, exists]
        grouped_df: Already grouped DataFrame to calculate group-level densities
        merge_col: Column name to merge on
        min_abnormality_density: Minimum density threshold for abnormalities to be considered
        schema_abnormalities: Set of abnormalities from schema to filter by (optional)
    
    Returns:
        DataFrame with processed abnormality data
    """
    print(f"\nLoading abnormality data from: {abnormality_file}")
    abnorm_df = pd.read_csv(abnormality_file)
    
    print(f"Abnormality data shape: {abnorm_df.shape}")
    print(f"Abnormality columns: {list(abnorm_df.columns)}")
    
    # Verify required columns
    required_cols = ['file_path', 'organ', 'abnormality', 'exists']
    missing_cols = [col for col in required_cols if col not in abnorm_df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in abnormality file: {missing_cols}")
    
    # Convert exists to boolean and filter only True values
    print(f"Initial abnormality records: {len(abnorm_df)}")
    abnorm_df['exists'] = abnorm_df['exists'].astype(float) == 1.0
    abnorm_df = abnorm_df[abnorm_df['exists']].copy()
    print(f"After filtering exists=True: {len(abnorm_df)}")
    
    # Filter by schema abnormalities if provided
    if schema_abnormalities:
        abnorm_df = filter_abnormalities_by_schema(abnorm_df, schema_abnormalities)
    
    # Drop the exists column as it's no longer needed
    abnorm_df = abnorm_df.drop('exists', axis=1)
    
    # Rename file_path column to match merge column
    if 'file_path' != merge_col:
        abnorm_df = abnorm_df.rename(columns={'file_path': merge_col})
    
    # IMPORTANT: Filter abnorm_df to only include records that correspond to groups in grouped_df
    # This ensures density calculations are based on the actual grouped data, not all raw records
    valid_group_files = set(grouped_df[merge_col].unique())
    print(f"Filtering abnormality data to match grouped data...")
    print(f"Before filtering: {len(abnorm_df)} abnormality records")
    abnorm_df = abnorm_df[abnorm_df[merge_col].isin(valid_group_files)].copy()
    print(f"After filtering: {len(abnorm_df)} abnormality records (matched to grouped data)")
    
    # Calculate abnormality densities directly from individual abnormalities
    total_groups = len(grouped_df)
    
    # Count each individual abnormality across all groups
    abnorm_group_counts = abnorm_df.groupby([merge_col, 'abnormality']).size().reset_index(name='count')
    abnorm_group_presence = abnorm_group_counts.groupby('abnormality')[merge_col].nunique().reset_index()
    abnorm_group_presence.columns = ['abnormality', 'group_count']
    
    # Calculate densities based on group presence
    abnorm_group_presence['density'] = abnorm_group_presence['group_count'] / total_groups
    abnorm_densities = abnorm_group_presence.set_index('abnormality')['density']
    abnorm_counts = abnorm_group_presence.set_index('abnormality')['group_count']
    
    print(f"\nAbnormality density analysis at GROUP level (top 20):")
    for abnorm, count in abnorm_counts.head(20).items():
        density = abnorm_densities[abnorm]
        print(f"  {abnorm}: {density:.1%} ({count}/{total_groups})")
    
    abnorm_densities.sort_values(ascending=False).apply(lambda x:f'{round(x*100,2)} %').to_markdown("Abnormality densities per Report.md")
    # Filter frequent abnormalities
    frequent_abnormalities = abnorm_densities[abnorm_densities >= min_abnormality_density].index.tolist()
    
    print(f"\nFiltering abnormalities by Report (GROUP) density (>= {min_abnormality_density*100:.1f}%):")
    print(f"Frequent abnormalities ({len(frequent_abnormalities)}): {frequent_abnormalities}")
    
    # Keep only frequent abnormalities in the original data
    abnorm_df_filtered = abnorm_df[abnorm_df['abnormality'].isin(frequent_abnormalities)].copy()
    print(f"After filtering sparse abnormalities: {len(abnorm_df_filtered)} records")
    
    return abnorm_df_filtered

def create_stratified_splits(df, test_size=0.10, val_size=0.15, random_state=42, 
                           min_findings_density=0.10, abnormality_file=None, min_abnormality_density=0.05, 
                           schema_file=None, filenames_file=None, keep_binary_columns=False):
    """
    Create stratified splits based on BodyRegion, finding density, and optionally abnormality data.
    Ensures that records with same Report, PatientID, and AccessionNumber stay together.
    """
    # Get findings columns
    all_findings_columns = get_findings_columns(df)
    print(f"\nFound {len(all_findings_columns)} findings columns: {all_findings_columns}")
    
    # Group by Report, PatientID, and AccessionNumber first
    group_cols = ['Report', 'PatientID', 'AccessionNumber']
    # Filter by filenames if provided
    if filenames_file:
        print(f"\nFiltering dataset by filenames from: {filenames_file}")
        
        # Read valid filenames
        with open(filenames_file, 'r') as f:
            valid_filenames = set(line.strip() for line in f if line.strip())
        
        print(f"Found {len(valid_filenames)} valid filenames in filter file")
        
        # Check if 'example_id' column exists
        if 'example_id' not in df.columns:
            print("ERROR: 'example_id' column not found in dataset. Cannot filter by filenames.")
            print(f"Available columns: {list(df.columns)}")
            raise ValueError("Missing 'example_id' column required for filename filtering")
        
        # Filter dataset
        original_count = len(df)
        df = df[df['example_id'].isin(valid_filenames)].copy()
        filtered_count = len(df)
        
        print(f"After filename filtering: {filtered_count} records (from {original_count})")
        print(f"Filtered out: {original_count - filtered_count} records ({(original_count - filtered_count)/original_count*100:.1f}%)")
        
        if filtered_count == 0:
            print("ERROR: No records remaining after filename filtering!")
            raise ValueError("Filename filtering resulted in empty dataset")
    # For each group, take the first occurrence (assuming same group has same findings)
    grouped_df = df.groupby(group_cols).first().reset_index()
    print(f"\nAfter grouping by {group_cols}: {len(grouped_df)} unique groups from {len(df)} records")
    
    # Load and process abnormality data if provided (AFTER grouping)
    abnorm_df = None
    schema_abnormalities = None
    
    # Load schema abnormalities if schema file provided
    if schema_file:
        schema_abnormalities = load_schema_abnormalities(schema_file)
        if not schema_abnormalities:
            print("Warning: No abnormalities loaded from schema file. Schema filtering will be disabled.")
    
    if abnormality_file:
        print(f"\nProcessing abnormality data...")
        # Check if we have a file_path column to merge on (use same logic as filename filtering)
        merge_col = None
        if 'file_path' in grouped_df.columns:
            merge_col = 'file_path'
        elif 'nii_file' in grouped_df.columns:
            merge_col = 'nii_file'
        elif 'parsed_reports_location' in grouped_df.columns:
            merge_col = 'parsed_reports_location'
            print("Using 'parsed_reports_location' as merge column for abnormality data")
        elif 'report_phrased_path' in grouped_df.columns:
            merge_col = 'report_phrased_path'
            print("Using 'report_phrased_path' as merge column for abnormality data")
        else:
            print("WARNING: No suitable column found to merge with abnormality data. Proceeding without abnormality stratification.")
            merge_col = None
        
        if merge_col:
            abnorm_df = load_and_process_abnormalities(
                abnormality_file, grouped_df, merge_col, min_abnormality_density, schema_abnormalities
            )
    
    # Merge with abnormality data if provided
    if abnorm_df is not None:
        print(f"\nMerging with processed abnormality data...")
        
        # Instead of creating combined abnormality strings, create individual abnormality columns
        # Get the frequent abnormalities that we want to use for stratification
        frequent_abnorms = abnorm_df['abnormality'].unique()
        print(f"Creating binary columns for {len(frequent_abnorms)} frequent abnormalities")
        
        # Create binary presence columns for each frequent abnormality
        for abnorm in frequent_abnorms:
            abnorm_groups = abnorm_df[abnorm_df['abnormality'] == abnorm][merge_col].unique()
            grouped_df[f'has_{abnorm}'] = grouped_df[merge_col].isin(abnorm_groups).astype(int)
        
        # Calculate how many groups have each abnormality
        abnorm_columns = [f'has_{abnorm}' for abnorm in frequent_abnorms]
        for col in abnorm_columns:
            count = grouped_df[col].sum()
            pct = count / len(grouped_df) * 100
            abnorm_name = col.replace('has_', '')
            print(f"  {abnorm_name}: {count} groups ({pct:.1f}%)")
        
        # Store abnormality columns for direct use in stratification
        print("Abnormality columns for stratification:")
        for col in abnorm_columns:
            count = grouped_df[col].sum()
            pct = count / len(grouped_df) * 100
            print(f"  {col}: {count} groups ({pct:.1f}%)")
    
    # Now filter findings columns based on group-level density
    frequent_findings = []
    total_groups = len(grouped_df)
    
    print(f"\nFiltering findings columns by group-level density (>= {min_findings_density*100:.0f}%):")
    for col in all_findings_columns:
        non_na_count = ((grouped_df[col].notna()) & (grouped_df[col].astype(str).str.strip() != '')).sum()
        density = non_na_count / total_groups
        
        if density >= min_findings_density:
            frequent_findings.append(col)
            print(f"✓ {col}: {density:.1%} ({non_na_count}/{total_groups}) - INCLUDED")
        else:
            print(f"✗ {col}: {density:.1%} ({non_na_count}/{total_groups}) - excluded (too sparse)")
    
    if len(frequent_findings) == 0:
        print("WARNING: No findings columns meet the density threshold. Using all findings columns.")
        frequent_findings = all_findings_columns
    
    findings_columns = frequent_findings
    print(f"\nUsing {len(findings_columns)} frequent findings columns for stratification")
    
    # Create binary presence columns for each frequent finding (similar to abnormalities)
    for col in findings_columns:
        # Create binary column indicating whether this finding is present (non-empty)
        binary_col = f'has_finding_{col.replace("_findings", "")}'
        grouped_df[binary_col] = ((grouped_df[col].notna()) & 
                                 (grouped_df[col].astype(str).str.strip() != '')).astype(int)
        
        count = grouped_df[binary_col].sum()
        pct = count / len(grouped_df) * 100
        finding_name = col.replace('_findings', '')
        print(f"  {finding_name}: {count} groups ({pct:.1f}%)")
    
    # Prepare stratification columns
    stratification_cols = ['BodyRegion']
    
    # Add findings columns for stratification
    findings_binary_cols = [f'has_finding_{col.replace("_findings", "")}' for col in findings_columns]
    stratification_cols.extend(findings_binary_cols)
    
    # Add abnormality columns for stratification if available
    if abnorm_df is not None:
        abnorm_columns = [col for col in grouped_df.columns if col.startswith('has_')]
        stratification_cols.extend(abnorm_columns)
        print(f"Using stratification with: BodyRegion + findings + abnormalities")
        print(f"Total stratification columns: {len(stratification_cols)}")
    else:
        print(f"Using stratification with: BodyRegion + findings")
        print(f"Total stratification columns: {len(stratification_cols)}")
    
    print(f"Stratification columns: {stratification_cols}")
    
    # Create a tuple of all stratification values for each group
    grouped_df['stratification_tuple'] = grouped_df[stratification_cols].apply(tuple, axis=1)
    
    # The grouped_df now contains our unique groups with stratification tuples
    unique_groups = grouped_df[group_cols + ['stratification_tuple']].copy()
    
    print(f"Total unique groups (Report+PatientID+AccessionNumber): {len(unique_groups)}")
    print(f"Unique stratification combinations: {unique_groups['stratification_tuple'].nunique()}")
    
    # Show some examples of stratification combinations
    strat_counts = unique_groups['stratification_tuple'].value_counts()
    print(f"Top 10 most common stratification combinations:")
    for strat_tuple, count in strat_counts.head(10).items():
        print(f"  {strat_tuple}: {count} groups ({count/len(unique_groups)*100:.1f}%)")
    
    # Check minimum samples for stratification
    min_samples_per_class = max(2, int(len(unique_groups) * min(test_size, val_size) * 0.5))
    sparse_combinations = strat_counts[strat_counts < min_samples_per_class]
    
    print(f"Minimum samples per combination for stratification: {min_samples_per_class}")
    print(f"Sparse combinations (< {min_samples_per_class} samples): {len(sparse_combinations)}")
    
    if len(sparse_combinations) > len(strat_counts) * 0.5:  # If more than 50% are sparse
        print("Too many sparse combinations for effective stratification. Using simplified stratification...")
        # Fall back to just BodyRegion and most common findings/abnormalities
        simplified_cols = ['BodyRegion']
        
        # Add the most common findings (top 3-5)
        if findings_binary_cols:
            finding_counts = []
            for col in findings_binary_cols:
                count = grouped_df[col].sum()
                finding_counts.append((col, count))
            finding_counts.sort(key=lambda x: x[1], reverse=True)
            top_findings = [col for col, _ in finding_counts[:3]]  # Top 3 findings
            simplified_cols.extend(top_findings)
            print(f"Using top findings: {[col.replace('has_finding_', '') for col in top_findings]}")
        
        # Add the most common abnormalities (top 3-5) if available
        if abnorm_df is not None:
            abnorm_counts = []
            for col in [c for c in grouped_df.columns if c.startswith('has_') and not c.startswith('has_finding_')]:
                count = grouped_df[col].sum()
                abnorm_counts.append((col, count))
            abnorm_counts.sort(key=lambda x: x[1], reverse=True)
            top_abnorms = [col for col, _ in abnorm_counts[:3]]  # Top 3 abnormalities
            simplified_cols.extend(top_abnorms)
            print(f"Using top abnormalities: {[col.replace('has_', '') for col in top_abnorms]}")
        
        grouped_df['stratification_tuple'] = grouped_df[simplified_cols].apply(tuple, axis=1)
        unique_groups['stratification_tuple'] = grouped_df.loc[unique_groups.index, 'stratification_tuple']
        y_stratify = unique_groups['stratification_tuple'].values
        print(f"Using simplified stratification with: {simplified_cols}")
    else:
        y_stratify = unique_groups['stratification_tuple'].values
        print("Using full stratification including findings and abnormalities")
    
    # Split the unique groups
    train_size = 1.0 - test_size - val_size
    
    # First split: separate test set
    X = unique_groups[group_cols].values
    
    try:
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y_stratify, 
            test_size=test_size, 
            stratify=y_stratify, 
            random_state=random_state
        )
        
        # Second split: separate train and validation from remaining data
        val_size_adjusted = val_size / (train_size + val_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, 
            test_size=val_size_adjusted, 
            stratify=y_temp, 
            random_state=random_state
        )
        
        stratified_success = True
        
    except ValueError as e:
        print(f"Stratified split still failed after cleanup: {e}")
        print("Falling back to random split...")
        
        # Fallback to random split if stratification fails
        X_temp, X_test = train_test_split(X, test_size=test_size, random_state=random_state)
        val_size_adjusted = val_size / (train_size + val_size)
        X_train, X_val = train_test_split(X_temp, test_size=val_size_adjusted, random_state=random_state)
        
        stratified_success = False
    
    # Convert back to DataFrames
    test_groups = pd.DataFrame(X_test, columns=group_cols)
    val_groups = pd.DataFrame(X_val, columns=group_cols)
    train_groups = pd.DataFrame(X_train, columns=group_cols)
    
    # Add split labels
    test_groups['split'] = 'test'
    val_groups['split'] = 'validation'
    train_groups['split'] = 'train'
    
    # Combine all splits
    all_splits = pd.concat([train_groups, val_groups, test_groups], ignore_index=True)
    
    print(f"Debug: all_splits shape: {all_splits.shape}")
    print(f"Debug: unique_groups shape: {unique_groups.shape}")
    print(f"Debug: original df shape: {df.shape}")
    
    # Verify that all groups have been assigned splits
    if len(all_splits) != len(unique_groups):
        print(f"ERROR: Mismatch between splits assigned ({len(all_splits)}) and unique groups ({len(unique_groups)})")
        
    # Merge back with original dataframe
    # First merge the group-level information for quality reporting
    group_info_cols = []
    # Include binary findings columns
    findings_binary_cols = [col for col in grouped_df.columns if col.startswith('has_finding_')]
    group_info_cols.extend(findings_binary_cols)
    # Also include binary abnormality columns if they exist
    abnormality_cols = [col for col in grouped_df.columns if col.startswith('has_') and not col.startswith('has_finding_')]
    group_info_cols.extend(abnormality_cols)
    
    group_info = grouped_df[group_cols + group_info_cols].copy()
    df_temp = df.merge(group_info, on=group_cols, how='left')
    
    # Drop existing split column if it exists to override with new values
    if 'split' in df_temp.columns:
        df_temp = df_temp.drop('split', axis=1)
    # Then merge the split assignments
    df_with_splits = df_temp.merge(all_splits, on=group_cols, how='left')
    
    # Check if merge worked properly
    missing_splits = df_with_splits['split'].isna().sum()
    if missing_splits > 0:
        print(f"ERROR: {missing_splits} records missing split assignments after merge!")
        print("First few records missing splits:")
        missing_records = df_with_splits[df_with_splits['split'].isna()][group_cols].head()
        print(missing_records)
        return df  # Return original dataframe to avoid crash
    
    print(f"✓ All {len(df_with_splits)} records successfully assigned splits")
    
    # Verify splits
    print(f"\nSplit distribution (stratified: {stratified_success}):")
    print(f"Train: {len(train_groups)} groups ({len(train_groups)/len(unique_groups)*100:.1f}%)")
    print(f"Validation: {len(val_groups)} groups ({len(val_groups)/len(unique_groups)*100:.1f}%)")
    print(f"Test: {len(test_groups)} groups ({len(test_groups)/len(unique_groups)*100:.1f}%)")
    
    # Show record distribution
    split_counts = df_with_splits['split'].value_counts()
    total_records = len(df_with_splits)
    print(f"\nRecord distribution:")
    for split in ['train', 'validation', 'test']:
        count = split_counts.get(split, 0)
        print(f"{split}: {count} records ({count/total_records*100:.1f}%)")
    
    # Show stratification quality if stratified split was successful
    if stratified_success:
        print(f"\nStratification quality check:")
        try:
            # Check distribution of BodyRegion across splits
            body_region_dist = pd.crosstab(df_with_splits['BodyRegion'], df_with_splits['split'], normalize='index')
            print("BodyRegion distribution across splits (proportions):")
            print(body_region_dist.round(3))
            
            # Show findings distribution if available
            findings_binary_cols = [col for col in df_with_splits.columns if col.startswith('has_finding_')]
            if findings_binary_cols:
                print(f"\nFindings distribution by split (top 5 findings per split):")
                for split in ['train', 'validation', 'test']:
                    print(f"\n{split.upper()}:")
                    split_df = df_with_splits[df_with_splits['split'] == split]
                    # Calculate findings counts for this split
                    finding_counts = []
                    for col in findings_binary_cols:
                        count = split_df[col].sum()
                        if count > 0:
                            finding_name = col.replace('has_finding_', '')
                            pct = count / len(split_df) * 100
                            finding_counts.append((finding_name, count, pct))
                    
                    # Sort by count and show top 5
                    finding_counts.sort(key=lambda x: x[1], reverse=True)
                    for finding_name, count, pct in finding_counts[:5]:
                        print(f"  {finding_name}: {count} ({pct:.1f}%)")
            
            # Show abnormality distribution if available
            abnormality_cols = [col for col in df_with_splits.columns if col.startswith('has_') and not col.startswith('has_finding_')]
            if abnormality_cols:
                print(f"\nAbnormality distribution by split (top 5 abnormalities per split):")
                for split in ['train', 'validation', 'test']:
                    print(f"\n{split.upper()}:")
                    split_df = df_with_splits[df_with_splits['split'] == split]
                    # Calculate abnormality counts for this split
                    abnorm_counts = []
                    for col in abnormality_cols:
                        count = split_df[col].sum()
                        if count > 0:
                            abnorm_name = col.replace('has_', '')
                            pct = count / len(split_df) * 100
                            abnorm_counts.append((abnorm_name, count, pct))
                    
                    # Sort by count and show top 5
                    abnorm_counts.sort(key=lambda x: x[1], reverse=True)
                    for abnorm_name, count, pct in abnorm_counts[:5]:
                        print(f"  {abnorm_name}: {count} ({pct:.1f}%)")
            
        except Exception as e:
            print(f"Could not calculate stratification quality: {e}")
    
    # Clean up temporary columns - only if they exist
    columns_to_drop = []
    for col in ['stratification_tuple']:
        if col in df_with_splits.columns:
            columns_to_drop.append(col)
    
    # Optionally clean up the binary findings columns (has_finding_*) and abnormality columns (has_*) 
    # Keep them if requested for histogram creation or analysis
    if not keep_binary_columns:
        findings_cols_to_drop = [col for col in df_with_splits.columns if col.startswith('has_finding_')]
        abnormality_cols_to_drop = [col for col in df_with_splits.columns if col.startswith('has_') and not col.startswith('has_finding_')]
        columns_to_drop.extend(findings_cols_to_drop)
        columns_to_drop.extend(abnormality_cols_to_drop)
        print("Binary columns will be removed from final output for cleaner CSV")
    else:
        print("Binary columns will be kept in final output for histogram creation and analysis")
    
    # Keep important abnormality information for analysis if we want it
    # (in this case, we'll drop all to keep the output clean)
    
    if columns_to_drop:
        df_with_splits = df_with_splits.drop(columns_to_drop, axis=1)
        print(f"Cleaned up temporary columns: {columns_to_drop}")
    
    return df_with_splits

def main():
    parser = argparse.ArgumentParser(description='Create dataset splits with optional abnormality stratification')
    parser.add_argument('input_file', help='Input CSV file path')
    parser.add_argument('--output_file', '-o', help='Output CSV file path (default: adds _with_splits suffix)')
    parser.add_argument('--abnormality_file', '-a', help='Optional CSV file with abnormality data (columns: file_path, organ, abnormality, exists)')
    parser.add_argument('--filenames_file', '-f', help='Optional text file containing valid filenames (one per line) to filter the dataset')
    parser.add_argument('--test_size', type=float, default=0.10, help='Test set size (default: 0.10)')
    parser.add_argument('--val_size', type=float, default=0.15, help='Validation set size (default: 0.15)')
    parser.add_argument('--random_state', type=int, default=42, help='Random state for reproducibility (default: 42)')
    parser.add_argument('--min_findings_density', type=float, default=0.10, 
                       help='Minimum global density for findings columns to be considered for stratification (default: 0.10)')
    parser.add_argument('--min_abnormality_density', type=float, default=0.05,
                       help='Minimum density for abnormalities to be considered for stratification (default: 0.05)')
    parser.add_argument('--schema_file', '-s', help='Optional YAML schema file to filter abnormalities (only abnormalities mentioned in schema will be considered)')
    parser.add_argument('--create_histogram', action='store_true',
                       help='Create and display histogram of findings distribution across splits')
    parser.add_argument('--create_abnormality_histogram', action='store_true',
                       help='Create and display histogram of abnormality distribution across splits')
    parser.add_argument('--create_abnormality_correlation', action='store_true',
                       help='Create and display correlation matrix showing abnormality co-occurrences')
    parser.add_argument('--plot_output_dir', help='Directory to save histogram plots (optional)')
    
    args = parser.parse_args()
    
    # Read the dataset
    print(f"Reading dataset from: {args.input_file}")
    df = pd.read_csv(args.input_file)
    
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    # Verify required columns exist
    required_cols = ['Report', 'PatientID', 'AccessionNumber', 'BodyRegion']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    # Check for existing split column
    if 'split' in df.columns:
        print("Warning: 'split' column already exists and will be overwritten")
    
    # Determine if we need to keep binary columns for histogram creation
    keep_binary_cols = args.create_histogram or args.create_abnormality_histogram
    
    # Create splits
    df_with_splits = create_stratified_splits(
        df, 
        test_size=args.test_size, 
        val_size=args.val_size, 
        random_state=args.random_state,
        min_findings_density=args.min_findings_density,
        abnormality_file=args.abnormality_file,
        min_abnormality_density=args.min_abnormality_density,
        schema_file=args.schema_file,
        filenames_file=args.filenames_file,
        keep_binary_columns=keep_binary_cols
    )
    
    # Determine output file path
    if args.output_file:
        output_path = args.output_file
    else:
        base_name = os.path.splitext(args.input_file)[0]
        output_path = f"{base_name}_with_splits.csv"
    
    # Save results
    print(f"\nSaving results to: {output_path}")
    df_with_splits.to_csv(output_path, index=False)
    # save also the different identifiers list
    df_with_splits.query('split == "train"').example_id.to_csv("train_example_ids.txt",header=None,index=False)
    df_with_splits.query('split == "validation"').example_id.to_csv("validation_example_ids.txt",header=None,index=False)
    df_with_splits.query('split == "test"').example_id.to_csv("test_example_ids.txt",header=None,index=False)
    
    df_with_splits.query('split == "train"')['nii_file'].to_csv("train_filenames.txt",header=None,index=False)
    df_with_splits.query('split == "validation"')['nii_file'].to_csv("validation_filenames.txt",header=None,index=False)
    df_with_splits.query('split == "test"')['nii_file'].to_csv("test_filenames.txt",header=None,index=False)
    
    # Create histogram if requested
    if args.create_histogram:
        try:
            create_findings_histogram(df_with_splits, args.plot_output_dir)
        except ImportError as e:
            print(f"Cannot create histogram: {e}")
            print("Install matplotlib and seaborn: pip install matplotlib seaborn")
        except Exception as e:
            print(f"Error creating histogram: {e}")
    
    # Create abnormality histogram if requested
    if args.create_abnormality_histogram:
        try:
            create_abnormality_histogram(df_with_splits=df_with_splits, output_dir=args.plot_output_dir)
        except ImportError as e:
            print(f"Cannot create abnormality histogram: {e}")
            print("Install matplotlib and seaborn: pip install matplotlib seaborn")
        except Exception as e:
            print(f"Error creating abnormality histogram: {e}")
    
    # Create abnormality correlation matrix if requested
    if args.create_abnormality_correlation:
        try:
            # Use original abnormality file if available, otherwise use merged df
            if args.abnormality_file:
                # This is just checking if file exists - the actual correlation matrix creation
                # would need to be implemented separately
                pass
        except ImportError as e:
            print(f"Cannot create abnormality correlation matrix: {e}")
            print("Install matplotlib and seaborn: pip install matplotlib seaborn")
        except Exception as e:
            print(f"Error creating abnormality correlation matrix: {e}")
    
    # Final verification
    print(f"\nFinal verification:")
    print(f"Total records: {len(df_with_splits)}")
    print(f"Records with splits assigned: {df_with_splits['split'].notna().sum()}")
    
    # Check that groups are not split across different splits
    group_cols = ['Report', 'PatientID', 'AccessionNumber']
    group_split_check = df_with_splits.groupby(group_cols)['split'].nunique()
    split_groups = group_split_check[group_split_check > 1]
    
    if len(split_groups) > 0:
        print(f"WARNING: {len(split_groups)} groups have records in multiple splits!")
        print("This should not happen. First few examples:")
        print(split_groups.head())
    else:
        print("✓ All groups have records in only one split")
    
    print("\nScript completed successfully!")

if __name__ == "__main__":
    main()