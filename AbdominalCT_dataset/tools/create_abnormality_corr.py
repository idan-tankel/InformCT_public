import pandas as pd
import numpy as np
import seaborn as sns
import os
import argparse


import matplotlib.pyplot as plt

def main():
    parser = argparse.ArgumentParser(description='Create abnormality correlation matrix from CSV file')
    parser.add_argument('abnormalities_file', help='Path to the abnormalities CSV file')
    parser.add_argument('--output-dir', '-o', help='Output directory for saving the plot', default=None)
    
    args = parser.parse_args()
    
    # Load the CSV file
    try:
        abnormalities_df = pd.read_csv(args.abnormalities_file)
        print(f"Loaded {len(abnormalities_df)} records from {args.abnormalities_file}")
    except Exception as e:
        print(f"Error loading CSV file: {e}")
        return
    
    # Create the correlation matrix
    create_abnormality_correlation_matrix(abnormalities_df, args.output_dir)


def create_abnormality_correlation_matrix(abnormalities_df, output_dir=None) -> None:
    """
    Create a 2D correlation matrix showing co-occurrence of different abnormalities.
    
    Args:
        df_with_splits: DataFrame with splits and abnormality column
        output_dir: Directory to save the plot (optional)
    """
    if 'abnormality' not in abnormalities_df.columns:
        print("No abnormality column found for correlation matrix creation.")
        return
    
    print(f"\nCreating abnormality correlation matrix...")
    
    # Filter out 'none' abnormalities
    df_filtered = abnormalities_df[
        (abnormalities_df['abnormality'].notna()) & 
        (abnormalities_df['abnormality'] != 'none') &
        (abnormalities_df['exists'] == 1.0)  # Ensure to cacluclate positive rows
    ].copy()
    
    if len(df_filtered) == 0:
        print("No abnormalities found (all are 'none').")
        return
    
    # Determine filename column
    filename_column = None
    if 'nii_file' in df_filtered.columns:
        filename_column = 'nii_file'
    elif 'file_name' in df_filtered.columns:
        filename_column = 'file_name'
    else:
        print("Warning: Neither 'nii_file' nor 'file_name' column found. Using record count instead of unique files.")
        filename_column = None
    
    # Get all unique abnormalities and their frequencies per unique file
    if filename_column:
        # Count unique files that have each abnormality
        abnorm_counts = df_filtered.groupby(filename_column)['abnormality'].apply(lambda x: x.iloc[0] if len(x) > 0 else None).value_counts()
        total_records = df_filtered[filename_column].nunique()
        print(f"\nAll abnormalities found: {len(abnorm_counts)}")
        print(f"Total unique files with abnormalities: {total_records}")
    else:
        # Fallback to original method
        abnorm_counts = df_filtered['abnormality'].value_counts()
        total_records = len(df_filtered)
        print(f"\nAll abnormalities found: {len(abnorm_counts)}")
        print(f"Total records with abnormalities: {total_records}")
    
    # Filter out rare abnormalities (less than 1% of total records or minimum 5 occurrences)
    min_frequency_threshold = max(5, int(total_records * 0.01))  # At least 5 occurrences or 1% of data
    
    frequent_abnormalities = abnorm_counts[abnorm_counts >= min_frequency_threshold]
    rare_abnormalities = abnorm_counts[abnorm_counts < min_frequency_threshold]
    
    print(f"Minimum frequency threshold: {min_frequency_threshold} occurrences")
    print(f"Frequent abnormalities (>= {min_frequency_threshold}): {len(frequent_abnormalities)}")
    print(f"Rare abnormalities (< {min_frequency_threshold}): {len(rare_abnormalities)} - excluded from correlation")
    
    if len(rare_abnormalities) > 0:
        print(f"\nExcluded rare abnormalities:")
        for abnorm, count in rare_abnormalities.head(10).items():
            percentage = (count / total_records) * 100
            print(f"  {abnorm}: {count} ({percentage:.1f}%)")
        if len(rare_abnormalities) > 10:
            print(f"  ... and {len(rare_abnormalities) - 10} more")
    
    # Use only frequent abnormalities
    all_abnormalities = frequent_abnormalities.index.tolist()
    
    print(f"\nUsing {len(all_abnormalities)} frequent abnormalities for correlation matrix:")
    for abnorm, count in frequent_abnormalities.head(15).items():
        percentage = (count / total_records) * 100
        print(f"  {abnorm}: {count} ({percentage:.1f}%)")
    if len(frequent_abnormalities) > 15:
        print(f"  ... and {len(frequent_abnormalities) - 15} more")
    
    # Filter the dataframe to only include frequent abnormalities
    df_filtered = df_filtered[df_filtered['abnormality'].isin(all_abnormalities)].copy()
    
    # Create binary matrix for each abnormality
    if filename_column:
        # Group by filename and create binary matrix based on unique files
        binary_df = df_filtered.groupby(filename_column)['abnormality'].apply(
            lambda x: pd.Series({abnorm: 1 for abnorm in x.unique()})
        ).unstack(fill_value=0)
        
        # Ensure we have all abnormalities as columns
        for abnorm in all_abnormalities:
            if abnorm not in binary_df.columns:
                binary_df[abnorm] = 0
        
        # Keep only the abnormalities we want and in the right order
        binary_df = binary_df[all_abnormalities]
    else:
        # Fallback to original method for records
        abnorm_series = df_filtered['abnormality']
        binary_df = pd.get_dummies(abnorm_series, prefix='', prefix_sep='')
        # Ensure we only keep the abnormalities we want (in case get_dummies creates extra columns)
        binary_df = binary_df[all_abnormalities]
    
    # Calculate correlation matrix
    correlation_matrix = binary_df.corr()
    
    # Create the heatmap
    plt.figure(figsize=(14, 12))
    
    # Create a mask for the upper triangle (optional, for cleaner look)
    mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
    
    # Create heatmap
    sns.heatmap(correlation_matrix, 
                mask=mask,
                annot=True, 
                cmap='RdBu_r',  # Red-Blue colormap (red=positive correlation, blue=negative)
                center=0,
                square=True,
                linewidths=0.5,
                cbar_kws={"shrink": 0.8},
                fmt='.2f')
    
    plt.title('Abnormality Co-occurrence Correlation Matrix\n(1 = Perfect Co-occurrence, 0 = Independent, -1 = Mutually Exclusive)', 
              fontsize=14, fontweight='bold', pad=20)
    plt.xlabel('Abnormalities', fontsize=12, fontweight='bold')
    plt.ylabel('Abnormalities', fontsize=12, fontweight='bold')
    
    # Rotate labels for better readability
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save plot if output directory provided
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        plot_path = os.path.join(output_dir, 'abnormality_correlation_matrix.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"Correlation matrix saved to: {plot_path}")
    
    # Show plot
    plt.show()
    
    # Print summary statistics
    print(f"\nAbnormality correlation summary:")
    print(f"Matrix shape: {correlation_matrix.shape}")
    print(f"Number of records analyzed: {len(binary_df)}")
    
    # Find strongest positive correlations (excluding diagonal)
    corr_pairs = []
    for i in range(len(correlation_matrix.columns)):
        for j in range(i+1, len(correlation_matrix.columns)):
            abnorm1 = correlation_matrix.columns[i]
            abnorm2 = correlation_matrix.columns[j]
            corr_value = correlation_matrix.iloc[i, j]
            if not np.isnan(corr_value):
                corr_pairs.append((abnorm1, abnorm2, corr_value))
    
    # Sort by correlation strength
    corr_pairs.sort(key=lambda x: abs(x[2]), reverse=True)
    
    print(f"\nTop 10 strongest correlations:")
    for abnorm1, abnorm2, corr in corr_pairs[:10]:
        direction = "positive" if corr > 0 else "negative"
        print(f"  {abnorm1} ↔ {abnorm2}: {corr:.3f} ({direction})")
    
    # Show abnormality frequencies
    print(f"\nAbnormality frequencies in dataset:")
    freq_series = binary_df.sum().sort_values(ascending=False)
    total_cases = len(binary_df)
    
    for abnorm, count in freq_series.items():
        percentage = (count / total_cases) * 100
        print(f"  {abnorm}: {count}/{total_cases} ({percentage:.1f}%)")
    
    return correlation_matrix


if __name__ == "__main__":
    main()