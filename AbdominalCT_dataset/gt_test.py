import pandas as pd
import argparse
from sklearn.metrics import classification_report, confusion_matrix
import json

def analyze_organ_findings(bottom_ups_file, bottom_up_top_down_file, output_prefix="analysis"):
    # Load data
    bottom_ups = pd.read_csv(bottom_ups_file)
    df = pd.read_csv(bottom_up_top_down_file)
    
    # Merge datasets
    results = df.merge(bottom_ups, on="nii_file", how="inner")
    
    # Get all unique organs
    organs = results['organ'].unique()
    
    statistics = {}
    
    for organ in organs:
        print(f"\nAnalyzing organ: {organ}")
        
        # Filter for current organ
        organ_data = results[results['organ'] == organ].copy()
        
        if organ_data.empty:
            continue
            
        # Create organ_finding_is_there column
        organ_data[f"{organ}_finding_is_there"] = organ_data[
            [c for c in organ_data.columns if c.startswith("parsed_response")]
        ].any(axis=1)
        
        # Check if ground truth column exists
        gt_column = f"{organ}_abnormality_exists"
        if gt_column not in organ_data.columns:
            print(f"Warning: Ground truth column '{gt_column}' not found for {organ}")
            continue
        
        # Calculate statistics
        predictions = organ_data[f"{organ}_finding_is_there"]
        ground_truth = organ_data[gt_column]
        
        # Correlation
        correlation = predictions.corr(ground_truth)
        
        # Classification metrics
        report = classification_report(ground_truth, predictions, output_dict=True)
        conf_matrix = confusion_matrix(ground_truth, predictions)
        
        statistics[organ] = {
            "correlation": correlation,
            "classification_report": report,
            "confusion_matrix": conf_matrix.tolist(),
            "total_samples": len(organ_data)
        }
        
        print(f"Correlation: {correlation:.4f}")
        print(f"Total samples: {len(organ_data)}")
        
        # Save organ-specific results
        view_columns = ['organ', 'abnormality_name', f"{organ}_finding_is_there", 'nii_file'] + \
                      [c for c in organ_data.columns if c.startswith('parsed_response')]
        
        organ_data[view_columns].to_json(
            f"{output_prefix}_{organ}.json", 
            orient="records", 
            indent=4
        )
    
    # Save overall statistics
    with open(f"{output_prefix}_statistics.json", 'w') as f:
        json.dump(statistics, f, indent=4, default=str)
    
    return statistics

def main():
    parser = argparse.ArgumentParser(description='Analyze organ findings correlation')
    parser.add_argument('--bottom_ups', required=True, help='Path to bottom ups CSV file')
    parser.add_argument('--bottom_up_top_down', required=True, help='Path to bottom up top down CSV file')
    parser.add_argument('--output_prefix', default='analysis', help='Output file prefix')
    
    args = parser.parse_args()
    
    analyze_organ_findings(args.bottom_ups, args.bottom_up_top_down, args.output_prefix)

if __name__ == "__main__":
    main()