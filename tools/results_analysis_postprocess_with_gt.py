#!/usr/bin/env python3
import argparse
import os
import pandas as pd
import logging


import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description='Process medical imaging data with predictions, ground truth, metadata, and segmentations.'
    )
    
    parser.add_argument(
        '--predictions',
        type=str,
        required=True,
        help='Path to the predictions JSON file'
    )
    
    parser.add_argument(
        '--ground-truth-csv',
        type=str,
        required=True,
        help='Path to the ground truth CSV file'
    )
    
    parser.add_argument(
        '--metadata',
        type=str,
        required=True,
        help='Path to the metadata CSV file containing patient reports'
    )
    
    parser.add_argument(
        '--segmentations-index',
        type=str,
        required=False,
        help='Path to the segmentations index JSON file (pancreas_map.json) [optional]'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='.',
        help='Output directory for results (default: current directory)'
    )
    
    parser.add_argument(
        '--output-prefix',
        type=str,
        default='results',
        help='Prefix for output filenames (default: "results")'
    )
    
    return parser.parse_args()

def load_segmentations(segmentations_index_path):
    """Load and process segmentations index."""
    logger.info(f"Loading segmentations from {segmentations_index_path}")
    try:
        segmentation_data = pd.read_json(segmentations_index_path, orient="index")
        segmentations = segmentation_data.reset_index().rename(
            columns={"index": "path_nii", 0: "segmentation_path"}
        )
        return segmentations
    except Exception as e:
        logger.error(f"Failed to load segmentations: {e}")
        raise

def load_metadata(metadata_path):
    """Load and process metadata/reports."""
    logger.info(f"Loading metadata from {metadata_path}")
    try:
        reports = pd.read_csv(metadata_path)
        reports.rename(columns={"Report":"report","nii_file":"path_nii"},inplace=True)
        reports_short = reports[['path_nii', 'NormalizedPatientAgeYears', 'report']]
        return reports_short
    except Exception as e:
        logger.error(f"Failed to load metadata: {e}")
        raise

def load_predictions(predictions_path):
    """Load and process model predictions."""
    logger.info(f"Loading predictions from {predictions_path}")
    try:
        model_predictions = pd.read_json(predictions_path)
        model_predictions = model_predictions.rename(columns={"file_path": "path_nii"})
        predictions = model_predictions[['path_nii', 'decision_path', 'final_recommendation','lesion_size']]
        predictions = predictions.add_suffix("_pred")
        predictions = predictions.rename(columns={"path_nii_pred": "path_nii"})
        return predictions
    except Exception as e:
        logger.error(f"Failed to load predictions: {e}")
        raise

def load_ground_truth(ground_truth_path):
    """Load and process ground truth data."""
    logger.info(f"Loading ground truth from {ground_truth_path}")
    try:
        ground_truth = pd.read_csv(ground_truth_path)
        ground_truth = ground_truth.add_suffix("_gt")
        ground_truth = ground_truth.rename(columns={"file_path_gt": "path_nii"})
        # ground_truth_filtered = ground_truth[['path_nii', 'decision_tree_path_gt', 'patient_lesion_size_gt', 'PatientAge_gt']]
        return ground_truth
    except Exception as e:
        logger.error(f"Failed to load ground truth: {e}")
        raise





def create_confusion_matrix(y_true, y_pred, labels=None):
    """
    Create a confusion matrix from two pandas Series containing string labels.
    
    Parameters:
    -----------
    y_true : pandas.Series
        The ground truth labels.
    y_pred : pandas.Series
        The predicted labels.
    labels : list, optional
        The list of labels to include in the confusion matrix.
        If None, the unique values from both series will be used.
        
    Returns:
    --------
    pandas.DataFrame
        The confusion matrix as a DataFrame with proper labels.
    """
    # If labels are not provided, get unique values from both series
    if labels is None:
        labels = sorted(list(set(y_true.unique()) | set(y_pred.unique())))
    
    # Create the confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    
    # Convert to a DataFrame with proper labels
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    
    return cm_df

def plot_confusion_matrix(cm_df, figsize=(10, 8), cmap='Blues', annot=True):
    """
    Plot a confusion matrix with proper labels.
    
    Parameters:
    -----------
    cm_df : pandas.DataFrame
        The confusion matrix as a DataFrame with proper labels.
    figsize : tuple, optional
        The size of the figure.
    cmap : str, optional
        The colormap to use.
    annot : bool, optional
        Whether to annotate the cells with the counts.
        
    Returns:
    --------
    matplotlib.figure.Figure
        The figure containing the confusion matrix plot.
    """
    plt.figure(figsize=(30, 24))
    plt.tight_layout(pad=15.0)  # Add padding to prevent label cutoff
    ax = sns.heatmap(cm_df, annot=annot, fmt='d', cmap=cmap)
    
    # Set labels
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Ground Truth')
    ax.set_title('Confusion Matrix')
    
    return plt.gcf()



def main():
    """Main function to process all data and generate output files."""
    args = parse_arguments()
    
    # Create output directory if it doesn't exist
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load all data sources
    if args.segmentations_index:
        segmentations = load_segmentations(args.segmentations_index)
        logger.info(f"Loaded {len(segmentations)} segmentation records")
    
    reports_data = load_metadata(args.metadata)
    logger.info(f"Loaded {len(reports_data)} metadata records")
    
    predictions_data = load_predictions(args.predictions)
    logger.info(f"Loaded {len(predictions_data)} prediction records")
    
    ground_truth_data = load_ground_truth(args.ground_truth_csv)
    logger.info(f"Loaded {len(ground_truth_data)} ground truth records")
    
    # Merge data
    if args.segmentations_index:
        logger.info("Merging segmentations with reports")
        reports_and_segmentations = segmentations.merge(reports_data)
    else:
        reports_and_segmentations = reports_data
    
    logger.info("Merging with predictions")
    combined_data = predictions_data.merge(reports_and_segmentations)
    assert len(combined_data) > 0, "No matching records found after merging predictions with reports/segmentations."
    logger.info("Merging with ground truth")
    final_data = combined_data.merge(ground_truth_data)
    assert len(final_data) > 0, "No matching records found after merging all data sources."
    # Create confusion matrix
    # logger.info("Creating confusion matrix")
    confusion_mat = create_confusion_matrix(final_data['decision_path_pred'].astype(str), final_data['decision_tree_path_gt'].astype(str))

    # Plot and save confusion matrix
    fig = plot_confusion_matrix(confusion_mat)
    confusion_matrix_path = os.path.join(args.output_dir, f"{args.output_prefix}_confusion_matrix.png")
    fig.savefig(confusion_matrix_path)
    plt.close(fig)
    logger.info(f"Saved confusion matrix to {confusion_matrix_path}")
    # Save results
    output_json_path = os.path.join(args.output_dir, f"{args.output_prefix}.json")
    output_csv_path = os.path.join(args.output_dir, f"{args.output_prefix}.csv")
    logger.info(f"Saving results to {output_json_path}")
    final_data.to_json(output_json_path, indent=4, orient="records")
    
    logger.info(f"Saving results to {output_csv_path}")
    final_data.to_csv(output_csv_path, index=False)
    
    logger.info(f"Processing complete. Results saved to {args.output_dir}")
    logger.info(f"Total records in final dataset: {len(final_data)}")

if __name__ == "__main__":
    main()