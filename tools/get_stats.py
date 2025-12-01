import os
import json
import argparse
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score
import warnings

def extract_json_files(results_dir):
    json_files = []
    for root, _, files in os.walk(results_dir):
        for file in files:
            if file == 'output.json':
                json_files.append(os.path.join(root, file))
    return json_files

def get_json_data(json_files):
    data = []
    for file in json_files:
        with open(file, 'r') as f:
            json_data = json.load(f)
            data.append({
                'imaging_feature_type': json_data.get('imaging_feature_type'),
                'file_path': json_data.get('file_path'),
                'final_decision': json_data.get('final_decision')
            })
    return data

def load_csv_file(csv_file_path):
    return pd.read_csv(csv_file_path)

def match_risk_predictions_to_gt(pred_json_data: list, gt_csv_data: pd.DataFrame):
    """
    perpare a df where file_path that exists in both json and csv contains the following info:
    risk level, final_decision, (from json), and organ and text from csv
    keep all rows in csv where "path" exsit as "file_path" in json
    """
    pred_df = pd.DataFrame(pred_json_data)
    if 'path_nii' in pred_df.columns:
        pred_df.rename(columns={"path_nii": "file_path"}, inplace=True)   
    gt_df = gt_csv_data
    merged_df = pd.merge(gt_df, pred_df, left_on='file_path', right_on='file_path', how='inner')
    merged_df = merged_df.dropna(subset=["decision_tree_path", "decision_path"], how="any")
    return merged_df

def parse_path(tree_path: str):
    """
    Parse the path to extract the organ and text
    """
    if tree_path == "":
        return tree_path
    nodes_in_path = tree_path.split(';')
    leaf = nodes_in_path[-1]
    if leaf == '':
        leaf = nodes_in_path[-2]
    # remove space from start and end:
    leaf = leaf.strip()
    return leaf

def calc_stats(correct_items: pd.Series,predictions: pd.Series, ground_truths: pd.Series):
    """
    Calculate the following statistics:
    """

    TP = correct_items.sum()
    FP = len(correct_items) - TP
    total = len(correct_items)
    acc = TP / total
    # calc F1 score:
    precision = TP / (TP + FP)
    recall = TP / total
    f1 = 2 * (precision * recall) / (precision + recall)
    # calculate the f1 base on scikit-learn functions
    f1 = f1_score(matched_data['prediction_leaf'], matched_data['ground_truth_leaf'], average='weighted')
    
    stats = {
        'TP': TP,
        'total': total,
        'acc': acc,
       'f1': f1
    }

    return stats
 

def parse_args():
    parser = argparse.ArgumentParser(description="Get stats from JSON and CSV files")
    warnings.warn(
        "This utility is deprecated. Please use results_analysis_postprocess_with_Gt instead: "
        "tools/results_analysis_postprocess_with_gt.py",
        DeprecationWarning,
        stacklevel=2
    )
    parser.add_argument('-r', "--results", 
                        type=str, 
                        default='outputs/merlin_baseline/files_filenames_ANEURYSM_filenames_short.txt.json',
                        help="Path to the directory containing the JSON files")
    parser.add_argument('-g', "--gt_csv", 
                        type=str, 
                        default='files/filenames/ANEURYSM/filenames_gt.csv', # 'files/filenames/ANEURYSM/path_organ_text.csv',
                        help="Path to the CSV file containing the data")
    return parser.parse_args()

if __name__ == "__main__":
    """
    # Example usage from the command line:
    # To use a directory containing JSON files:
    # python playground/get_stats.py -r /path/to/your/results/
    
    # To use a single JSON file:
    # python playground/get_stats.py -r outputs/merlin_baseline/files_filenames_ANEURYSM_filenames_short.txt.json
    """

    args = parse_args()
    results = args.results
    if os.path.isdir(results):
        json_files = extract_json_files(results)
        pred_json_data = get_json_data(json_files)
        pred_dirname = results
        pred_basenmae = ''
    else:
        json_file_path = results
        with open(json_file_path, 'r') as f:
            pred_json_data = json.load(f)
        pred_dirname = os.path.dirname(json_file_path)
        pred_basenmae = os.path.splitext(os.path.basename(json_file_path))[0].split('.')[0]

    gt_csv_file_path = args.gt_csv

    OUTPUT_FILE = os.path.join(pred_dirname, f"{pred_basenmae}_stats.csv")
    
    # OPTION 1: from our model
    #json_files = extract_json_files(RESULTS_DIR)
    #json_data = get_json_data(json_files)
    # OPTION 2: from a single file
    # with open(json_file_path, 'r') as f:
    #     json_data = json.load(f)
    
    # Example CSV file path
    gt_csv_data = load_csv_file(gt_csv_file_path)
    
    # Print the extracted JSON data and CSV data
    #print("Extracted JSON Data:", pred_json_data)
    #print("Loaded CSV Data:", gt_csv_data)

    matched_data = match_risk_predictions_to_gt(pred_json_data, gt_csv_data)
    print(f"Matched data: {len(matched_data)} rows")


    # 
    matched_data['correct_path'] = matched_data['decision_tree_path'].apply(lambda x:x.strip()) == matched_data['decision_path'].apply(lambda x:x.strip().replace("'", "").replace("\"", ""))
    matched_data['prediction_leaf'] = matched_data['decision_path'].apply(parse_path)
    # matched_data["prediction_risk_level"] = matched_data['background_risk']
    matched_data['ground_truth_risk_level'] = matched_data['risk level']
    # matched_data['prediction_imaging_features'] = matched_data['imaging_feature_type']
    # matched_data['ground_truth_imaging_features'] = matched_data['ground_truth'].apply(lambda x: next((match for match in ['benign', 'flash-filling', 'suspicious'] if match in x.lower()), None))
    matched_data['ground_truth_leaf'] = matched_data['decision_tree_path'].apply(parse_path)
    matched_data['correct_leaf'] = matched_data['prediction_leaf'].apply(lambda x:x.strip()) == matched_data['ground_truth_leaf'].apply(lambda x:x.strip())
    # matched_data['correct_imaging_feature'] = matched_data['ground_truth_imaging_features'] == matched_data['prediction_imaging_features']
    # matched_data['correct_risk_level'] = matched_data['ground_truth_risk_level'] == matched_data['prediction_risk_level']
    # Calculate the statistics
    stats_path = calc_stats(matched_data['correct_path'], predictions=matched_data['decision_tree_path'].apply(lambda x:x.strip()), ground_truths=matched_data['decision_path'].apply(lambda x:x.strip().replace("'", "").replace("\"", "")))
    stats_leaf = calc_stats(matched_data['correct_leaf'],predictions=matched_data['prediction_leaf'].apply(lambda x:x.strip()),ground_truths=matched_data['ground_truth_leaf'].apply(lambda x:x.strip()))
    # stats_imaging_features = calc_stats(matched_data['correct_imaging_feature'])
    # stats_risk_level = calc_stats(matched_data["correct_risk_level"])
    
    stats = {}
    bias_predictions = matched_data['prediction_leaf'].apply(lambda x:x.strip()).value_counts().to_string()
    data_distribution = matched_data['ground_truth_leaf'].apply(lambda x:x.strip()).value_counts().to_string()
    stats.update({"bias": bias_predictions})
    stats.update({"data_distribution": data_distribution})
    # add 'path' to key
    for k, v in stats_path.items():
        stats[f"path_{k}"] = v
    # add 'leaf' to key
    for k, v in stats_leaf.items():
        stats[f"leaf_{k}"] = v
    
    # for k,v in stats_imaging_features.items():
    #     stats["imaging_feature_" + k ] = v
    
    # for k,v in stats_risk_level.items():
    #     stats["risk_level_"+k] = v
    # Print the stats
    print("Statistics:")
    print(stats)
    
    # Save the matched data to a CSV file
    matched_data.to_csv(OUTPUT_FILE, index=False)
    print(f"Matched data saved to {OUTPUT_FILE}")

    # Save the stats to a JSON file
    stats_output = OUTPUT_FILE.replace(".csv", ".json")
    with open(stats_output, 'w') as f:
        json.dump({k: int(v) if isinstance(v, (np.integer, np.int64)) else v for k, v in stats.items()}, f)
    print(f"Stats saved to {stats_output}")

