import pandas as pd
import argparse
df = pd.read_csv("/home/idan/IncidentalFindings-RAG-VLM/assets/synthetic_ground_truth_10_02_25/synthesized_ground_truth_lung.csv")
df.groupby("ground_truth")
for name, group in df.groupby("ground_truth"):
    file_paths = group['file_path'].tolist()
    safe_name = "".join(c if c.isalnum() else "_" for c in name)
    with open(f"{safe_name}_files.txt", 'w') as f:
        for path in file_paths:
            f.write(f"{path}\n")