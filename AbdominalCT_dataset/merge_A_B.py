# make values A and B to "A or B"
import pandas as pd
from argparse import ArgumentParser


parser = ArgumentParser()
parser.add_argument("--input-csv", type=str, required=True, help="Path to input CSV file")
parser.add_argument("--output-csv", type=str, required=True, help="Path to output CSV file")
parser.add_argument("--A", type=str, required=True, help="First abnormality to merge")
parser.add_argument("--B", type=str, required=True, help="Second abnormality to merge")
parser.add_argument("--supercat-name", type=str, default=None, help="Name for the merged abnormality category")
args = parser.parse_args()

data = pd.read_csv(args.input_csv)

A = args.A
B = args.B

# Validate that A and B are in the abnormality column
abnormalities = data["abnormality"].unique()
if A not in abnormalities:
    raise ValueError(f"Abnormality '{A}' not found in data. Available: {abnormalities}")
if B not in abnormalities:  
    raise ValueError(f"Abnormality '{B}' not found in data. Available: {abnormalities}")
# first of all change the vlaue of the abnormality column

supercat_name = f"{A} or {B}"

if args.supercat_name:
    supercat_name = args.supercat_name

data["abnormality"] = data["abnormality"].replace(A, supercat_name)
data["abnormality"] = data["abnormality"].replace(B, supercat_name)
# then change the value of the exists column to be the max() of the possible two values of exists
all_other_columns_than_exists = data.columns.drop("exists").to_list()
res = data.groupby(all_other_columns_than_exists)[data.columns].agg({"exists":"max"})
res.reset_index().to_csv(args.output_csv, index=False)