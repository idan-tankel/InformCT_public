from datasets import load_dataset
import torch
import numpy as np
import os
from typing import List
from monai.data import DataLoader, Dataset, list_data_collate
from monai.transforms import (
    LoadImaged,
    EnsureChannelFirstd,
    Orientationd,
    Spacingd,
    ScaleIntensityRanged,
    ToTensord,
    Compose
)

# Load HF dataset
csv_path = "/shared-data6/Abdominal_CT/Datasets/CT_ABDOMEN/metadata/with_parsed_reports_version_25_05.csv"
hf_dataset = load_dataset("csv", data_files=csv_path)["train"]

# Filter out rows with None values in nii_file
data_dicts = []
for item in hf_dataset:
    if item["nii_file"] and item["nii_file"] != 'nan.nii' and os.path.exists(item["nii_file"]):
        data_dict = {"image": item["nii_file"]}
        data_dicts.append(data_dict)

# Define MONAI transforms
transforms = Compose([
    LoadImaged(keys=["image"]),
    EnsureChannelFirstd(keys=["image"]),
    Orientationd(keys=["image"], axcodes="RAS"),
    Spacingd(keys=["image"], pixdim=(1.5, 1.5, 2.0), mode=("bilinear")),
    ScaleIntensityRanged(
        keys=["image"], 
        a_min=-1000, 
        a_max=500, 
        b_min=0.0, 
        b_max=1.0, 
        clip=True
    ),
    ToTensord(keys=["image"])
])

# Create a MONAI Dataset (no need for custom wrapper)
dataset = Dataset(data=data_dicts, transform=transforms)

# Create MONAI DataLoader
dataloader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=True,
    num_workers=4,
    pin_memory=torch.cuda.is_available(),
    collate_fn=list_data_collate
)

# Test the dataloader
for batch in dataloader:
    print(f"Batch image shape: {batch['image'].shape}")
    print("Other keys in batch:", [k for k in batch.keys() if k != "image"])
    if "label" in batch:
        print(f"Batch label: {batch['label']}")
    break