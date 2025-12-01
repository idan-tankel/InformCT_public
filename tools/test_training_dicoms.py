# read all the files that the model came out to eventuallyimport glob
import os
import glob
import pydicom
import pandas as pd

def read_series_information_from_path(path):
    if os.path.isdir(path):
        mid_slice = os.listdir(path)[len(os.listdir(path)) // 2]
        f = os.path.join(path,mid_slice)
    elif os.path.isfile(path):
        f = path
    ds = pydicom.dcmread(f,stop_before_pixels=True)
    return ds.SeriesDescription



def main():
    with open("kidney_dicoms.txt") as f:
        dicom_dirs = f.readlines()
    dicom_dirs = [f.strip() for f in dicom_dirs]
    dicom_dirs = [f for f in dicom_dirs if os.path.exists(f)]
    results = []
    for dir in dicom_dirs:
        # a dir represent a single dicom series, and each file within it is a slice
        result = read_series_information_from_path(dir)
        results.append(result)
    # now some statistics
    series_descriptions = pd.Series(results)
    description_counts = series_descriptions.value_counts()
    print(description_counts)
        
        
if __name__ == '__main__':
    main()
