#import merlin
#from core.integrations.visual_question_answering.merlin_vlm import query_image_with_questions
import sys
sys.path.insert(0, ".")

from core.integrations.visual_question_answering.CTAbdomenVLM import MerlinCTAbdomenVLM
import argparse
from pathlib import Path
import os
import pandas as pd
import json
import nibabel as nib
import json
from tqdm import tqdm

def validate_nii_file(file_path):
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"The file {file_path} does not exist.")
    try:
        return nib.load(file_path)
    except Exception as e:
        raise ValueError(f"Failed to load NIfTI file: {e}")

def file_or_list(file_path):
    if os.path.isfile(file_path):
        try:
            with open(file_path, 'r') as file:
                files = file.readlines()
                files = [file.strip() for file in files]
                return files
        except UnicodeDecodeError:
            # try to load the file as a nifti image 
            # later on
            # for now just pass the path
            if os.path.exists(file_path) and (file_path.endswith(".nii") or file_path.endswith(".nii.gz")):
                return [file_path]
            else:
                raise UnicodeDecodeError(f"Failed to read file {file_path}")

def arg_parser():
    parser = argparse.ArgumentParser(description="Process some questions and a NIfTI file.")
    parser.add_argument("-i",'--nii_file', type=str, help='Path to the NIfTI file; or to index of files under filenames.txt')
    parser.add_argument("-f", '--patient_info', type=str, default=None, help='Path to the file containing patient information')
    parser.add_argument("-p",'--prompts_path', type=str, help='Path to the file containing categories to match the VLM')
    parser.add_argument("-o", '--output_folder', type=str, help='Path to the output folder')
    return parser.parse_args()

def main():
    args = arg_parser()

    # IAMGE FILES:
    files = file_or_list(args.nii_file)

    # check files
    valid_files = []
    for file in tqdm(files, desc="Validating NIfTI files"):
        try:
            validate_nii_file(file)
            valid_files.append(file)
        except Exception as e:
            print(f"Failed to validate file {file}: {e}")
    
    files = valid_files
    print(f"Validated {len(files)} NIfTI files")

    # LABLES:
    with open(args.prompts_path, 'r') as file:
        labels = file.readlines()
        labels = [label.strip() for label in labels]

    WITH_PATIENT_INFO = True #False # True # 

    # PATIENT INFO: (load csv)
    # if WITH_PATIENT_INFO and args.patient_info:
    #     if not os.path.isfile(args.patient_info):
    #         raise FileNotFoundError(f"The file {args.patient_info} does not exist.")
        # gt_reponses = pd.read_csv(args.patient_info)
        # # get column raw_responses
        # gt_reponses = gt_reponses["raw_response"].tolist()
        # # convert str starting with ```json ... ``` to dict
        # gt_reponses = [json.loads(response.replace("```json", "").replace("```", "")) for response in gt_reponses]
        # # get the "age" key
        # patient_info = [response["age"] for response in gt_reponses]
    if WITH_PATIENT_INFO:
        basefile = args.patient_info 
        age_file = basefile.format("age") # age is a json file:
        #age_file = pd.read_json(age_file)
        # read the age file:
        with open(age_file, 'r') as file:
            age_info = json.load(file)
        # read the risk file:
        with open(basefile.format("risk"), 'r') as file:
            risk_info = json.load(file)
    else:
        age_info, risk_info = None, None

    # MODEL:
    model = MerlinCTAbdomenVLM()
    model.load_model()
    model.set_heyparams(batch_size=4, num_workers=8)
    
    
    # version 1: with patient info:
    if WITH_PATIENT_INFO:
        itm_results = []
        for i, file in enumerate(files):
            info_str = f"### Patient age is: {age_info[file]} ### Patient risk is: {risk_info[file]}"
            labels_plus_patient_info = [label+info_str for label in labels]
            itm_results_plus_age = model.image_text_matching([file], labels_plus_patient_info)
            # remove patient info from the labels
            for item in itm_results_plus_age:
                item["original_text"] = item["text"]
                item["text"] = item["text"].split("###")[0]
            itm_results.extend(itm_results_plus_age)
    # version 2: without patient info:
    else:
        itm_results = model.image_text_matching(files, labels)
    
    results = []
    for file in files:
        file_itm_resulsts = [itm_result for itm_result in itm_results if itm_result["image"] == file]
        max_score_index = file_itm_resulsts.index(max(file_itm_resulsts, key=lambda x: x["similarity"]))
        max_score_answer = file_itm_resulsts[max_score_index]
        results.append(
            {
                "file_path": file,
                "prediction": max_score_answer["text"],
                "score": str(max_score_answer["similarity"]),
                "similarities": ",".join([str(itm_result["similarity"]) for itm_result in file_itm_resulsts]),
                "labels_file": args.prompts_path,
                "original_text": max_score_answer["original_text"] if "original_text" in max_score_answer else None,
            }
        )

    basename_files = os.path.basename(args.nii_file).replace(".txt","")
    basename_prompt = os.path.basename(args.prompts_path).replace(".txt","")
    output_file_path = os.path.join(args.output_folder, f"{basename_files}_{basename_prompt}.json")
    os.makedirs(Path(args.output_folder),exist_ok=True)
    with open(output_file_path, 'w') as output_file:
        json.dump(results, output_file, indent=4)
    
    print(f"Output written to {output_file_path}")
    
if __name__ == "__main__":
    main()