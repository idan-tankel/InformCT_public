import sys
from pathlib import Path
import pandas as pd
import ast
import json
import nibabel as nib
from pydantic import BaseModel, Field, ValidationError,field_validator
from tqdm import tqdm
import os
from typing import List, Union
from langchain.output_parsers import RetryOutputParser
from langchain_core.exceptions import OutputParserException

# from langchain_core.output_parsers import JsonOutputParser

from langchain.output_parsers import PydanticOutputParser
from tqdm import tqdm
from langchain_core.prompts import PromptTemplate
# from langchain_core.pydantic_v2 import BaseModel, Field
from pydantic_core import InitErrorDetails, ErrorDetails
# https://python.langchain.com/docs/integrations/tools/python/
sys.path.insert(0, ".")
from core.utils.azure_openai_utils import get_token, RateLimitedAzureChatOpenAI, invoke_with_retry
from utils.config_helper import load_azure_config, setup_environment
from argparse import ArgumentParser

# Load Azure configuration
config = setup_environment()
APIM_KEY = config['APIM_KEY']
OPENAI_DEPLOYMENT_MODEL = config['OPENAI_DEPLOYMENT_MODEL']
OPENAI_AZURE_API_VERSION = config['OPENAI_AZURE_API_VERSION']




def parse_args():
    parser = ArgumentParser(description="Process input and output file paths.")
    parser.add_argument("-i", "--filenames",
                        type=str, 
                        help="Path to the filenames index for report locations")
    parser.add_argument("-r", "--reports",
                        type=str,
                        help="Path to the reports root; should have cols: nii_path, report; have default value")
                    
    parser.add_argument("-p", "--prompt", 
                        type=str, 
                        help="main prompt template")
    parser.add_argument("-d", "--decision-paths", 
                        type=str, 
                        help="Different prompts to match the output to")
    parser.add_argument("-t", "--decision-tree", 
                        type=str, 
                        help="decision tree with the background definitions")
    parser.add_argument("-o", "--output",
                        type=str,
                        help="Output where to store the decision tree",
                        default="output.json")
    parser.add_argument("--organ",
                        type=str,
                        help="Organ to match the output to",
                        default="liver")
    parser.add_argument("--save_interval",
                        type=int,
                        help="Save interval",
                        default=100)
    parser.add_argument("--validate-file-existance", action="store_true",help="check that the input files exists and loadable. Takes ~1m for 30K set")
    parser.add_argument("--finding-type", 
                        type=str, 
                        help="Type of finding to be processed")

    return parser.parse_args()

def extract_gt_response_parser(response: str):
    # get gt:
    response = response.replace("```json", "").replace("```", "")
    import ast
    response = ast.literal_eval(response)["recommendation"]
    return response

def response_parser(response: str):
    try:
        response = response.replace("```json", "").replace("```", "")
        response = ast.literal_eval(response)
        normalized_response = pd.json_normalize(response)
        return normalized_response
    except json.JSONDecodeError as e:
        print(f"Error decoding JSON: {e}")
        return None


def answer(main_prompt: str, input_report: str, decision_paths: str , organ: str,allowed_recommendations: List[str], finding_type: str, **other_prompt_variables):
    """answer 
        Generates a response based on the provided main prompt, input report, decision paths, and organ.
            The main prompt template to be used for generating the response.
            The input report containing relevant information.
            The decision paths to be considered in the response generation.
            The organ related to the report.
        dict
            The generated response in JSON format.

    Parameters
    ----------
    main_prompt : str
        _description_
    input_report : str
        _description_
    decision_paths : str
        _description_
    organ : str
        _description_

    Returns
    -------
    _type_
        _description_
    """
    token = get_token()
    default_headers = {
        'Authorization': f'Bearer {token}',
        'Content-Type': 'application/json',
        'Ocp-Apim-Subscription-Key': APIM_KEY
    }
    llm = RateLimitedAzureChatOpenAI(azure_deployment=OPENAI_DEPLOYMENT_MODEL,
                                     default_headers=default_headers,
                                     api_key="xxx",
                                     api_version=OPENAI_AZURE_API_VERSION)
    
    # output_parser = JsonOutputParser(
    #     pydantic_object=GroundTruthScheme
    # )
    output_parser = PydanticOutputParser(pydantic_object=GroundTruthScheme)
    code_gen_prompt_template = PromptTemplate(
        template_format="jinja2",
        # input_variables=["decision_paths", "input_report"],
        template=main_prompt,
        partial_variables={"format_instructions": output_parser.get_format_instructions()},
    )
    prompt = {
        "decision_paths": decision_paths,
        "input_report": input_report,
        "organ": organ,
        "allowed_decision_paths": decision_paths,
        "allowed_recommendations": allowed_recommendations,
        "finding_type": finding_type
        
    }
    prompt = prompt | other_prompt_variables 
    chain = code_gen_prompt_template | llm
    response = invoke_with_retry(chain, prompt, retries=10)
    # use the output parser to validate that the output is correct, and convert it into a json object
    # parsed_output = output_parser.parse(generated_json)
    retry_parser = RetryOutputParser.from_llm(parser=output_parser, llm=llm, max_retries=10)
    try:
        generated_pydantic = output_parser.invoke(response)
    except (OutputParserException, ValueError) as e:
        print(e)
        print("One of the attrs did not pass validation. Regenerating...")
        response += f"\n got Error {e} for one of the values,pleas try again"
        generated_pydantic = retry_parser.parse_with_prompt(response, prompt)
    gen_dict = generated_pydantic.model_dump()
    return gen_dict




def save_output(df, output_path):
    # save the output
    
    output_path_pathlib = Path(output_path).with_suffix(".csv")
    os.makedirs(os.path.dirname(output_path_pathlib), exist_ok=True)
    df.to_csv(output_path_pathlib, index=False)
    # creaet also the age file and the patient risk files
    # legacy to add this information to the program....
    # specificallly the claude V1 ones
    df.set_index("file_path")["PatientAge"].to_json(output_path.replace(".csv", "_age.json"), orient="index", indent=4)
    df.set_index("file_path")["patient_risk"].to_json(output_path.replace(".csv", "_risk.json"), orient="index", indent=4)
    print(f"Saved to {output_path}")


def main():
    """
    Main function to synthesize ground truth from reports.
    This function performs the following steps:
    1. Parses command-line arguments to get file paths for prompts, decision paths, filenames, and reports.
    2. Reads the main prompt, decision paths, and filenames from their respective files.
    3. Loads the reports from a CSV file and filters them to match the provided filenames.
    4. Identifies and warns about any missing files that are not found in the reports.
    5. Processes each report to generate ground truth data by calling external functions for answering and parsing responses.
    6. Saves the processed data to CSV files, including a version with the report, a version without the report, and statistical summaries.
    Raises:
        Exception: If an error occurs during the processing of reports, it retries until successful.
    Outputs:
        - A CSV file with the processed data including the report.
        - A CSV file with the processed data excluding the report.
        - A CSV file with statistical summaries of the processed data.
        - A CSV file with value counts for organ and ground truth.
    """
    args = parse_args()
    
    # PROMPT
    prompt_location = args.prompt
    with open(prompt_location) as f:
        main_prompt = f.read()

    # DECISION PATHS
    decision_paths_file = args.decision_paths
    with open(decision_paths_file,"r") as f:
        decision_paths = f.readlines()
    decision_tree_file = args.decision_tree
    with open(decision_tree_file,"r") as f:
        decision_tree = f.read()
    decision_paths = [d.strip() for d in decision_paths]
    # if the decision path ends with ; remove it to prevent confusion in the future
    decision_paths = [d[:-1] if d.endswith(";") else d for d in decision_paths]
    allowed_recommendations = list(set([d.split(';')[-1].strip() for d in decision_paths]))   # remove deduplications
    class RiskFactor(BaseModel):
        factor_name: str = Field(
            description="Name of the risk factor (e.g., hepatitis, diabetes, smoking)",
            # Optionally add allowed_values if you want to restrict to specific factors
            # allowed_values=["hepatitis", "diabetes", "smoking", "family history of cancer", "obesity", "hypertension"]
        )
        factor_explanation: str = Field(
            description="Evidence in the medical report that supports this risk factor"
    )
    global GroundTruthScheme
    class GroundTruthScheme(BaseModel):
        recommendation: str = Field(
            description="Final recommendation for that patient regarding what to do next. (e.g followup test, MRI, biopsy, track,no further followup, ...). Notice that is only the LAST leaf of the decision_tree_path",
            allowed_values=allowed_recommendations
            )
        explanation: str = Field(description="Free text explanation why the recommendation is as such")
        decision_tree_path: str = Field(
            description="The path in the decision guideline tree leading to that recommendation. Supposed to give explanation and make the process interptable. Out of closed list of decision paths. use semicolon ; to represent hirarchy",
            # Add allowed values here as a list. Replace these examples with your actual valid paths
            allowed_values=decision_paths
        )
        organ: str = Field(description="the organ the outcome is focused about")  # should come as an hard coded argumnt and not from the LLM
        is_patient_information_required: bool = Field(description="Whether additional patient risk factors are required to determine the recommendation. More as an indicator for the process", allowed_values=[True, False])
        patient_high_risk_factors: List[RiskFactor] = Field(
            description="List of patient background factors that may influence the outcome decision, with supporting evidence. Refer to the patient high risk factors in the guidelines"
        )
        patient_low_risk_factors: List[RiskFactor] = Field(
            description="List of patient background factors that may influence the outcome decision, with supporting evidence. Refer to the patient high risk factors in the guidelines"
        )
        patient_lesion_type: List[str] = Field(
            description="For each lesion mentioned in the report: type of the lesion found. Should be a list of strings",
            allowed_values=['cyst', 'tumor'],
            default=[""]
        )
        patient_lesion_size: Union[List[float],float] = Field(
            description="For each lesion mentioned in the report: Size of the lesion found in the patient, if it is mentioned in the report. Should not include the units, e.g for 68mm would be 68 and for 6.8 cm would be 6.8. If there is no lesions mentioned, return [0.0]",
            default=[0.0]
        )
        patient_lesion_units: str = Field(
            description="Units of the lesion size, either 'cm' or 'mm'. If there is no lesion, return 'mm'",
            allowed_values=["cm", "mm"],
            default='mm'
        )
        patient_lesion_size_category: str = Field(
            description="The range in the decision_paths which in that lesion size falls. Should match the `decision_tree_path`. For instance, if the decision has a step of 0.5 < lesion_size < 1.5, and the lesion size is 1.2, the category should be 0.5-1.5. In case of multiple lesions, take the most severe",
            default=None
        )
        patient_risk: str = Field(
            description="Is the patient considered as a high or low risk patient. Supposed to be correlated with the patient_high_risk_factors and patient_low_risk_factors fields above (see also the guidelines)",
            allowed_values=["low", "high"]
        )
        @field_validator("decision_tree_path")
        def validate_decision_path(cls, v):
            if not any(v.startswith(path) for path in decision_paths):
                raise ValueError("Invalid decision path.", v)
            return v
        @field_validator("recommendation")
        def validate_recommendation(cls, v):
            if v not in allowed_recommendations:
                raise ValueError("Invalid recommendation.", v)
            return v
        
        @field_validator("patient_lesion_type")
        def validate_recommendation(cls, v):
            for type in v:
                if type not in ['tumor', 'cyst']:
                    raise ValueError("Invalid recommendation.", v)
            return v

    filenames_path = args.filenames
    with open(filenames_path, "r") as f:
        filenames = f.readlines()
    filenames = [x.strip() for x in filenames]

    # REPORTS
    csv_reports_path = args.reports
    # check if xlsx file:
    if csv_reports_path.endswith(".xlsx"):
        reports_df = pd.read_excel(csv_reports_path)
        # change 'Reports' to 'report'
        reports_df = reports_df.rename(columns={"Report": "report"})
        reports_df = reports_df.rename(columns={"nii_file": "path_nii"}) # TODO -- avoid fixing names later
        # add ".nii" to the path_nii

    else:
        reports_df = pd.read_csv(csv_reports_path)
    tqdm.pandas(desc="Validating NIfTI files")
    if args.validate_file_existance:
        reports_df["path_nii_exists"] = reports_df["path_nii"].astype(str).progress_apply(lambda x: validate_nii_file(x))
    # keep the "report" and "path_nii" keys
    reports_df = reports_df[["path_nii", "report", "PatientAge"]]
    # if PatientAge key exists, add it to the reports_df
    if "PatientAge" in reports_df.columns:
        # also parse the agent
        reports_df["PatientAge"] = reports_df["PatientAge"].apply(lambda x: int(x[:-1]) if x.endswith("Y") else (int(x[:-1])*1/12 if x.endswith("M") else int(x[:-1])*1/365))
        reports_df["report"] = reports_df["report"] + " PatientAge: " + reports_df["PatientAge"].astype(str)

    # FILTER: get reports for all filenames_to_match:
    df = reports_df[reports_df["path_nii"].isin(filenames)]
    # replace name of the column "path_nii" with "file_path"
    df = df.rename(columns={"path_nii": "file_path"})

    # show file in filesnames that are not in reports_df
    missing_files = set(filenames) - set(df["file_path"])
    if missing_files:
        print(f"Warning: {len(missing_files)} files not found in the reports")
        print(missing_files)

   
    print(f"Collecting {len(reports_df)} reports from {csv_reports_path}")
    print(f"Collecting {len(filenames)} filenames from {filenames_path}")
    print(f"Processing {len(df)} reports")
    print(df.head())

    # calc the ground truth
    for i, row in tqdm(df.iterrows(), total=len(df)):
        correctly_parsed = False
        while not correctly_parsed:
            try:
                response = answer(
                                    input_report=row["report"],
                                    organ=args.organ, 
                                    decision_paths=decision_paths, 
                                    main_prompt=main_prompt,
                                    decision_tree=decision_tree,
                                    allowed_recommendations=allowed_recommendations,
                                    finding_type=args.finding_type
                                  )
                correctly_parsed = True
            except Exception as e:
                print(f"Error: {e}")
                print(f"Retrying...")
        gt = response["recommendation"]
        # expanded_response = response_parser(response)
        # the response already parsed and defined in the output parser
        df.loc[i, "raw_response"] = repr(response)
        df.loc[i, "ground_truth"] = response.get("recommendation")
        # other values should be expanded
        normalized_data = pd.json_normalize(response)
        print(normalized_data)
        for col in normalized_data.columns:
            if col not in df.columns:
                df[col] = None
            df.at[i, col] = normalized_data.iloc[0][col]
        # another option to give new names to columns
        # suffix = "_gt"
        # for column in normalized_data.columns:
        #     df.loc[i, column + suffix] = normalized_data.iloc[0][column]

        if i % args.save_interval == 0:
            save_output(df, args.output)

    # remove the report column
    df = df.drop(columns=["report"])
    save_output(df, args.output)


    return

def validate_nii_file(x:str):
    if (not os.path.exists(x)) and (not (x.endswith(".nii") or x.endswith(".nii.gz"))):
        # add the nii file to the end
        x += ".nii"
    try:
        nib.load(x)
        return True
    except Exception:
        return False
        

    


if __name__ == "__main__":
    main()
