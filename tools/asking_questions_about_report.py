import sys
import pandas as pd
import os
from langchain_core.output_parsers import JsonOutputParser
from tqdm import tqdm
from langchain_core.prompts import PromptTemplate
from langchain_core.pydantic_v1 import BaseModel, Field
from langchain.schema.runnable import RunnablePassthrough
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

class Report(BaseModel):
    risk_level: str = Field(description="Final risk level decision for that organ")
    organ: str = Field(description="the organ the report is about")
    explanation: str = Field(description="Free text explanation why is that")



def main():
    """
    Input: checklist, meta info, scan info, patient info
    Output: parsed code
    """
    parser = ArgumentParser(description="Process input and output file paths.")
    parser.add_argument("-i", "--input-report", type=str, required=True, help="Path to the report location")
    parser.add_argument("-p", "--prompt", type=str, help="main prompt template")
    parser.add_argument("-d", "--decision-paths", type=str, required=True, help="Different prompts to match the output to")
    parser.add_argument("-g", "--organ", type=str, choices=["Liver", "kidney"], help="Organ the report is about",default="Liver")
    parser.add_argument("-o", "--output",
                        type=str,
                        required=False,
                        help="Output where to store the input together with teh GT",
                        default="output.csv")
    args = parser.parse_args()
    prompt_location = args.prompt
    with open(prompt_location) as f:
        main_prompt = f.read()
    decision_paths_file = args.decision_paths
    with open(decision_paths_file,"r") as f:
        decision_paths = f.read()
        
    input_report_path = args.input_report
    if input_report_path.endswith('.csv'):
        input_report_df = pd.read_csv(input_report_path)
        # the application supposed to be 1:1
        tqdm.pandas()
        input_report_df["ground_truth"] = input_report_df.report.progress_apply(lambda x: answer(input_report=x, decision_paths=decision_paths, main_prompt=main_prompt,organ=args.organ))
        # responses_df = pd.json_normalize(responses)
        # result_df = pd.concat([input_report_df, responses_df], axis=1)
        # result_df.to_csv(args.output, index=False)
        # # remove the report from the df in order to create a compact version
        input_report_df.to_csv(args.output,index=False)
        input_report_df.drop(columns=["report"]).to_csv(f'{args.output}')
    else:
        with open(input_report_path, 'r') as f:
            report = f.read()
        outputs = answer(input_report=report,decision_paths=decision_paths,main_prompt=main_prompt,organ=args.organ)
        with open(args.output, "w") as f:
            import json
            json.dump(outputs, f, indent=4)

def answer(main_prompt: str, input_report: str, decision_paths: str , organ: str,**other_prompt_variables):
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
    
    output_parser = JsonOutputParser(
        pydantic_object=Report
    )
    code_gen_prompt_template = PromptTemplate(
        template_format="jinja2",
        # input_variables=["decision_paths", "input_report"],
        template=main_prompt,
        partial_variables={"format_instructions": output_parser.get_format_instructions()},
    )
    prompt = {
        "decision_paths": decision_paths,
        "input_report": input_report,
        "organ": organ
    }
    chain = code_gen_prompt_template | llm
    generated_json = invoke_with_retry(chain, prompt)
    return generated_json
    


if __name__ == "__main__":
    main()
