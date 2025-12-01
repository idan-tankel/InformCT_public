"""Legacy baseline path generator.
this file is flattening the decision tree, giving a single sentence for each path in the decision tree 
"""

import sys
import os
from langchain_core.prompts import PromptTemplate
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



def main():
    """
    Input: checklist, meta info, scan info, patient info
    Output: parsed code
    """
    parser = ArgumentParser(description="Process input and output file paths.")
    parser.add_argument("-i", "--input-guidelines", type=str, required=True, help="Path to the parsed guidelines")
    parser.add_argument("-p", "--prompt", type=str, help="main prompt template",default="files/prompts/baseline_prompts/generate_baseline_paths.j2")
    parser.add_argument("-o", "--output",
                        type=str,
                        required=False,
                        help="Path to store the guideline paths",
                        default="guidelines_baseline_paths.txt")
    args = parser.parse_args()
    prompt_location = args.prompt
    with open(prompt_location) as f:
        main_prompt = f.read()
    guidelines_file = args.input_guidelines
    with open(guidelines_file,"r") as f:
        guidelines = f.read()
        
    outputs = answer(guidelines=guidelines,main_prompt=main_prompt)
    # makedirs of the output
    os.makedirs(os.path.dirname(args.output),exist_ok=True)
    with open(args.output, "w") as f:
        f.write(outputs)

def answer(main_prompt: str, guidelines: str,**other_prompt_variables):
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
    code_gen_prompt_template = PromptTemplate(
        template_format="jinja2",
        input_variables=["ground_truth_tree"],
        template=main_prompt,
    )
    prompt = {
        "ground_truth_tree": guidelines
    }
    chain = code_gen_prompt_template | llm 
    generated_paths = invoke_with_retry(chain, prompt)
    return generated_paths
    


if __name__ == "__main__":
    main()
