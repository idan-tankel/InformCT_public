from argparse import ArgumentParser
from langchain.prompts import PromptTemplate
import os,sys
sys.path.insert(0, ".")
from core.utils.azure_openai_utils import get_token, RateLimitedAzureChatOpenAI

def main():
    """
    Input: checklist, meta info, scan info, patient info
    Output: parsed code
    """
    # INPUTS:
     # INPUTS:
    parser = ArgumentParser(description="Process input and output file paths.")
    parser.add_argument("-i", "--input-pdf", type=str, required=False, help="Path to the PDF file.")
    parser.add_argument("-n", "--organ-name", type=str, required=False, help="the name of the organ to focus on to guide the segmentation process")
    parser.add_argument("-t", "--parsed-decision-tree-file", type=str, required=True, help="Path to the parsed decision tree file.")
    parser.add_argument("-d", "--decision-paths", type=str, required=True, help="Path to the decision paths available to the model. The output is required to be one of these; usually created for the baseline")
    parser.add_argument("-o","--parsed-code-output", 
                        type=str, 
                        required=False, 
                        help="Path to the output file for parsed code.",
                        default="parsed_code_output.py")
    parser.add_argument("-p","--prompts-folder", type=str, 
                        default="files/prompts/code_gen_0128", 
                        required=False, 
                        help="Path to the prompts folder containing the main template and technical agent instructions")
    parser.add_argument("--agent-input-prompt", type=str ,default="files/prompts/code_gen_0128/agent_instruction.txt",help="Path to the agent input prompt file" )
    parser.add_argument("--conda-env-path", type=str, 
                        default='/home/idan/anaconda/envs/petct_vl/lib/python3.10/site-packages',
                        help="Path to the conda environment's site-packages")
    # do not use the -c since python -c usually reserved for codes
    args = parser.parse_args()
    if args.conda_env_path not in sys.path:
        sys.path.append(args.conda_env_path)
            
    pdf_file = args.input_pdf
    prompts_folder = args.prompts_folder
    # future: parse the document to add instructiont
    parsed_decision_tree_file = args.parsed_decision_tree_file
    parsed_code_output = args.parsed_code_output
    # llm = ChatAnthropic(model='claude-3-opus-20240229')

    with open(os.path.join(prompts_folder, "main.j2")) as f:
        main_template = f.read()

    prompt_files_content = {}
    for filename in os.listdir(prompts_folder):
        if filename.endswith(".j2"):
            with open(os.path.join(prompts_folder, filename), "r") as f:
                prompt_files_content[os.path.splitext(filename)[0]] = f.read()
        
    code_gen_prompt_template = PromptTemplate(
        template_format="jinja2",
        # input_variables=["input_decision_tree","instruction"],
        template=main_template
    )
    with open(os.path.join(prompts_folder,"technical_instructions.j2"), "r") as f:
        technical_instructions = f.read()
    with open(parsed_decision_tree_file, "r") as f:
        input_decision_tree = f.read()
    with open(args.decision_paths) as f:
        possible_paths = f.readlines()
    
    
    with open(args.agent_input_prompt) as f:
        input_prompt = f.read()
        
    kwargs = prompt_files_content | {"input_decision_tree": input_decision_tree, "technical_instructions": technical_instructions, "possible_paths": possible_paths}
    prompt = code_gen_prompt_template.format(**kwargs)
    with open(args.parsed_code_output,"w") as f:
        f.write(prompt)
        
        
if __name__ == "__main__":
    main()
    