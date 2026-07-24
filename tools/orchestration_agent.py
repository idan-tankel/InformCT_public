import sys
import os
import re
from langchain.prompts import PromptTemplate
from langchain_core.prompts import ChatPromptTemplate
import ast
from langchain.agents import initialize_agent, Tool, AgentType
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain.tools import tool
from langchain_experimental.utilities import PythonREPL
# https://python.langchain.com/docs/integrations/tools/python/
sys.path.insert(0, ".")
from langchain.memory import ConversationBufferMemory
from utils.config_helper import setup_environment
from argparse import ArgumentParser
import git
from typing import Dict
    
    
class ThinkingCodeGenerator:
    def __init__(self, llm, parsed_code_output: str):
        self.llm = llm
        self.memory = ConversationBufferMemory(memory_key="chat_history")
        self.parsed_code_output = parsed_code_output
        self.tools = [
            Tool(
                name="Generate Code",
                func=self._generate_code,
                description="Generate code based on requirements"
            ),
            Tool(
                name="Validate Code",
                func=self._validate_code,
                description="Check if code meets requirements"
            ),
            Tool(
                name="Parse Code Output",
                func=self._trim_output,
                description="Parse a code and remove headers such that ``` \
                that might cause a syntax error"
            ),
            Tool(
                name="Write Code Output",
                func=self._write_code_to_a_file,
                description="Write the parsed code to a file"
            )
            # Tool(
            #     name="RefineCode",
            #     func=self._refine_code,
            #     description="Improve code based on validation results"
            # )
        ]
        
        self.agent_executor = initialize_agent(
            tools=self.tools,
            llm=self.llm,
            agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
            verbose=True,
            handle_parsing_errors=True,
            return_intermediate_steps=True,
            max_iterations=30,   # the default value for the zero_shot_react was 15
            memory=self.memory
        )
        # notice that the initialize_agent function also creates the executor in the background
        # pasisng the agent executor kwargs


    def _generate_code(self, requirements: str) -> str:
        prompt = PromptTemplate(
            input_variables=["requirements"],
            template="""
            {requirements}
            You are a Python code generator. Your task is to:
            1. Analyze these requirements: {requirements}
            2. Generate working Python code that meets all requirements
            3. Validate the code syntax and functionality
            4. Return ONLY the final working Python code
            
            IMPORTANT: Your final answer must:
            - Start with required imports
            - Include complete implementation
            - End with if __name__ == "__main__"
            - Contain ONLY Python code, no markdown or explanations
            - No ```python tags or other formatting
            
            Think through each step, but keep your thinking in the Action and Observation phases.
            The Final Answer must contain ONLY the complete Python script.
            """,
        )
        return self.llm(prompt.format(requirements=requirements))

    def _validate_code(self, code: str) -> Dict[str, bool]:
        # Implementation-specific validation
        results = {
            "syntax": self._check_syntax(code),
            "requirements": self._check_requirements(code),
            "tests": self._run_tests(code)
        }
        return results
    
    def _check_syntax(self, code: str):
        
        # replace the code ``` expected
        try:
            pattern = r"```python\n(.*?)\n```"
            match = re.search(pattern, code, re.DOTALL)
            code = match.group(1)
        except Exception:
            print("could not match `")
        try:
            ast.parse(code)
            return "Passed"
        except SyntaxError:
            return "SyntaxError"
    
    def _trim_output(self, code: str):
        try:
            pattern = r"```python\n(.*?)\n```"
            match = re.search(pattern, code, re.DOTALL)
            if match is not None:
                return match.group(1)
            else:
                return code
        except Exception:
            import logging
            logging.warning("Could not find a code in that answer based on regex, Retruning the raw response")
            return code
        
    def _run_tests(self, code: str):
        
        return True
    
    def _check_requirements(self, code: str):
        return True

    # def _refine_code(self, code: str, validation_results: Dict[str, bool]) -> str:
    #     refinement_prompt = PromptTemplate(
    #         input_variables=["code", "issues"],
    #         template="Improve this code to fix: {issues}\n\nCode:\n{code}"
    #     )
    #     issues = [k for k, v in validation_results.items() if not v]
    #     return self.llm(refinement_prompt.format(code=code, issues=issues))

    def _write_code_to_a_file(self,code: str):
        pattern = r"```python\n(.*?)\n```"
        match = re.search(pattern, code, re.DOTALL)
        if match:
            parsed_code = match.group(1)
        else:
            parsed_code = code
        with open(self.parsed_code_output, "w") as file:
            # Get the current git head hash
            try:
                repo = git.Repo(search_parent_directories=True)
                git_head_hash = repo.head.object.hexsha
            except Exception as e:
                git_head_hash = f"Error retrieving git head hash: {str(e)}"

            # Write the git head hash at the beginning of the file
            file.write(f"# Git head hash: {git_head_hash}\n\n")
            file.write(parsed_code)
        
    def generate(self, requirements: str, max_iterations: int = 3) -> str:
        return self.agent_executor.invoke(
            {
                "input": f"""
                Generate code meeting these requirements: {requirements}
                Think through each step:
                1. Understand requirements
                2. Generate initial code
                3. Validate implementation
                4. Refine if needed
                5. Return best version
                
                In the end, return only the parsed python code in order to continue with the automatic pipeline
                """
            },
        )


def _build_llm(llm_type: str, llm_model: str = None):
    """Instantiate the requested LLM provider.

    For Azure the configuration is loaded from environment variables /
    the keys module as before.  For all other providers the Azure credential
    setup is skipped so missing keys do not cause a crash.

    Parameters
    ----------
    llm_type:
        Provider identifier, one of: ``azure``, ``ollama``, ``huggingface``,
        ``llamacpp``, ``local_openai``, ``medgemma``.
    llm_model:
        Optional model specifier whose meaning depends on the provider:
        * ``ollama``      – Ollama model name (e.g. ``"llama3.2"``)
        * ``huggingface`` – HuggingFace Hub model ID
        * ``llamacpp``    – path to a GGUF model file
        * other providers – ignored
    """
    import sys as _sys
    _sys.path.insert(0, ".")
    from AbdominalCT_dataset.models import load_llm

    kwargs = {}

    if llm_type == "azure":
        from utils.config_helper import setup_environment
        from core.utils.azure_openai_utils import get_token
        config = setup_environment(llm_provider="azure")
        token = get_token()
        kwargs = {
            "azure_deployment": config["OPENAI_DEPLOYMENT_MODEL"],
            "default_headers": {
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "Ocp-Apim-Subscription-Key": config["APIM_KEY"],
            },
            "api_key": "xxx",
            "api_version": config["OPENAI_AZURE_API_VERSION"],
        }
    elif llm_type == "ollama":
        if llm_model:
            kwargs["model"] = llm_model
    elif llm_type == "huggingface":
        if not llm_model:
            raise ValueError(
                "--llm-model is required for the 'huggingface' provider "
                "(e.g. --llm-model meta-llama/Llama-3.2-3B-Instruct)"
            )
        kwargs["model_id"] = llm_model
    elif llm_type == "llamacpp":
        if not llm_model:
            raise ValueError(
                "--llm-model must be the path to a GGUF file when using 'llamacpp' "
                "(e.g. --llm-model ./models/llama-3.2-3B-Q4_K_M.gguf)"
            )
        kwargs["model_path"] = llm_model

    return load_llm(llm_type, **kwargs)


def main():
    """
    Input: checklist, meta info, scan info, patient info
    Output: parsed code
    """
    # INPUTS:
    parser = ArgumentParser(description="Process input and output file paths.")
    parser.add_argument("-i", "--input-pdf", type=str, required=False, help="Path to the PDF file.")
    parser.add_argument("-n", "--organ-name", type=str, required=False, help="the name of the organ to focus on to guide the segmentation process")
    parser.add_argument("-t", "--parsed-decision-tree-file", type=str, required=True, help="Path to the parsed decision tree file.")
    parser.add_argument("-d", "--decision-paths", type=str, required=True, help="Path to the decision paths available to the model. The output is required to be one of these; usually created for the baseline")
    parser.add_argument("-o", "--parsed-code-output",
                        type=str,
                        required=False,
                        help="Path to the output file for parsed code.",
                        default="parsed_code_output.py")
    parser.add_argument("-p","--prompts-folder", type=str, 
                        default="files/prompts/code_gen_0128", 
                        required=False, 
                        help="Path to the prompts folder containing the main template and technical agent instructions")
    parser.add_argument("--conda-env-path", type=str, 
                        default='/home/idan/anaconda/envs/petct_vl/lib/python3.10/site-packages',
                        help="Path to the conda environment's site-packages")
    parser.add_argument(
        "--llm-type",
        type=str,
        default=os.environ.get("LLM_PROVIDER", "azure"),
        choices=["azure", "ollama", "huggingface", "llamacpp", "local_openai", "medgemma"],
        help=(
            "LLM provider to use for code generation. "
            "Defaults to the LLM_PROVIDER environment variable, or 'azure' if unset."
        ),
    )
    parser.add_argument(
        "--llm-model",
        type=str,
        default=None,
        help=(
            "Model identifier for the chosen provider. "
            "For 'ollama': Ollama model name (e.g. 'llama3.2'). "
            "For 'huggingface': HuggingFace Hub model ID. "
            "For 'llamacpp': path to the GGUF model file."
        ),
    )
    # do not use the -c since python -c usually reserved for codes
    args = parser.parse_args()
    if args.conda_env_path not in sys.path:
        sys.path.append(args.conda_env_path)
            
    pdf_file = args.input_pdf
    prompts_folder = args.prompts_folder
    # future: parse the document to add instructiont
    parsed_decision_tree_file = args.parsed_decision_tree_file
    parsed_code_output = args.parsed_code_output

    llm = _build_llm(args.llm_type, args.llm_model)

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
        
    kwargs = prompt_files_content | {"input_decision_tree": input_decision_tree, "technical_instructions": technical_instructions, "possible_paths": possible_paths}
    prompt = code_gen_prompt_template.format(**kwargs)
    with open("prompt.txt", "w") as f:
        f.write(prompt)
    generator = ThinkingCodeGenerator(llm, parsed_code_output)
    generated_code = generator.generate(prompt)
    if not generated_code:
        raise Exception("Failed to generate valid code after multiple attempts")
    
    python_repl = PythonREPL(globals={"PYTHON_INTERPRETER": args.conda_env_path})
    repl_tool = Tool(
        name="python_repl",
        description="A Python shell. Use this to execute python commands. Input should be a valid python command. If you want to see the output of a value, you should print it out with `print(...)`. You can also use it for debugging purposes.",
        func=python_repl.run,
    )

    if generated_code:
        parsed_code = generated_code.get("output")
        if os.path.exists(parsed_code_output):
            with open(parsed_code_output,"r") as f:
                parsed_code = f.read()
        
        tools = [execute_python_code, repl_tool]
        tool_calling_prompt = ChatPromptTemplate.from_messages(
                [
                    ("system", "You are a helpful assistant"),
                    ("placeholder", "{chat_history}"),
                    ("human", "{input}"),
                    ("placeholder", "{agent_scratchpad}"),
                ]
            )
        tool_calling_agent = create_tool_calling_agent(llm=llm, tools=tools, prompt=tool_calling_prompt)
        agent = initialize_agent(
            tools=tools,
            llm=llm,
            agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
            verbose=True,
            handle_parsing_errors=True
        )
        agent.run(parsed_code)
        agent_executor = AgentExecutor(agent=tool_calling_agent,tools=tools,verbose=True)
        agent_executor.invoke({"input": f"Run the following code main function using the following input supplied -i `files/filenames/ANEURYSM/debug.txt` \n {parsed_code} "})
    else:
        print("Failed to generate code.")

def invoke_with_retry(llm, input_data, retries=3):
    for attempt in range(retries):
        try:
            return llm.invoke(input_data)
        except Exception as e:
            print(f"An error occurred: {e}. Retrying ({attempt + 1}/{retries})...")
    print("Failed to get a response after several attempts.")
    return None


@tool
def execute_python_code(code: str) -> str:
    """Executes Python code and returns the output or errors."""
    # local_scope = {"PYTHON_INTERPRETER": args.conda_env_path}
    local_scope=  {}
    try:
        # Set PYTHONPATH
        os.environ['PYTHONPATH'] = os.path.join(os.path.dirname(__file__), '..')
        
        # Specify conda environment path (adjust this path to your conda env)
        exec(code, {}, local_scope)
        return f"Execution successful. Output: {local_scope}"
    except Exception as e:
        return f"Execution failed with error: {str(e)}"
    

if __name__ == "__main__":
    main()

# Usage

