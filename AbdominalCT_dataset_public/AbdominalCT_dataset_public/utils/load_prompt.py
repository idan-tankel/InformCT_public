from langchain.prompts import PromptTemplate
from langchain.output_parsers.format_instructions import PYDANTIC_FORMAT_INSTRUCTIONS

def load_prompt(prompt_file_path,schema_string):
    """Load the prompt template from file"""
    with open(prompt_file_path, "r") as file:
        template_content = file.read()

    # Include format instructions for the output parser
    format_instructions = PYDANTIC_FORMAT_INSTRUCTIONS.format(schema=schema_string)
    partial_variables = {"format_instructions": format_instructions}
    prompt_template = PromptTemplate(
        template_format="jinja2",
        template=template_content,
        partial_variables=partial_variables
    )
    return prompt_template