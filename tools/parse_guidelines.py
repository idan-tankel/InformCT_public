from langchain_community.document_loaders import PyMuPDFLoader
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from jinja2 import Template
from PIL import Image
import io
from langchain_core.messages import HumanMessage
from langchain.chains.question_answering import load_qa_chain
import fitz
import base64
import os
import pdfplumber
from typing import Any
from dotenv import load_dotenv


# note that langchain uses pypdf as its parser, but it is not just about parsing the document - also adding chunks and information that is more concrete

import argparse

# Load environment variables from .env file
load_dotenv()

MODEL_ID = os.getenv("OPENAI_DEPLOYMENT_MODEL")
APP_CLIENT_ID = os.getenv("APP_CLIENT_ID")
APP_CLIENT_SECRET = os.getenv("APP_CLIENT_SECRET")
OPENAI_API_VERSION = os.getenv("OPENAI_API_VERSION")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
APIM_KEY = os.getenv("APIM_KEY")
OPENAI_AZURE_API_VERSION = os.getenv("OPENAI_API_VERSION")
prompt_percent = 0.8

openai_cxn_dict = {
    'default': {
    'endpoint': "",
    'api_key': "",
    }
}

deployment_max_length_dict = {
    'gpt-4': 8192,
    'gpt-4-0314': 8192,
    'gpt-4-32k': 32768,
    'gpt-35-turbo': 4096,
    'gpt-35-turbo-16k': 16385,
}

# Providers that do NOT support multimodal (image) inputs.
# Image queries in query_llm_about_fig are skipped for these.
_TEXT_ONLY_PROVIDERS = frozenset({"huggingface", "llamacpp", "medgemma"})


def _provider_supports_vision(llm) -> bool:
    """Return True if the LLM instance can handle image inputs."""
    # Ollama vision models expose a supports_vision property
    if hasattr(llm, "supports_vision"):
        return llm.supports_vision
    # Azure / local OpenAI chat models support vision
    from langchain_openai import AzureChatOpenAI, ChatOpenAI
    if isinstance(llm, (AzureChatOpenAI, ChatOpenAI)):
        return True
    return False


def parse_arguments():
    parser = argparse.ArgumentParser(description="Parse PDF and query LLM")
    parser.add_argument("--pdf", type=str, required=True, help="Path to the PDF file")
    parser.add_argument("-o","--output", type=str, default="final_pipeline", help="Path to the output file")
    parser.add_argument(
        "--llm-type",
        type=str,
        default=os.environ.get("LLM_PROVIDER", "azure"),
        choices=["azure", "ollama", "huggingface", "llamacpp", "local_openai", "medgemma"],
        help=(
            "LLM provider to use for document parsing. "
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
    return parser.parse_known_args()





def main():
    arguments, options = parse_arguments()
    arguments = vars(arguments)
    parse_doc(**arguments)


def _build_llm_for_parse_guidelines(llm_type: str, llm_model: str = None):
    """Build the LLM instance for the parse_guidelines pipeline."""
    from AbdominalCT_dataset.models import load_llm

    kwargs = {}
    if llm_type == "azure":
        from core.utils.azure_openai_utils import get_token
        from utils.config_helper import setup_environment
        config = setup_environment(llm_provider="azure")
        token = get_token()
        kwargs = {
            "azure_deployment": config.get("OPENAI_DEPLOYMENT_MODEL", MODEL_ID),
            "default_headers": {
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "Ocp-Apim-Subscription-Key": config.get("APIM_KEY", APIM_KEY),
            },
            "api_key": "xxx",
            "api_version": config.get("OPENAI_AZURE_API_VERSION", OPENAI_API_VERSION),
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
                "--llm-model must be the path to a GGUF file when using 'llamacpp'"
            )
        kwargs["model_path"] = llm_model

    return load_llm(llm_type, **kwargs)


def _extract_content(response) -> str:
    """Extract text content from an LLM response regardless of provider."""
    if response is None:
        return ""
    if hasattr(response, "content"):
        return response.content
    return str(response)


def parse_doc(pdf: str = None, output: str = None, llm_type: str = "azure",
              llm_model: str = None, **other_options: Any) -> None:
    os.makedirs(output, exist_ok=True)
    llm = _build_llm_for_parse_guidelines(llm_type, llm_model)
    vision_enabled = _provider_supports_vision(llm)
    if not vision_enabled:
        print(
            f"Note: provider '{llm_type}' does not support image inputs. "
            "Figure analysis will be skipped."
        )

    # Locate your PDF here.
    validation = query_llm_hello_world(llm=llm)
    print(validation)
    # Load the PDF

    # loader = PyPDFLoader(pdf,extract_images=True)
    # https://github.com/langchain-ai/langchain/issues/13805

    loader = PyMuPDFLoader(pdf, extract_images=True)
    pdf_pages = loader.load()
    # camelot_tables = camelot.read_pdf(pdf)
    
    # Extract tables from the PDF using pdfplumber
    with pdfplumber.open(pdf) as pdf_doc:
        for page_number, page in enumerate(pdf_doc.pages):
            tables = page.extract_tables()
            for table_index, table in enumerate(tables):
                with open(os.path.join(output, f"table_{page_number}_{table_index}.csv"), "w", encoding="utf8") as f:
                    for row in table:
                        f.write(",".join(row) + "\n")
    
    
    fitz_doc = fitz.open(pdf)
    found = False
    
    for page_number, langchain_object in enumerate(pdf_pages):
        pdf_page = fitz_doc.load_page(page_number)
        images = pdf_page.get_images(full=True)
        if len(images) > 0:
            found = True
        if vision_enabled:
            for img_index, img in enumerate(images):
                xref = img[0]
                base_image = fitz_doc.extract_image(xref)
                image_bytes = base_image["image"]
                image_ext = base_image["ext"]
                
                # Convert the image bytes to an Image object
                img = Image.open(io.BytesIO(image_bytes))
                
                buffer = io.BytesIO()
                img.save(buffer, format="PNG")
                # save also the image into a file for debugging
                figures_dir = os.path.join(output, "figures")
                os.makedirs(figures_dir, exist_ok=True)
                img.save(os.path.join(figures_dir, f"{page_number}_{img_index}.{image_ext}"))
                
                base64_image = base64.b64encode(buffer.getvalue()).decode("utf-8")
                fig_response = query_llm_about_fig(llm, base64_image)
                with open(os.path.join(output, "responses.txt"), "a") as f:
                    f.write(f"{fig_response}\n\n")
            
        langchain_object.metadata["whole_page_image"] = pdf_page.get_pixmap().tobytes()
        # get only the figure out of the page if the figure exists
    if not found:
        print("Warning: There are no images in any of the pages located")
        
    
    
    with open("files/prompts/pdf_parsing/langchain_prompt.txt") as f:
        dynamic_query = f.read()
    if found and vision_enabled:
        # then should be previous ones
        with open(os.path.join(output, "responses.txt"), "r", encoding="utf8") as f:
            previous_responses = f.read()
    else:
        previous_responses = None
    question = Template(dynamic_query).render(previous_responses=previous_responses)
    
    full_pdf_response = query_llm_about_document(llm=llm, pdf_pages=pdf_pages, question=question, output=output)
    # verify that the definitions at the response explain themselves
    with open("files/prompts/pdf_parsing/langchain_verification_prompt.txt") as f:
        verification_prompt = f.read()
    
    question = Template(verification_prompt).render(clinical_pipeline=full_pdf_response)
    
    
    verified_pdf_response = query_llm_about_document(llm=llm, pdf_pages=pdf_pages, question=question, output=output)
    # now combine the two responses
    with open(os.path.join(output, "final_pipeline.txt"), "w", encoding="utf8") as f:
        f.write(verified_pdf_response)
    # verify that the responses are OK
        

    
def query_llm_about_fig(llm, fig_image: str) -> str:
    
    with open("files/prompts/pdf_parsing/langchain_image_figure_prompt.txt") as f:
        query = f.read()
    # fill in the query using Template

    message = HumanMessage(
        content=[
            {"type": "text", "text": query},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{fig_image}"},
            },
        ],
    )
    response = None
    while response is None:
        try:
            response = llm.invoke([message])
        except Exception as e:
            print(f"Error invoking LLM: {e}")
            response = None
    return _extract_content(response)


def query_llm_hello_world(llm) -> str:
    query = "hello world"
    response = None
    while response is None:
        try:
            response = llm.invoke([query], max_tokens=2048)
        except Exception as e:
            print(f"Error invoking LLM hello world: {e}")
            response = None
    return _extract_content(response)



def query_llm_about_document(llm, pdf_pages: Any, question: str, output: str) -> str:
    # run against the PDF as a text model
    chain = load_qa_chain(llm, verbose=True)
    # question = input("Enter your question here: ")
    while True:
        response = chain.run(input_documents=pdf_pages, question=question)
        if response:
            print(response)
            break
        else:
            print("Invalid response, please try again.")
            
    with open(os.path.join(output, "responses.txt"), "a", encoding="utf8") as f:
        f.write(f"Prompt: {question}\n")
        f.write(f"Response: {response}\n\n")
    return response




if __name__ == "__main__":
    main()
