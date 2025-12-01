from langchain_community.document_loaders import PyMuPDFLoader
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from core.utils.azure_openai_utils import get_token, RateLimitedAzureChatOpenAI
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

def parse_arguments():
    parser = argparse.ArgumentParser(description="Parse PDF and query LLM")
    parser.add_argument("--pdf", type=str, required=True, help="Path to the PDF file")
    parser.add_argument("-o","--output", type=str, default="final_pipeline", help="Path to the output file")
    return parser.parse_known_args()




def main():
    arguments, options = parse_arguments()
    arguments = vars(arguments)
    parse_doc(**arguments)


def parse_doc(pdf: str = None, output: str = None, **other_options: Any) -> None:
    os.makedirs(output,exist_ok=True)
    token = get_token()
    default_headers = {
        'Authorization': f'Bearer {token}',
        'Content-Type': 'application/json',
        'Ocp-Apim-Subscription-Key': f'{APIM_KEY}'
    }
    llm: RateLimitedAzureChatOpenAI = RateLimitedAzureChatOpenAI(azure_deployment=MODEL_ID, 
                                                                 default_headers=default_headers, 
                                                                 api_key="xxx",
                                                                 api_version=OPENAI_API_VERSION
                                                                 )
    # Locate your PDF here.
    validation = query_llm_hello_world(llm=llm)
    print(validation)
    # Load the PDF
    
    # loader = PyPDFLoader(pdf,extract_images=True)
    # https://github.com/langchain-ai/langchain/issues/13805
    

    loader = PyMuPDFLoader(pdf,extract_images=True)
    pdf_pages = loader.load()
    # camelot_tables = camelot.read_pdf(pdf)
    
    # Extract tables from the PDF usinDg pdfplumber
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
            figures_dir = os.path.join(output,"figures") 
            os.makedirs(figures_dir,exist_ok=True)
            img.save(os.path.join(figures_dir, f"{page_number}_{img_index}.{image_ext}"))
            
            base64_image = base64.b64encode(buffer.getvalue()).decode("utf-8")
            fig_response = query_llm_about_fig(llm, base64_image)
            with open(os.path.join(output,"responses.txt"), "a") as f:
                f.write(f"{fig_response}\n\n")
            
        langchain_object.metadata["whole_page_image"] = pdf_page.get_pixmap().tobytes()
        base64_page_image = pdf_page.get_pixmap().tobytes()
        # get only the figure out of the page if the figure exists
    if not found:
        print("Warning: There are no images in any of the pages located")
        
    
    
    with open("files/prompts/pdf_parsing/langchain_prompt.txt") as f:
        dynamic_query = f.read()
    if found:
        # hten should be previous ones
        with open(os.path.join(output,"responses.txt"), "r",encoding="utf8") as f:
            previous_responses = f.read()
    else:
        previous_responses = None
    question = Template(dynamic_query).render(previous_responses=previous_responses)
    
    full_pdf_response = query_llm_about_document(llm=llm,pdf_pages=pdf_pages, question=question,output=output)
    # verify that the definitions at the response explain themselves
    # 
    with open("files/prompts/pdf_parsing/langchain_verification_prompt.txt") as f:
        verification_prompt = f.read()
    
    question = Template(verification_prompt).render(clinical_pipeline=full_pdf_response)
    
    
    verified_pdf_response = query_llm_about_document(llm=llm,pdf_pages=pdf_pages, question=question,output=output)
    # now combine the two responses
    with open(os.path.join(output,"final_pipeline.txt"),"w",encoding="utf8") as f:
        f.write(verified_pdf_response)
    # verify that the responses are OK
        
    
    
def query_llm_about_fig(llm: RateLimitedAzureChatOpenAI, fig_image: str) -> str:
    
    with open("files/prompts/pdf_parsing/langchain_image_figure_prompt.txt") as f:
        query = f.read()
    # fill in the query using Tenmplate
    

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
    return response.content


def query_llm_hello_world(llm: RateLimitedAzureChatOpenAI) -> str:
    query = "hello world"
    response = None
    while response is None:
        try:
            response = llm.invoke([query], max_tokens=2048)
        except Exception as e:
            print(f"Error invoking LLM hello world: {e}")
            response = None
    return response.content



def query_llm_about_document(llm: RateLimitedAzureChatOpenAI, pdf_pages: Any, question: str, output: str) -> str:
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
            
    with open(os.path.join(output,"responses.txt"), "a",encoding="utf8") as f:
        f.write(f"Prompt: {question}\n")
        f.write(f"Response: {response}\n\n")
    return response






if __name__ == "__main__":
    main()