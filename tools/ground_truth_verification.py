# 
import pandas as pd
import sys
sys.path.insert(0, ".")
from core.utils.azure_openai_utils import get_token, RateLimitedAzureChatOpenAI
from utils.config_helper import load_azure_config, setup_environment

# Load Azure configuration
config = setup_environment()
APIM_KEY = config['APIM_KEY']
OPENAI_DEPLOYMENT_MODEL = config['OPENAI_DEPLOYMENT_MODEL']
OPENAI_AZURE_API_VERSION = config['OPENAI_AZURE_API_VERSION']
    
token = get_token()
default_headers = {
        'Authorization': f'Bearer {token}',
        'Content-Type': 'application/json',
        'Ocp-Apim-Subscription-Key': APIM_KEY
    }

def ask_questions_from_csv(csv_file_path, question,**question_kwargs):
    llm = RateLimitedAzureChatOpenAI(temperature=0, azure_deployment=OPENAI_DEPLOYMENT_MODEL,
                                     default_headers=default_headers,
                                     api_key="xxx",
                                     api_version=OPENAI_AZURE_API_VERSION, async_client=False)
    df = pd.read_csv(csv_file_path)
    # that is a free text version of the report
    df["lesion_size_mentioned"] = df["report"].apply(lambda x: llm(question.format(text=x, **question_kwargs)))
    df.lesion_size_mentioned.describe()

organ = "lung noodle"
question = "Is the exact value of {organ} size is mentioned in the following report?\n\n{text}\n\nReply one of [Yes / No]"
ask_questions_from_csv("data_csv.csv", organ=organ, question=question)