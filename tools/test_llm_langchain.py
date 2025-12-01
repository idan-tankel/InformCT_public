import sys
import os
# https://python.langchain.com/docs/integrations/tools/python/
sys.path.insert(0, ".")
from core.utils.azure_openai_utils import get_token, RateLimitedAzureChatOpenAI, invoke_with_retry

# Load configuration from environment variables or keys module (backward compatibility)
try:
    from keys.azure_keys import (
        APIM_KEY, OPENAI_DEPLOYMENT_MODEL,
        APP_CLIENT_ID, APP_CLIENT_SECRET, OPENAI_ENDPOINT, OPENAI_AZURE_API_VERSION
    )
except (ModuleNotFoundError, ImportError):
    print("Keys module not found. Using environment variables for configuration.")
    print("See CONFIG_TEMPLATE.md for setup instructions.")
    APIM_KEY = os.environ.get('AZURE_OPENAI_API_KEY', '')
    OPENAI_DEPLOYMENT_MODEL = os.environ.get('AZURE_OPENAI_DEPLOYMENT_MODEL', 'gpt-4')
    APP_CLIENT_ID = os.environ.get('AZURE_APP_CLIENT_ID', '')
    APP_CLIENT_SECRET = os.environ.get('AZURE_APP_CLIENT_SECRET', '')
    OPENAI_ENDPOINT = os.environ.get('AZURE_OPENAI_ENDPOINT', '')
    OPENAI_AZURE_API_VERSION = os.environ.get('AZURE_OPENAI_API_VERSION', '2023-05-15')
    
    if not APIM_KEY:
        print("Error: Azure OpenAI API key not found. Please set AZURE_OPENAI_API_KEY environment variable.")
        sys.exit(1)

os.environ["APP_CLIENT_ID"] = APP_CLIENT_ID
os.environ["APP_CLIENT_SECRET"] = APP_CLIENT_SECRET
os.environ["OPENAI_API_VERSION"] = OPENAI_AZURE_API_VERSION
os.environ["AZURE_OPENAI_ENDPOINT"] = OPENAI_ENDPOINT



def main():
    """
    Input: checklist, meta info, scan info, patient info
    Output: parsed code
    """
    # future: parse the document to add instructiont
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

    output = llm.invoke("hello world")
    print(output.content)
    


if __name__ == "__main__":
    main()

