import uuid,base64
import requests
import os,sys
from keys.gehc_azure_keys import APP_CLIENT_ID,APP_CLIENT_SECRET,IDAM_TOKEN_URL,LLM_APP_AUDIENCE
from langchain_openai.chat_models import AzureChatOpenAI
from keys.gehc_azure_keys import APIM_KEY, OPENAI_DEPLOYMENT_MODEL
# from langchain_community.chat_models import AzureChatOpenAI
from langchain.schema import HumanMessage
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type
)
from typing import List,Optional
import openai
import cachetools.func


try:
    from keys.gehc_azure_keys import (
    APP_CLIENT_ID, APP_CLIENT_SECRET, OPENAI_ENDPOINT, OPENAI_AZURE_API_VERSION
    )
    os.environ["APP_CLIENT_ID"] = APP_CLIENT_ID
    os.environ["APP_CLIENT_SECRET"] = APP_CLIENT_SECRET
    os.environ["OPENAI_API_VERSION"] = OPENAI_AZURE_API_VERSION
    os.environ["AZURE_OPENAI_ENDPOINT"] = OPENAI_ENDPOINT
except ModuleNotFoundError:
    print("Module keys.gehc_azure_keys not found. Please ensure the module is available.")
    sys.exit(1)

@cachetools.func.ttl_cache(ttl=1 * 60)
def get_token():
    """ Get the token for the Azure OpenAI API. """
    payload = f'grant_type=client_credentials&client_id={APP_CLIENT_ID}&client_secret={APP_CLIENT_SECRET}&scope={uuid.uuid4()}'
    headers = {
        'Content-Type': 'application/x-www-form-urlencoded'
    }
    response = requests.request("POST", IDAM_TOKEN_URL, headers=headers, data=payload, verify=True)
    token = response.json()['access_token']
    # Token exchange.
    payload = f'grant_type=token_exchange&token={token}&audience={LLM_APP_AUDIENCE}&scope={uuid.uuid4()}'
    basic_auth_creds = f"{APP_CLIENT_ID}:{APP_CLIENT_SECRET}"
    basic_auth_creds = base64.b64encode(basic_auth_creds.encode()).decode("ascii")
    headers = {
        'Content-Type': 'application/x-www-form-urlencoded',
        'Authorization': f'Basic {basic_auth_creds}'
    }

    response = requests.request("POST", IDAM_TOKEN_URL, headers=headers, data=payload, verify=False)
    token = response.json()['access_token']
    return token


class RateLimitedAzureChatOpenAI(AzureChatOpenAI):
    """Custom Azure ChatOpenAI class with built-in rate limit handling"""
    

    def __init__(self, azure_deployment: str = None, default_headers: dict = None, api_key: str = "xxx", api_version: str = None, **kwargs):
        """Initialize with dynamic token fetching"""
        
        # kwargs['openai_api_key'] = get_token()
        token = get_token()
        if default_headers is None:
            default_headers = {
            'Authorization': f'Bearer {token}',
            'Content-Type': 'application/json',
            'Ocp-Apim-Subscription-Key': APIM_KEY
            }
        if azure_deployment is None:
            azure_deployment = OPENAI_DEPLOYMENT_MODEL
        if api_version is None:
            api_version = OPENAI_AZURE_API_VERSION
        

        super().__init__(
            azure_deployment=OPENAI_DEPLOYMENT_MODEL,
            default_headers=default_headers,
            api_key=api_key,
            api_version=api_version,
            **kwargs
        )
    @retry(
        retry=retry_if_exception_type(openai.RateLimitError),
        wait=wait_exponential(multiplier=1, min=4, max=60),
        stop=stop_after_attempt(5)
    )
    def _generate(self, messages: List[HumanMessage], stop: Optional[List[str]] = None,**generation_kwargs):
        """Override _generate with retry logic"""
        try:
            return super()._generate(messages=messages, stop=stop,**generation_kwargs)
        except openai.RateLimitError as e:
            print(f"Rate limit hit, retrying with exponential backoff: {str(e)}")
            raise  # Re-raise for retry decorator to catch


def invoke_with_retry(llm: AzureChatOpenAI, prompt, retries=3):
    """invoke_with_retry t

    Parameters
    ----------
    llm : AzureChatOpenAI
        Could be also a Chain!
    input_data : _type_
        _description_
    retries : int, optional
        _description_, by default 3

    Returns
    -------
    _type_
        _description_
    """    
    for attempt in range(retries):
        try:
            result = llm.invoke(prompt)
            if hasattr(result, 'content'):
                return result.content
            else:
                return result
        except Exception as e:
            print(f"An error occurred: {e}. Retrying ({attempt + 1}/{retries})...")
    print("Failed to get a response after several attempts.")
    return None