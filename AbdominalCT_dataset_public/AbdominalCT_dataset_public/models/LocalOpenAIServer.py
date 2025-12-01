import uuid,base64
import requests
import os,sys
from keys.gehc_azure_keys import APP_CLIENT_ID,APP_CLIENT_SECRET,IDAM_TOKEN_URL,LLM_APP_AUDIENCE
from langchain_openai.chat_models import ChatOpenAI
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
    return "lm-studio"


class LocalAIServer(ChatOpenAI):
    """Custom Azure ChatOpenAI class with built-in rate limit handling"""
    

    def __init__(self, azure_deployment: str = None, default_headers: dict = None, api_key: str = "xxx", api_version: str = None, **kwargs):
        """Initialize with dynamic token fetching"""
        
        # kwargs['openai_api_key'] = get_token()
        token = get_token()
        

        super().__init__(base_url="http://localhost:1234/v1", api_key=token)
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


def invoke_with_retry(llm , prompt, retries=3):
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