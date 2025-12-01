# from openai import OpenAI
from typing import Literal
import httpx
from openai import AzureOpenAI
import cachetools.func
from openai.types.chat.completion_create_params import ResponseFormat
import requests
from torch import nn
import io
import base64
from PIL import Image
import numpy as np
# os.environ['REQUESTS_CA_BUNDLE'] = '/etc/ssl/certs/ca-certificates.crt'
# os.environ['SSL_CERT_DIR'] = '/etc/ssl/certs'
 
# get API key:
# with open('api.key') as f:
    # api_key = f.read().strip()
 
class OpenAIWrapper(nn.Module):
    try:
        from keys.gehc_azure_keys import APP_CLIENT_ID,APP_CLIENT_SECRET,LLM_APP_AUDIENCE,OPENAI_ENDPOINT,IDAM_TOKEN_URL,APIM_KEY,OPENAI_AZURE_API_VERSION,OPENAI_DEPLOYMENT_MODEL
        MODEL_ID = OPENAI_DEPLOYMENT_MODEL # "gpt-4-32k-beta"
    except ModuleNotFoundError:
        pass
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
    """OpenAIWrapper designed for handling openAI models (including pure text and also text + vision models)
 
    Notes
    ----------
    A valid API key must be set in advanced
    """
    def __init__(self, model, temperature, top_p, frequency_penalty, presence_penalty, stop, max_new_tokens,response_format = None,**kwargs):
        super().__init__()
        
        self.model_id = model
        self.temperature = temperature
        self.max_creation_times = 3
        self.top_p = top_p
        self.frequency_penalty = frequency_penalty
        self.response_format = response_format
        self.presence_penalty = presence_penalty
        self.stop = stop
        self.max_new_tokens = max_new_tokens
 
 
    @property
    @cachetools.func.ttl_cache(ttl=2 * 60)
    def token(self):
        """ Get the token for the Azure OpenAI API. """
        payload = f'grant_type=client_credentials&client_id={OpenAIWrapper.APP_CLIENT_ID}&client_secret={OpenAIWrapper.APP_CLIENT_SECRET}'
        headers = {
            'Content-Type': 'application/x-www-form-urlencoded'
        }
        response = requests.request("POST", OpenAIWrapper.IDAM_TOKEN_URL, headers=headers, data=payload, verify=False)
        token = response.json()['access_token']
        # Token exchange.
        payload = f'grant_type=token_exchange&token={token}&audience={OpenAIWrapper.LLM_APP_AUDIENCE}'
        basic_auth_creds = f"{OpenAIWrapper.APP_CLIENT_ID}:{OpenAIWrapper.APP_CLIENT_SECRET}"
        basic_auth_creds = base64.b64encode(basic_auth_creds.encode()).decode("ascii")
        headers = {
            'Content-Type': 'application/x-www-form-urlencoded',
            'Authorization': f'Basic {basic_auth_creds}'
        }
 
        response = requests.request("POST", OpenAIWrapper.IDAM_TOKEN_URL, headers=headers, data=payload, verify=False)
        token = response.json()['access_token']
        return token
 
    @property
    @cachetools.func.ttl_cache(ttl=4 * 60)
    def client(self):
        return AzureOpenAI(
            api_key="xxx",  # this is not really required
            azure_endpoint=OpenAIWrapper.OPENAI_ENDPOINT,
            azure_deployment=OpenAIWrapper.OPENAI_DEPLOYMENT_MODEL,
            api_version=OpenAIWrapper.OPENAI_AZURE_API_VERSION,
            http_client=httpx.Client(verify=False),
            # azure_ad_token_provider=self.get_token_on_every_request,  # supposed to be a simple functional
            # default_headers={
            #     'Authorization': f'Bearer {self.token}',
            #     'Content-Type': 'application/json',
            #     'Ocp-Apim-Subscription-Key': f'{OpenAIWrapper.APIM_KEY}'
            # }
        )
    
    def chat_completions_create(self, *args, **kwargs):
        return self.forward(*args, **kwargs)
 
    def forward(self, messages, images=None, failed_attempts_so_far=0, *args, **kwargs):
        # TODO modify messages to support the images argument with "image_url" argument
        # encode each image by the base64 and then send up that stream
        response = None
        while not response:
            try:
                response = self.client.chat.completions.create(
                    model="",
                    # response_format=ResponseFormat(type=self.response_format),
                    messages=messages,
                    temperature=self.temperature,  # 1.0, #config.codex.temperature,  0.
                    top_p=self.top_p,
                    frequency_penalty=self.frequency_penalty,
                    presence_penalty=self.presence_penalty,
                    stop=self.stop,
                    max_tokens=self.max_new_tokens,
                    extra_headers={
                        'Authorization': f'Bearer {self.token}',
                        'Content-Type': 'application/json',
                        'Ocp-Apim-Subscription-Key': f'{OpenAIWrapper.APIM_KEY}'
                    }
                )
            except Exception as e:
                # logger.error(
                print(f"Exception : {e} " +
                      f'Exception occurred when trying to generate code for an object, Starting over.')
                response = None
        output = response.choices[0].message.content
        return output
 
 
    def preprocess(self, prompt, history=None, base64_image=None, include_last_message=False,role: Literal["user","system"] = "user"):
        """prepare the prompt (raw text) and the hitory dict to be model inputs. In case of GPT4,z
        convert to
        ```json
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url","image_url":{"url":encoded_image}},
            ]
        }
 
        Args:
            prompt (_type_): _description_
            chat_history (_type_): _description_
        """
        messages = []
        if history:
            # append the history dicts elements to the messaage
            if include_last_message:
                messages += history
            else:
                messages += history[:-1]
            # do not use the last messgae, which will customly added later on
            # modify each entry of the history to the correct text format if required
        if base64_image:
            # verify that the image is base64encoded
            # image had passed the prepare_image!
            if type(base64_image) == list:
                content = [{"type": "text", "text": prompt}]
                for sample in base64_image:
                    content.append(
                        {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{sample}"}
                            }
                    )
                messages += [{
                    "role": role,
                    "content": content
                }]
                # update a few images in the chat
                # encoding
            else:
                messages += [{
                    "role": role,
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}
                        }
                    ]
                }]
        else:
            messages += [{
                "role": role,
                "content": [
                    {"type": "text", "text": prompt}
                ]
            }]
        return messages
 
    def preprocess_image(self, image_raw):
        """transfer image through base64 encode
 
        Args:
            image (_type_): _description_
        """
        if image_raw is None:
            return None
        elif type(image_raw) == list:
            # CAUTION! do not iterate over the channels
            return [self.preprocess_single_image(i) for i in image_raw]
        else:
            return self.preprocess_single_image(image_raw)
 
    def preprocess_single_image(self, image_raw):
        if isinstance(image_raw, np.ndarray):
            image = Image.fromarray(image_raw)
            image_format = "PNG"
        elif isinstance(image_raw, str):
            # image is a file
            image = Image.open(image_raw)
            image_format = "PNG"
        elif Image.isImageType(image_raw):
            image = image_raw
            image_format = "PNG"
        else:
            # assome PIL instance
            raise NotImplementedError(f"image format is not supported {image_raw}")
        # else:
        #     image = Image.open(image_raw)
        #     image_format = image.format
        # the image might be already opened in case of a video
        buffered = io.BytesIO()
        image.save(buffered, format=image_format)
        return base64.b64encode(buffered.getvalue()).decode("utf-8")
