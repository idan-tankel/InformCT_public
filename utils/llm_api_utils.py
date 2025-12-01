import os.path
import requests
import base64
import pandas as pd
import json
import cachetools.func
import uuid

# Azure OpenAI Configuration - Load from environment variables
# For setup instructions, see CONFIG_TEMPLATE.md
def get_azure_config():
    """Load Azure OpenAI configuration from environment variables."""
    config = {
        'APIM_KEY': os.environ.get('AZURE_OPENAI_API_KEY', ''),
        'APP_CLIENT_ID': os.environ.get('AZURE_APP_CLIENT_ID', ''),
        'APP_CLIENT_SECRET': os.environ.get('AZURE_APP_CLIENT_SECRET', ''),
        'IDAM_TOKEN_URL': os.environ.get('AZURE_IDAM_TOKEN_URL', ''),
        'LLM_APP_AUDIENCE': os.environ.get('AZURE_LLM_APP_AUDIENCE', ''),
        'OPENAI_AZURE_API_VERSION': os.environ.get('AZURE_OPENAI_API_VERSION', '2023-05-15'),
        'OPENAI_DEPLOYMENT_MODEL': os.environ.get('AZURE_OPENAI_DEPLOYMENT_MODEL', 'gpt-4'),
        'OPENAI_ENDPOINT': os.environ.get('AZURE_OPENAI_ENDPOINT', '')
    }
    return config

# Try to import from keys module if it exists (backward compatibility)
try:
    from keys.azure_keys import (
        APIM_KEY, APP_CLIENT_ID, APP_CLIENT_SECRET, IDAM_TOKEN_URL,
        LLM_APP_AUDIENCE, OPENAI_AZURE_API_VERSION, OPENAI_DEPLOYMENT_MODEL, OPENAI_ENDPOINT
    )
except ImportError:
    # Use environment variables if keys module doesn't exist
    _config = get_azure_config()
    APIM_KEY = _config['APIM_KEY']
    APP_CLIENT_ID = _config['APP_CLIENT_ID']
    APP_CLIENT_SECRET = _config['APP_CLIENT_SECRET']
    IDAM_TOKEN_URL = _config['IDAM_TOKEN_URL']
    LLM_APP_AUDIENCE = _config['LLM_APP_AUDIENCE']
    OPENAI_AZURE_API_VERSION = _config['OPENAI_AZURE_API_VERSION']
    OPENAI_DEPLOYMENT_MODEL = _config['OPENAI_DEPLOYMENT_MODEL']
    OPENAI_ENDPOINT = _config['OPENAI_ENDPOINT']

key_file_path = 'api.key'



def read_key(key_file_path):
    with open(key_file_path, 'r') as file:
        api_key = file.read().strip()  # .strip() removes any leading/trailing whitespace
    return api_key

# Function to encode the image
def encode_image(image_path):
  with open(image_path, "rb") as image_file:
    return base64.b64encode(image_file.read()).decode('utf-8')

def query_gpt4V(image_path: str, prompt: str, api_key: str):
    # Getting the base64 string
    base64_image = encode_image(image_path)

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }

    payload = {
        "model": "gpt-4-vision-preview",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": prompt
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64_image}"
                        }
                    }
                ]
            }
        ],
        "max_tokens": 300
    }

    response = requests.post("https://api.openai.com/v1/chat/completions", headers=headers, json=payload, verify=False)

    answer = response.json()["choices"][0]["message"]["content"]
    print(answer)

# def query_gpt_json(prompt_system: str, prompt_main: str, api_key: str):
#
#     client = OpenAI(api_key=api_key)
#
#     # create a completion, but use verify certificates as False
#     response = client.chat.completions.create(
#         model="gpt-3.5-turbo-0125",
#         response_format={"type": "json_object"},
#         messages=[
#             {"role": "system", "content": prompt_system},
#             {"role": "user", "content": prompt_main}
#         ]
#     )
#     answer = response.choices[0].message.content
#
#     return answer

def query_gpt_json_via_requests(prompt_system: str, prompt_main: str, api_key: str, model_name: str = "gpt-4-turbo-preview"):
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    data = {
        "model": model_name, #"gpt-4-turbo-preview",  #"gpt-3.5-turbo-0125",      # "gpt-4",    # "gpt-3.5-turbo-0125",
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": prompt_system},
            {"role": "user", "content": prompt_main}
        ]
    }

    response = requests.post("https://api.openai.com/v1/chat/completions",
                             json=data, headers=headers, verify=False)  # This disables SSL certificate verification

    if response.status_code == 200:
        answer_json = response.json()
        return answer_json['choices'][0]['message']['content']
    else:
        raise Exception(f"Failed to query GPT-3 API: {response.text}")





# main
if "__main__" == __name__:
    #test_gpt()
    api_key = read_key(key_file_path)

    # 1
    # report_path = "samples/BIMCV/S329487.json"
    # report_path = "samples/BIMCV/S329487_Eyal.json"
    # # Convert the report to a string
    # with open(report_path, 'r') as file:
    #     report = file.read().strip()
    #
    # image_path = "sub-S329487_ses-E59793_run-1_bp-chest_ct_frames2/axial_20.png"
    # ct_prompt = ("You are a helpful medical imaging assistant, skilled to analyze CT images."
    #              "Here is a CT frame, taken from the axial view, and a report that was written for the entire volume scan: "
    #              f"\n {report} \n"
    #              "Which part of the report, if any, is related to the specific image?"
    #              )
    # query_gpt4V(image_path, ct_prompt, api_key)


    # 2
    prompt_system = "You are a helpful medical imaging assistant, skilled to analyze CT images."
    prompt_file_path = "files/prompts/prompt_findings_Eyal_20240409.txt"
    csv_file_path = "samples/BIMCV/vl_csv.csv"
    num_cases = 10
    model_name = "gpt-4-turbo-preview"
    output_dir = "outputs"

    # create the output directory
    os.makedirs(output_dir, exist_ok=True)

    with open(prompt_file_path, 'r') as file:
        prompt_main = file.read().strip()
    # read csv
    df = pd.read_csv(csv_file_path)


    # Select a subset of the data randomly
    df = df.sample(n=num_cases)
    # get the "participant" and "report" columns
    for index, row in df.iterrows():
        participant = row["participant"]
        report = row["report"]
        print(f"----------- Participant ------------: {participant}")

        prompt_main = prompt_main.format(report)
        print(f"Prompt:\n {prompt_main}")
        # save the main prompt to a file
        prompt_file = os.path.join(output_dir, f"{participant}_prompt.txt")
        with open(prompt_file, 'w') as file:
            file.write(prompt_main)

        answer = query_gpt_json_via_requests(prompt_system, prompt_main, api_key, model_name)
        answer_dict = json.loads(answer)
        print(f"Answer:\n {answer_dict}")
        # save the answer to a file
        output_file = os.path.join(output_dir, f"{participant}_output.json")
        with open(output_file, 'w') as file:
            json.dump(answer_dict, file, indent=4)



    #prompt_main = prompt_main.format()




@cachetools.func.ttl_cache(ttl=1 * 60)
def get_token():
    """ Get the token for the Azure OpenAI API. """
    payload = f'grant_type=client_credentials&client_id={APP_CLIENT_ID}&client_secret={APP_CLIENT_SECRET}&scope={uuid.uuid4()}'
    headers = {
        'Content-Type': 'application/x-www-form-urlencoded'
    }
    response = requests.request("POST", IDAM_TOKEN_URL, headers=headers, data=payload, verify=False)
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