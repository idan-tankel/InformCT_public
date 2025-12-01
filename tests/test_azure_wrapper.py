import os
import sys
import base64
 
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), os.path.pardir)))
from core.utils.azure_wrapper  import OpenAIWrapper
 
def main():
    # Initialize the OpenAIWrapper with appropriate parameters
    model = "gpt-4-32k"
    temperature = 0.7
    top_p = 0.9
    frequency_penalty = 0.0
    presence_penalty = 0.0
    stop = None
    max_new_tokens = 150
    response_format = "json"
 
    openai_wrapper = OpenAIWrapper(
        model=model,
        temperature=temperature,
        top_p=top_p,
        frequency_penalty=frequency_penalty,
        presence_penalty=presence_penalty,
        stop=stop,
        max_new_tokens=max_new_tokens,
        response_format=response_format
    )
 
    # Define a visual question and an image (base64 encoded)
    question = "What is in this image?"
    image_path = "/home/guy/code/vlm_echocardiography/samples/dog.png"
    with open(image_path, "rb") as image_file:
        base64_image = base64.b64encode(image_file.read()).decode("utf-8")
 
    # Preprocess the prompt and image
    messages = openai_wrapper.preprocess(prompt=question, base64_image=base64_image)
 
    # Get the response from the model
    response = openai_wrapper.chat_completions_create(messages=messages)
 
    # Print the response
    print("Response:", response)
 
if __name__ == "__main__":
    main()
