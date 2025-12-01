from langchain_huggingface import HuggingFacePipeline
from .azure import RateLimitedAzureChatOpenAI
from .LocalOpenAIServer import LocalAIServer
def load_llm(type):
    if type == "medgemma":
        import torch
        # Determine the best device
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        llm = HuggingFacePipeline.from_model_id(
        model_id="google/medgemma-27b-text-it",
        task="text-generation",
        device_map="auto",  # Explicitly set device
        model_kwargs={
            # "torch_dtype": torch.float16 if device == "cuda" else torch.float32,
            "trust_remote_code": True,
            "low_cpu_mem_usage": True,
        },
        pipeline_kwargs={
            "max_new_tokens": 1024,
            "top_k": 64,
            "temperature": 0.1,
            "do_sample": True,
            "pad_token_id": 50256,  # Add padding token
        })
        return llm
    elif type == "azure":
        llm = RateLimitedAzureChatOpenAI(
            api_key="xxx",
            temperature=0,
            max_retries=3,
            streaming=True,  # Adding streaming for better monitoring
        )
        return llm
    elif type == "local_openai":
        llm = LocalAIServer(
            temperature=0,
            max_retries=3,
            streaming=True,
        )
        return llm
    
    