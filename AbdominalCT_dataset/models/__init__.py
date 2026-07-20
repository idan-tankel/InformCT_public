"""LLM provider registry for InformCT.

All imports are lazy (inside ``load_llm``) so that missing optional
dependencies or absent credential files do not break the import of this
module.

Supported provider types
------------------------
* ``"azure"``         – Azure OpenAI via ``RateLimitedAzureChatOpenAI``
* ``"local_openai"``  – Any OpenAI-compatible local server (e.g. LM Studio)
* ``"medgemma"``      – Google MedGemma via ``HuggingFacePipeline`` (dedicated
                        wrapper; kept separate because Gemma-family models
                        required non-standard chat-template handling)
* ``"huggingface"``   – Generic HuggingFace text-generation model wrapped in
                        ``ChatHuggingFace`` (requires ``model_id`` kwarg)
* ``"ollama"``        – LLaMA / any Ollama-hosted model via ``ChatOllama``
                        (requires a running ``ollama`` server)
* ``"llamacpp"``      – Fully-offline GGUF model via ``ChatLlamaCpp``
                        (requires ``model_path`` kwarg and ``llama-cpp-python``)
"""

from typing import Any


def load_llm(type: str, **kwargs: Any):
    """Instantiate and return a LangChain-compatible LLM.

    Parameters
    ----------
    type:
        Provider identifier string (see module docstring for the full list).
    **kwargs:
        Provider-specific keyword arguments forwarded to the underlying
        constructor.  Common examples:

        - ``model_id`` (str) – HuggingFace Hub model ID for ``"huggingface"``
        - ``model`` (str) – Ollama model name for ``"ollama"``
        - ``model_path`` (str) – path to GGUF file for ``"llamacpp"``
        - ``base_url`` (str) – server URL for ``"ollama"`` / ``"local_openai"``
        - ``temperature`` (float) – sampling temperature

    Returns
    -------
    A LangChain ``BaseChatModel`` instance.
    """
    if type == "medgemma":
        import torch
        from langchain_huggingface import HuggingFacePipeline

        llm = HuggingFacePipeline.from_model_id(
            model_id="google/medgemma-27b-text-it",
            task="text-generation",
            device_map="auto",
            model_kwargs={
                "trust_remote_code": True,
                "low_cpu_mem_usage": True,
            },
            pipeline_kwargs={
                "max_new_tokens": kwargs.get("max_new_tokens", 1024),
                "top_k": kwargs.get("top_k", 64),
                "temperature": kwargs.get("temperature", 0.1),
                "do_sample": True,
                "pad_token_id": 50256,
            },
        )
        return llm

    elif type == "azure":
        from .azure import RateLimitedAzureChatOpenAI

        return RateLimitedAzureChatOpenAI(
            api_key=kwargs.pop("api_key", "xxx"),
            temperature=kwargs.pop("temperature", 0),
            max_retries=kwargs.pop("max_retries", 3),
            streaming=kwargs.pop("streaming", True),
            **kwargs,
        )

    elif type == "local_openai":
        from .LocalOpenAIServer import LocalAIServer

        return LocalAIServer(
            temperature=kwargs.pop("temperature", 0),
            max_retries=kwargs.pop("max_retries", 3),
            streaming=kwargs.pop("streaming", True),
            **kwargs,
        )

    elif type == "huggingface":
        from .huggingface import create_huggingface_chat_model

        if "model_id" not in kwargs:
            raise ValueError(
                "The 'huggingface' provider requires a 'model_id' keyword argument, "
                "e.g. model_id='meta-llama/Llama-3.2-3B-Instruct'."
            )
        return create_huggingface_chat_model(**kwargs)

    elif type == "ollama":
        from .ollama import OllamaModel

        return OllamaModel(**kwargs)

    elif type == "llamacpp":
        from .llamacpp import LlamaCppModel

        if "model_path" not in kwargs:
            raise ValueError(
                "The 'llamacpp' provider requires a 'model_path' keyword argument "
                "pointing to a local GGUF file, "
                "e.g. model_path='./models/llama-3.2-3B-Q4_K_M.gguf'."
            )
        return LlamaCppModel.create(**kwargs)

    else:
        supported = ["azure", "local_openai", "medgemma", "huggingface", "ollama", "llamacpp"]
        raise ValueError(
            f"Unknown LLM provider type '{type}'. "
            f"Supported types: {supported}"
        )

    