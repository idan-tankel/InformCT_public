"""LLaMA / open-source LLM provider via a locally running Ollama server.

Ollama (https://ollama.com) is the most convenient way to run LLaMA and other
open-weight models locally.  It handles model downloading, quantisation, and
GPU allocation automatically, and exposes a simple HTTP API that this wrapper
talks to through ``langchain_ollama.ChatOllama``.

Quick start
-----------
1. Install Ollama: https://ollama.com/download
2. Pull a model: ``ollama pull llama3.2``
3. Ollama starts automatically and listens on ``http://localhost:11434``.

Usage via ``load_llm``
----------------------
>>> llm = load_llm("ollama", model="llama3.2")
>>> llm.invoke("Hello!")

Supported vision models (for ``parse_guidelines.py``)
------------------------------------------------------
Pass ``model="llava"`` (or any Ollama vision model) to enable image analysis
in document-parsing pipelines.  Text-only models silently skip image queries.
"""

from typing import Any, List, Optional

import openai
from langchain_ollama import ChatOllama
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential


_OLLAMA_VISION_MODELS = frozenset(
    {
        "llava",
        "llava:7b",
        "llava:13b",
        "llava:34b",
        "llava-llama3",
        "llava-phi3",
        "moondream",
        "bakllava",
    }
)


class OllamaModel(ChatOllama):
    """``ChatOllama`` subclass with exponential-backoff retry on rate-limit errors.

    Parameters
    ----------
    model:
        Ollama model name, e.g. ``"llama3.2"``, ``"llama3.1:70b"``, ``"mistral"``.
    base_url:
        URL of the Ollama HTTP API.  Defaults to ``http://localhost:11434``.
    temperature:
        Sampling temperature.  Use ``0`` for deterministic outputs.
    num_predict:
        Maximum number of tokens to generate (equivalent to ``max_new_tokens``).
    **kwargs:
        Any additional keyword arguments accepted by ``ChatOllama``.
    """

    def __init__(
        self,
        model: str = "llama3.2",
        base_url: str = "http://localhost:11434",
        temperature: float = 0,
        num_predict: int = 1024,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model=model,
            base_url=base_url,
            temperature=temperature,
            num_predict=num_predict,
            **kwargs,
        )

    @property
    def supports_vision(self) -> bool:
        """Return True if this model can process image inputs."""
        return self.model.lower() in _OLLAMA_VISION_MODELS

    @retry(
        retry=retry_if_exception_type((openai.RateLimitError, ConnectionError)),
        wait=wait_exponential(multiplier=1, min=4, max=60),
        stop=stop_after_attempt(5),
    )
    def _generate(self, messages, stop: Optional[List[str]] = None, **generation_kwargs):
        """Override ``_generate`` with automatic retry on transient errors."""
        return super()._generate(messages=messages, stop=stop, **generation_kwargs)
