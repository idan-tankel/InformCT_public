"""Fully-offline LLaMA / GGUF model provider via llama.cpp.

This backend runs models locally without any network connectivity or external
server.  It uses the ``llama-cpp-python`` library to load GGUF-format model
weights directly.

Prerequisites
-------------
Install ``llama-cpp-python`` (CPU build)::

    pip install llama-cpp-python

GPU-accelerated build (CUDA)::

    CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python

Download a GGUF model file from HuggingFace Hub, e.g.::

    huggingface-cli download \\
        bartowski/Meta-Llama-3.2-3B-Instruct-GGUF \\
        Meta-Llama-3.2-3B-Instruct-Q4_K_M.gguf \\
        --local-dir ./models

Usage via ``load_llm``
----------------------
>>> llm = load_llm(
...     "llamacpp",
...     model_path="./models/Meta-Llama-3.2-3B-Instruct-Q4_K_M.gguf",
... )
>>> llm.invoke("Hello!")

Notes
-----
* This wrapper uses ``langchain_community.chat_models.ChatLlamaCpp``, which
  applies the model's chat template internally and returns ``AIMessage``
  objects — consistent with all other providers in this codebase.
* Vision / multimodal inputs are **not** supported via this backend.  Image
  queries in ``parse_guidelines.py`` are skipped automatically when this
  provider is active.
"""

import warnings
from typing import Any, List, Optional


class LlamaCppModel:
    """Factory for a ``ChatLlamaCpp`` chat model loaded from a local GGUF file.

    Instantiate via ``load_llm("llamacpp", model_path=...)``.  The class
    itself is not a LangChain model — call :py:meth:`create` (or use the
    factory) to obtain the actual ``ChatLlamaCpp`` instance.
    """

    @staticmethod
    def create(
        model_path: str,
        n_ctx: int = 4096,
        n_gpu_layers: int = 0,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        **kwargs: Any,
    ):
        """Create a ``ChatLlamaCpp`` instance from a GGUF model file.

        Parameters
        ----------
        model_path:
            Absolute or relative path to the ``.gguf`` model file.
        n_ctx:
            Context window size in tokens.  Increase for long documents.
        n_gpu_layers:
            Number of transformer layers to offload to GPU.  Set to ``-1``
            to offload all layers (requires a GPU with enough VRAM).
        temperature:
            Sampling temperature.
        max_tokens:
            Maximum number of tokens to generate.
        **kwargs:
            Additional keyword arguments forwarded to ``ChatLlamaCpp``.

        Returns
        -------
        ChatLlamaCpp
            A LangChain chat model that returns ``AIMessage`` objects.
        """
        try:
            # langchain_community is deprecated but ChatLlamaCpp has not yet
            # been migrated to a standalone package.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                from langchain_community.chat_models.llamacpp import ChatLlamaCpp
        except ImportError as exc:
            raise ImportError(
                "langchain-community is required for the llamacpp backend.  "
                "Install it with: pip install langchain-community"
            ) from exc

        return ChatLlamaCpp(
            model_path=model_path,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )
