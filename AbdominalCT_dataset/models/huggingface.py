"""Generic HuggingFace chat model provider.

Wraps any HuggingFace text-generation model in a LangChain ``ChatHuggingFace``
interface so it is fully compatible with the rest of the codebase (returns
``AIMessage`` objects with a ``.content`` attribute, supports
``with_structured_output``, tool-calling, etc.).

Usage via ``load_llm``
----------------------
>>> llm = load_llm("huggingface", model_id="meta-llama/Llama-3.2-3B-Instruct")
>>> llm.invoke("Hello!")

Notes on MedGemma
-----------------
``google/medgemma-27b-text-it`` has its own dedicated wrapper in
``models/medgemma.py`` that extends ``HuggingFacePipeline`` directly.  At the
time of writing, Gemma-family models applied chat templates in an atypical way
that caused ``ChatHuggingFace`` to produce malformed prompts.  If you pass a
MedGemma model ID here and observe garbled outputs, fall back to the dedicated
``medgemma`` type instead.
"""

from typing import Any, Dict, List, Optional

from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline


def create_huggingface_chat_model(
    model_id: str,
    task: str = "text-generation",
    max_new_tokens: int = 1024,
    temperature: float = 0.1,
    top_k: int = 50,
    device_map: str = "auto",
    max_memory: Optional[Dict[Any, str]] = None,
    model_kwargs: Optional[Dict[str, Any]] = None,
    **pipeline_kwargs: Any,
) -> ChatHuggingFace:
    """Build a ``ChatHuggingFace`` model backed by a local HuggingFace pipeline.

    Parameters
    ----------
    model_id:
        HuggingFace Hub model ID, e.g. ``"meta-llama/Llama-3.2-3B-Instruct"``.
    task:
        Pipeline task.  ``"text-generation"`` covers all causal-LM models.
    max_new_tokens:
        Maximum number of tokens the model may generate.
    temperature:
        Sampling temperature (lower = more deterministic).
    top_k:
        Top-k sampling parameter.
    device_map:
        ``transformers`` device-map strategy.  ``"auto"`` distributes the
        model across all available GPUs / CPU automatically.
    max_memory:
        Per-device memory budget passed to ``from_pretrained``, e.g.
        ``{0: "48GB", "cpu": "16GB"}``.
    model_kwargs:
        Extra keyword arguments forwarded to ``AutoModelForCausalLM.from_pretrained``.
    **pipeline_kwargs:
        Additional keyword arguments forwarded to the ``transformers`` pipeline
        (e.g. ``do_sample=True``, ``repetition_penalty=1.1``).

    Returns
    -------
    ChatHuggingFace
        A LangChain chat model that returns ``AIMessage`` objects.
    """
    generation_kwargs: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "top_k": top_k,
        "temperature": temperature,
        **pipeline_kwargs,
    }

    from_model_kwargs: Dict[str, Any] = {
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }
    if model_kwargs:
        from_model_kwargs.update(model_kwargs)

    pipeline = HuggingFacePipeline.from_model_id(
        model_id=model_id,
        task=task,
        device_map=device_map,
        max_memory=max_memory,
        model_kwargs=from_model_kwargs,
        pipeline_kwargs=generation_kwargs,
    )

    return ChatHuggingFace(llm=pipeline)
