"""Dedicated MedGemma wrapper.

This module keeps ``MedGemma`` as a direct subclass of ``HuggingFacePipeline``
rather than using the generic ``ChatHuggingFace`` wrapper in
``models/huggingface.py``.

Rationale: Gemma-family models (including MedGemma) apply a non-standard chat
template that caused ``ChatHuggingFace.apply_chat_template`` to produce
malformed prompts in tested ``transformers`` versions.  If a future
``langchain-huggingface`` release resolves this, ``MedGemma`` can be
simplified to use ``create_huggingface_chat_model``.  Until then, use the
dedicated ``"medgemma"`` type in ``load_llm()`` for MedGemma, and the generic
``"huggingface"`` type for other HuggingFace models.
"""

from langchain_huggingface import HuggingFacePipeline


class MedGemma(HuggingFacePipeline):
    def __init__(self, max_new_tokens=1000, top_k=50, temperature=0.1, **kwargs):
        max_memory = {
            0: "48GB",
            1: "48GB",
            2: "30GB", 
            3: "30GB",
            "cpu": "30GB"
        }
        
        super().__init__(
            model_id="google/medgemma-27b-text-it",
            task="text-generation",
            device_map="auto",
            max_memory=max_memory,
            pipeline_kwargs={
            "max_new_tokens": 512,
            "top_k": top_k,
            "temperature": temperature,
            **kwargs
            },
        )
