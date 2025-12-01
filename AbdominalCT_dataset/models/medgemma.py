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
