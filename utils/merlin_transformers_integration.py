from transformers import AutoModelForPreTraining
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
from transformers import PreTrainedModel, PretrainedConfig
from transformers import AutoModel, AutoTokenizer
from transformers.modeling_outputs import BaseModelOutputWithPooling
from typing import Optional, Tuple, Union, Dict
from nltk.tokenize import wordpunct_tokenize
import torch
import torch.nn as nn
import torchvision
from merlin.models.i3res import I3ResNet
import copy

# First, let's create configs for each encoder
class MerlinVisionConfig(PretrainedConfig):
    model_type = "merlin_vision"
    
    def __init__(
        self,
        hidden_size: int = 512,
        class_nb: int = 1692,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.hidden_size = hidden_size
        self.class_nb = class_nb

class MerlinTextConfig(PretrainedConfig):
    model_type = "merlin_text"
    
    def __init__(
        self,
        hidden_size: int = 768,
        output_size: int = 512,
        base_model: str = "yikuan8/Clinical-Longformer",
        **kwargs
    ):
        super().__init__(**kwargs)
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.base_model = base_model

# Now create the encoder classes
class MerlinVisionEncoder(PreTrainedModel):
    config_class = MerlinVisionConfig
    base_model_prefix = "merlin_vision"

    def __init__(self, config: MerlinVisionConfig):
        super().__init__(config)
        resnet = torchvision.models.resnet152(pretrained=True)
        self.i3_resnet = I3ResNet(
            copy.deepcopy(resnet), 
            class_nb=config.class_nb, 
            conv_class=True
        )

    def forward(
        self,
        pixel_values: Optional[torch.FloatTensor] = None,
        **kwargs
    ) -> Union[Tuple, BaseModelOutputWithPooling]:
        contrastive_features, ehr_features = self.i3_resnet(pixel_values)
        
        return BaseModelOutputWithPooling(
            last_hidden_state=contrastive_features,
            pooler_output=ehr_features,
        )

class MerlinTextEncoder(PreTrainedModel):
    config_class = MerlinTextConfig
    base_model_prefix = "merlin_text"

    def __init__(self, config: MerlinTextConfig):
        super().__init__(config)
        self.tokenizer = AutoTokenizer.from_pretrained(config.base_model)
        self.text_encoder = AutoModel.from_pretrained(config.base_model)
        self.text_encoder.gradient_checkpointing_enable()
        self.linear_layer = nn.Linear(config.hidden_size, config.output_size)

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        **kwargs
    ) -> Union[Tuple, BaseModelOutputWithPooling]:
        outputs = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **kwargs
        )
        
        text_embeddings = outputs.last_hidden_state[:, 0, :]
        projected_embeddings = self.linear_layer(text_embeddings)

        return BaseModelOutputWithPooling(
            last_hidden_state=text_embeddings,
            pooler_output=projected_embeddings,
        )

    def prepare_text_inputs(self, texts):
        texts = [self.sanitize_report(text) for text in texts]
        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
        )
        return {k: v.to(self.device) for k, v in inputs.items()}
    
    @staticmethod
    def sanitize_report(report):
        report = report.lower()
        return " ".join(wordpunct_tokenize(report))



class MerlinConfig(PretrainedConfig):
    model_type = "merlin"
    
    def __init__(
        self,
        vision_config=None,
        text_config=None,
        **kwargs
    ):
        super().__init__(**kwargs)
        if vision_config is None:
            vision_config = {}
        if text_config is None:
            text_config = {}
            
        self.vision_config = MerlinVisionConfig(**vision_config)
        self.text_config = MerlinTextConfig(**text_config)


# Main Merlin model that combines both encoders
class MerlinModel(PreTrainedModel):
    config_class = MerlinConfig
    base_model_prefix = "merlin"

    def __init__(self, config: MerlinConfig):
        super().__init__(config)
        self.vision_encoder = MerlinVisionEncoder(config.vision_config)
        self.text_encoder = MerlinTextEncoder(config.text_config)

    def forward(
        self,
        pixel_values: Optional[torch.FloatTensor] = None,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        **kwargs
    ) -> Dict[str, Optional[BaseModelOutputWithPooling]]:
        vision_outputs = None
        text_outputs = None

        if pixel_values is not None:
            vision_outputs = self.vision_encoder(pixel_values)

        if input_ids is not None:
            text_outputs = self.text_encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **kwargs
            )

        return {
            "vision_outputs": vision_outputs,
            "text_outputs": text_outputs
        }

# Register the models
def register_model():
    CONFIG_MAPPING.register("merlin_vision", MerlinVisionConfig)
    CONFIG_MAPPING.register("merlin_text", MerlinTextConfig)
    CONFIG_MAPPING.register("merlin", MerlinConfig)
    AutoModelForPreTraining.register(MerlinVisionConfig, MerlinVisionEncoder)
    AutoModelForPreTraining.register(MerlinTextConfig, MerlinTextEncoder)
    AutoModelForPreTraining.register(MerlinConfig, MerlinModel)
    
def create_model():
    model_name = "merlin"
    config = CONFIG_MAPPING[model_name]()
    model = AutoModelForPreTraining.from_config(config)
    model = model.to("cuda")
    model = model.eval()
    
    return model
    