from typing import Optional
import torch
import torch.nn as nn
from transformers import (
    MambaConfig,
    MambaModel,
    Mamba2Config,
    Mamba2Model,
    PatchTSTConfig,
    PatchTSTForClassification,
    PretrainedConfig
)
from transformers.modeling_outputs import SequenceClassifierOutput

class Conv1DClassifier(nn.Module):
    """
    A lightweight 1D Convolutional Neural Network designed for time-series features.
    Excellent at finding local temporal patterns (like formants or prosody changes).
    
    Note: Hugging Face does not provide a generic 1D CNN for arbitrary features, 
    so a custom PyTorch module is required here.
    """
    def __init__(self, input_dim: int, num_classes: int, hidden_channels: int = 128):
        super().__init__()
        self.config = PretrainedConfig(
            model_type="conv1d",
            input_dim=input_dim,
            num_classes=num_classes,
            hidden_channels=hidden_channels
        )
        
        self.conv_blocks = nn.Sequential(
            # Block 1
            nn.Conv1d(in_channels=input_dim, out_channels=hidden_channels, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            
            # Block 2
            nn.Conv1d(in_channels=hidden_channels, out_channels=hidden_channels * 2, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_channels * 2),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            
            # Block 3
            nn.Conv1d(in_channels=hidden_channels * 2, out_channels=hidden_channels * 2, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_channels * 2),
            nn.ReLU(),
        )
        
        # Global Average Pooling reduces (Batch, Channels, Time) -> (Batch, Channels)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(hidden_channels * 2, num_classes)
        self.num_classes = num_classes
        self.loss_fct = None

    def forward(
        self, 
        input_values: torch.FloatTensor, 
        labels: Optional[torch.LongTensor]=None,
        attention_mask=None, 
        **kwargs
    ):
        # input_values shape: (batch_size, seq_len, input_dim)
        # PyTorch Conv1d expects: (batch_size, channels, seq_len)
        x = input_values.transpose(1, 2)
        
        # Apply mask if provided (zero out padded time steps)
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(1).float() # (batch_size, 1, seq_len)
            x = x * mask
            
        features = self.conv_blocks(x)
        pooled = self.global_pool(features).squeeze(-1) # (batch_size, hidden_channels * 2)
        logits = self.classifier(pooled)

        loss = None
        if labels is not None:
            self.loss_fct = self.loss_fct or nn.CrossEntropyLoss()
            loss = self.loss_fct(logits.view(-1, self.num_classes), labels.view(-1))
            
        return SequenceClassifierOutput(logits=logits, loss=loss)


# TODO: add option for conv feature projector
# TODO: add option to use Mamba2
class MambaLLDClassifier(nn.Module):
    """
    A State Space Model (SSM) wrapper using Hugging Face's Mamba.
    
    Note: We must wrap the base MambaModel because HF's sequence classification 
    Mamba expects discrete tokens or embeddings matching `d_model`. We need a 
    Linear layer to project our continuous LLDs (input_dim) to Mamba's d_model.
    """
    def __init__(self, input_dim: int, num_classes: int, d_model: int = 256, n_layer: int = 4):
        super().__init__()
        self.config = MambaConfig(d_model=d_model, n_layer=n_layer)
        self.num_classes = num_classes
        
        # Project raw continuous LLD features to Mamba's expected hidden dimension
        self.feature_projection = nn.Linear(input_dim, d_model)
        
        # The base Mamba model (we pass embeds directly instead of token IDs)
        self.mamba = MambaModel(self.config)
        self.classifier = nn.Linear(d_model, num_classes)
        self.loss_fct = None

    def forward(self, 
        input_values: torch.FloatTensor, 
        labels: Optional[torch.LongTensor]=None, 
        attention_mask=None, 
        **kwargs
    ):
        # 1. Project LLDs to d_model
        embeds = self.feature_projection(input_values) # (B, L, d_model)
        
        # 2. Pass through Mamba
        # Note: Mamba doesn't natively use attention masks for padding in the same way 
        # Transformers do, so we mask the outputs during pooling instead.
        outputs = self.mamba(inputs_embeds=embeds)
        hidden_states = outputs.last_hidden_state # (B, L, d_model)
        
        # 3. Mean pooling, ignoring padding tokens
        if attention_mask is not None:
            mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
            sum_hidden = torch.sum(hidden_states * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            pooled = sum_hidden / sum_mask
        else:
            pooled = hidden_states.mean(dim=1)
            
        # 4. Classify
        logits = self.classifier(pooled)
        
        loss = None
        if labels is not None:
            self.loss_fct = self.loss_fct or nn.CrossEntropyLoss()
            loss = self.loss_fct(logits.view(-1, self.num_classes), labels.view(-1))
            
        return SequenceClassifierOutput(logits=logits, loss=loss, hidden_states=outputs.hidden_states)


def get_model(name: str, num_features: int, num_classes: int, max_seq_len: int = 1024):
    if name == "conv1d":
        return Conv1DClassifier(input_dim=num_features, num_classes=num_classes)
    elif name == "mamba":
        return MambaLLDClassifier(input_dim=num_features, num_classes=num_classes)
    # elif name == "patchtst":
    # IMPORTANT for Training: 
    # Hugging Face time-series models expect the data key to be `past_values` instead 
    # of `input_values`. In your dataset mapping, make sure to do:
    # `batch["past_values"] = batch[args.lld_column]`
    #     config = PatchTSTConfig(
    #         num_input_channels=num_features,
    #         num_targets=num_classes,
    #         context_length=max_seq_len,
    #         # patch_length=16,
    #         # stride=16,
    #     )

    #     return PatchTSTForClassification(config)
    else:
        raise ValueError(f"Unknown model name: {name}")