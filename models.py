from dataclasses import dataclass
from typing import Optional
from fsspec.core import conf
import torch
import torch.nn as nn
from transformers import (
    MambaConfig,
    MambaModel,
    Mamba2Config,
    Mamba2Model,
    PatchTSTConfig,
    PatchTSTForClassification,
    PretrainedConfig,
)
from transformers.modeling_outputs import SequenceClassifierOutput

@dataclass
class CustomConfig(PretrainedConfig):
    """
    Base configuration for our custom models. This is not a Hugging Face PretrainedConfig,

    Args:
        model_type (str): Identifier for the model type (default: "conv1d").
        input_dim (int): Number of input features per time step (e.g., number of LLDs).
        num_classes (int): Number of output classes for classification.
    """
    model_type: str
    input_dim: int = 128
    num_classes: int = 2

@dataclass
class Conv1DConfig(CustomConfig):
    """
    Configuration for a simple 1D CNN classifier for time-series features.

    Args:
        hidden_channels (int): Number of channels in the convolutional layers.
    """
    model_type: str = "conv1d"
    hidden_channels: int = 128


class Conv1DClassifier(nn.Module):
    """
    A lightweight 1D Convolutional Neural Network designed for time-series features.
    Excellent at finding local temporal patterns (like formants or prosody changes).
    
    Note: Hugging Face does not provide a generic 1D CNN for arbitrary features, 
    so a custom PyTorch module is required here.
    """
    def __init__(self, config: Conv1DConfig):
        super().__init__()
        self.config = config
        
        self.conv_blocks = nn.Sequential(
            # Block 1
            nn.Conv1d(in_channels=config.input_dim, out_channels=config.hidden_channels, kernel_size=5, padding=2),
            nn.BatchNorm1d(config.hidden_channels),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            
            # Block 2
            nn.Conv1d(in_channels=config.hidden_channels, out_channels=config.hidden_channels * 2, kernel_size=3, padding=1),
            nn.BatchNorm1d(config.hidden_channels * 2),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            
            # Block 3
            nn.Conv1d(in_channels=config.hidden_channels * 2, out_channels=config.hidden_channels * 2, kernel_size=3, padding=1),
            nn.BatchNorm1d(config.hidden_channels * 2),
            nn.ReLU(),
        )
        
        # Global Average Pooling reduces (Batch, Channels, Time) -> (Batch, Channels)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(config.hidden_channels * 2, config.num_classes)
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
            loss = self.loss_fct(logits.view(-1, self.config.num_classes), labels.view(-1))
            
        return SequenceClassifierOutput(logits=logits, loss=loss)

@dataclass
class MambaCustomConfig(CustomConfig):
    model_type: str = "mamba"
    hidden_size: int = 256
    num_hidden_layers: int = 8
    state_size: int = 16
    expand: int = 2
    bidirectional: bool = False

# TODO: add option for conv feature projector
# TODO: add option to use Mamba2
class MambaLLDClassifier(nn.Module):
    """
    A State Space Model (SSM) wrapper using Hugging Face's Mamba.
    
    Note: We must wrap the base MambaModel because HF's sequence classification 
    Mamba expects discrete tokens or embeddings matching `hidden_size`. We need a 
    Linear layer to project our continuous LLDs (input_dim) to Mamba's hidden_size.
    """
    def __init__(self, config: MambaCustomConfig):
        super().__init__()
        self.config = config
        innerconfig = MambaConfig(
            hidden_size=config.hidden_size, 
            num_hidden_layers=config.num_hidden_layers,
            state_size=config.state_size,
            expand=config.expand,
        )
        
        self.feature_projection = nn.Linear(config.input_dim, config.hidden_size)
        
        self.mamba = MambaModel(innerconfig)
        self.mamba.embeddings = None
        if config.bidirectional:
            # use a separate mamba model for the reverse direction
            self.mamba_rev = MambaModel(innerconfig) 
            classifier_in = config.hidden_size * 2 
        else:
            self.mamba_rev = None
            classifier_in = config.hidden_size

        self.final_norm = nn.LayerNorm(classifier_in)
        self.classifier = nn.Linear(classifier_in, config.num_classes)
        self.loss_fct = None

    def forward(self, 
        input_values: torch.FloatTensor, 
        labels: Optional[torch.LongTensor]=None, 
        attention_mask=None, 
        **kwargs
    ):
        embeds = self.feature_projection(input_values) # (B, L, hidden_size)
        
        # Note: Mamba doesn't natively use attention masks for padding in the same way 
        # Transformers do, so we mask the outputs during pooling instead.
        out_fwd = self.mamba(inputs_embeds=embeds, output_hidden_states=False).last_hidden_state

        if self.config.bidirectional:
            # Flip: (B, L, H) reversed on L
            embeds_rev = torch.flip(embeds, dims=[1])
            out_rev = self.mamba_rev(inputs_embeds=embeds_rev).last_hidden_state
            out_rev = torch.flip(out_rev, dims=[1])

            # Concatenate features: (B, L, H*2)
            hidden_states = torch.cat([out_fwd, out_rev], dim=-1)
        else:
            hidden_states = out_fwd
        
        if attention_mask is not None:
            mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
            sum_hidden = torch.sum(hidden_states * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            pooled = sum_hidden / sum_mask
        else:
            pooled = hidden_states.mean(dim=1)

        pooled = self.final_norm(pooled)
        logits = self.classifier(pooled)

        loss = None
        if labels is not None:
            self.loss_fct = self.loss_fct or nn.CrossEntropyLoss()
            loss = self.loss_fct(logits.view(-1, self.config.num_classes), labels.view(-1))
            
        return SequenceClassifierOutput(logits=logits, loss=loss)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self.mamba.gradient_checkpointing_enable(gradient_checkpointing_kwargs)
        if self.config.bidirectional:
            self.mamba_rev.gradient_checkpointing_enable(gradient_checkpointing_kwargs)


def get_model(name: str, config: CustomConfig):
    if name == "conv1d":
        assert isinstance(config, Conv1DConfig)
        return Conv1DClassifier(config)
    elif name == "mamba":
        assert isinstance(config, MambaCustomConfig)
        return MambaLLDClassifier(config)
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