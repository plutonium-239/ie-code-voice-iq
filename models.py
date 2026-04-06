from dataclasses import dataclass
from typing import Literal, Optional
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


class CustomHXEntLoss(nn.Module):
	def __init__(self, bin_alpha: float = 1, **kwargs) -> None:
		super().__init__()

		self.bin_alpha = bin_alpha
		self.xent = nn.CrossEntropyLoss(**kwargs)
		self.bin_xent = nn.NLLLoss()

	def forward(self, logits: torch.FloatTensor, labels: torch.LongTensor, bin_alpha: Optional[float] = None) -> float:
		"""
		Args:
		    logits: (batch_size, num_classes) raw output from the model
		    labels: (batch_size,) integer class labels
		"""
		mc_loss = self.xent(logits, labels)
		if logits.shape[1] < 2:
			return mc_loss
		probs = logits.softmax(dim=1)
		
		# this is the only way to do this.
		# because we can only take a sum after they have been converted into probs (softmax)
		# but CrossEntropyLoss/BCE does not operate on probabilities (need raw logits)

		# -ve log likelihood to be fed into NLLLoss
		logprobs_binary = torch.stack([probs[:,0], probs[:, 1:].sum(dim=-1)], dim=-1).log()
		bin_loss = self.bin_xent(logprobs_binary, labels.bool().long())
		return mc_loss + (bin_alpha or self.bin_alpha)*bin_loss


def get_loss_function(loss_type: str, weight: Optional[torch.Tensor] = None):
	if loss_type == 'xent':
		return nn.CrossEntropyLoss(weight=weight)
	elif loss_type == 'customhxent':
		return CustomHXEntLoss(weight=weight)
	else:
		raise ValueError(f"Unknown loss type: {loss_type}")


@dataclass
class CustomConfig(PretrainedConfig):
	"""
	Base configuration for our custom models. This is not a Hugging Face PretrainedConfig,

	Args:
	    model_type (str): Identifier for the model type.
	    input_dim (int): Number of input features per time step (e.g., number of LLDs).
	    num_classes (int): Number of output classes for classification.
	    scale_loss (bool): Whether to apply class weighting to the loss function based on class imbalance.
	"""

	model_type: str
	input_dim: int = 128
	num_classes: int = 2
	loss_type: Literal['xent', 'customhxent'] = 'xent'
	scale_loss: bool = False
	_loss_scaling: Optional[torch.Tensor] = None


@dataclass
class Conv1DConfig(CustomConfig):
	"""
	Configuration for Conv1DClassifier.

	Args:
	    hidden_channels (int): Number of channels in the convolutional layers.
	    num_hidden_layers (int): Number of additional hidden layers after the initial conv block.
	    activation (str): Activation function to use ('relu' or 'silu').
	    pooling (str): Pooling method to use ('mean' or 'max').
	    dropout (float): Dropout rate to apply after convolutional layers and before the classifier.
	"""

	model_type: str = "conv1d"
	hidden_channels: int = 128
	num_hidden_layers: int = 3
	activation: Literal["relu", "silu"] = "relu"
	pooling: Literal["mean", "max"] = "mean"
	dropout : float = 0.1
	residual: bool = True


class ResidualBlock1D(nn.Module):
	def __init__(
		self,
		channels: int,
		activation: str = "relu",
		dropout: float = 0.1,
		use_residual: bool = True,
	):
		super().__init__()
		act_cls = nn.SiLU if activation == "silu" else nn.ReLU
		self.use_residual = use_residual

		self.block = nn.Sequential(
			act_cls(),
			# depthwise conv to mix temporal information
			nn.Conv1d(channels, channels, kernel_size=3, stride=1, padding=1, groups=channels),
			nn.BatchNorm1d(channels),
			act_cls(),
			# pointwise conv to mix channel information
			nn.Conv1d(channels, channels, kernel_size=1),
			nn.BatchNorm1d(channels),
			nn.Dropout1d(p=dropout),
		)

	def forward(self, x):
		if self.use_residual:
			return x + self.block(x)
		else:
			return self.block(x)


class ConvStem(nn.Module):
	def __init__(
		self,
		input_dim: int,
		hidden_channels: int,
		num_hidden_layers: int = 1,
		stride: int = 2,
		activation: str = "relu",
		dropout: float = 0.1,
		use_residual: bool = True,
	):
		super().__init__()
		act_cls = nn.SiLU if activation == "silu" else nn.ReLU

		# initial downsampling
		self.downsample_layers = nn.Sequential(
			# pointwise conv
			nn.Conv1d(input_dim, hidden_channels, kernel_size=1),
			nn.BatchNorm1d(hidden_channels),
			act_cls(),
			# depthwise conv; stride divides sequence length
			nn.Conv1d(
				hidden_channels,
				hidden_channels,
				kernel_size=3,
				stride=stride,
				padding=1,
				groups=hidden_channels,
			),
			nn.BatchNorm1d(hidden_channels),
		)
		# more hidden layers
		self.res_blocks = nn.ModuleList(
			[
				ResidualBlock1D(
					channels=hidden_channels,
					activation=activation,
					dropout=dropout,
					use_residual=use_residual,
				)
				for _ in range(num_hidden_layers)
			]
		)

		self.mask_reducer = nn.MaxPool1d(kernel_size=3, stride=stride, padding=1)

	def forward(self, x, attention_mask=None):
		"""It is the caller's responsibility to apply the attention/padding mask, we just transform it to match the output's shape"""
		# x shape: (batch_size, seq_len, input_dim)
		# PyTorch Conv1d expects: (batch_size, channels, seq_len)
		x = x.transpose(1, 2)
		x = self.downsample_layers(x)

		for block in self.res_blocks:
			x = block(x)
		# (B, hidden_channels, L/stride)
		if attention_mask is not None:
			# (B, L) -> (B, 1, L) -> (B, 1, L/stride) -> (B, L/stride)
			attention_mask = (
				self.mask_reducer(attention_mask.unsqueeze(1).float()).squeeze(1).long()
			)
		return x.transpose(1, 2), attention_mask  # mamba needs sequence dimension 2nd


class Conv1DClassifier(nn.Module):
	"""
	A lightweight 1D CNN designed for time-series features.
	"""

	def __init__(self, config: Conv1DConfig):
		super().__init__()
		self.config = config

		self.conv_blocks = ConvStem(
			input_dim=config.input_dim,
			hidden_channels=config.hidden_channels,
			num_hidden_layers=config.num_hidden_layers,
			stride=2,
			activation=config.activation,
			dropout=config.dropout,
		)

		# Over time dimension
		self.global_pool = (
			nn.AdaptiveAvgPool1d(1) if config.pooling == "mean" else nn.AdaptiveMaxPool1d(1)
		)
		self.classifier = nn.Sequential(
			nn.Linear(config.hidden_channels, config.num_classes),
			nn.Dropout(p=config.dropout),
		)
		self.loss_fct = None

	def forward(
		self,
		input_values: torch.FloatTensor,
		labels: Optional[torch.LongTensor] = None,
		attention_mask=None,
		**kwargs,
	):
		# x shape: (batch_size, seq_len, input_dim)
		x = input_values

		features, mask = self.conv_blocks(x, attention_mask=attention_mask)
		# apply mask if provided (zero out padded time steps to not affect pooling and classifier)
		if mask is not None:
			features = features * mask.unsqueeze(2)
		pooled = self.global_pool(features.transpose(1, 2)).squeeze(-1)
		# (batch_size, hidden_channels)
		logits = self.classifier(pooled)

		loss = None
		if labels is not None:
			if self.loss_fct is None:
				if self.config._loss_scaling is not None:
					self.config._loss_scaling = self.config._loss_scaling.to(labels.device)
				self.loss_fct = get_loss_function(self.config.loss_type, weight=self.config._loss_scaling)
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
	feature_projector: Literal["conv", "linear"] = "linear"
	mamba_version: Literal["mamba", "mamba2"] = "mamba2"
	# only for mamba2
	num_heads: int = 32
	# only for mamba2
	head_dim: int = 32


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
		if config.mamba_version == "mamba2":
			innerconfig = Mamba2Config(
				hidden_size=config.hidden_size,
				num_hidden_layers=config.num_hidden_layers,
				state_size=config.state_size,
				expand=config.expand,
				num_heads=config.num_heads,
				head_dim=config.head_dim,
			)
			self.mamba = Mamba2Model(innerconfig)
		else:
			innerconfig = MambaConfig(
				hidden_size=config.hidden_size,
				num_hidden_layers=config.num_hidden_layers,
				state_size=config.state_size,
				expand=config.expand,
			)
			self.mamba = MambaModel(innerconfig)

		if config.feature_projector == "conv":
			self.feature_projection = ConvStem(
				config.input_dim, config.hidden_size, activation="silu"
			)
		elif config.feature_projector == "linear":
			self.feature_projection = nn.Linear(config.input_dim, config.hidden_size)

		self.mamba.embeddings = None
		if config.bidirectional:
			# use a separate mamba model for the reverse direction
			if config.mamba_version == "mamba2":
				self.mamba_rev = Mamba2Model(innerconfig)
			else:
				self.mamba_rev = MambaModel(innerconfig)
			classifier_in = config.hidden_size * 2
		else:
			self.mamba_rev = None
			classifier_in = config.hidden_size

		self.final_norm = nn.LayerNorm(classifier_in)
		self.classifier = nn.Linear(classifier_in, config.num_classes)
		self.loss_fct = None

	def forward(
		self,
		input_values: torch.FloatTensor,
		labels: Optional[torch.LongTensor] = None,
		attention_mask=None,
		**kwargs,
	):
		# (B, L, input_dim)
		if self.config.feature_projector == "conv":
			embeds, attention_mask = self.feature_projection(
				input_values, attention_mask=attention_mask
			)
		else:
			embeds = self.feature_projection(input_values)
		# (B, l=L/(n), hidden_size)

		out_fwd = self.mamba(inputs_embeds=embeds, output_hidden_states=False).last_hidden_state

		if self.config.bidirectional:
			# (B, l, H) reversed on l
			embeds_rev = torch.flip(embeds, dims=[1])
			out_rev = self.mamba_rev(inputs_embeds=embeds_rev).last_hidden_state
			out_rev = torch.flip(out_rev, dims=[1])

			hidden_states = torch.cat([out_fwd, out_rev], dim=-1)
			# (B, l, H*2)
		else:
			hidden_states = out_fwd

		# mamba doesn't natively use attention masks for padding in the same way transformers do, so we mask the outputs during pooling ourselves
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
			if self.loss_fct is None:
				if self.config._loss_scaling is not None:
					self.config._loss_scaling = self.config._loss_scaling.to(labels.device)
				self.loss_fct = get_loss_function(self.config.loss_type, weight=self.config._loss_scaling)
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
