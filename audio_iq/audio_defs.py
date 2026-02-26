from dataclasses import dataclass, field
from typing import Dict, Literal, Tuple
import pandas as pd


@dataclass
class TranscribedSegment:
	"""
	Transcribed audio segment with timing and optional speaker info.

	Attributes:
	    start: Start time in seconds
	    end: End time in seconds
	    text: Transcribed text
	    speaker: Optional speaker identification (id, label)
	"""

	start: float
	end: float
	text: str
	speaker: Tuple[str, str] | None = None

	def __repr__(self) -> str:
		speaker_text = f" {self.speaker[1]} ({self.speaker[0]:<4})" if self.speaker else ""
		return f"[{self.start:6.2f} -> {self.end:6.2f}]{speaker_text}: {self.text}"

	@property
	def duration(self) -> float:
		return self.end - self.start

	@property
	def word_count(self) -> int:
		return len(self.text.split())


@dataclass
class AcousticFeatures:
	"""Acoustic features extracted from audio segment."""

	# Pitch (F0)
	pitch_mean: float | None = None
	pitch_std: float | None = None
	pitch_min: float | None = None
	pitch_max: float | None = None

	# Intensity/Loudness
	loudness_mean: float | None = None
	loudness_std: float | None = None

	# Voice Quality
	jitter: float | None = None
	shimmer: float | None = None
	hnr: float | None = None

	# Spectral (optional, but interpretable)
	spectral_flux: float | None = None


@dataclass
class UtteranceFeatures:
	"""Complete features for a single utterance."""

	segment: TranscribedSegment
	acoustic: AcousticFeatures

	# Derived speech rate features
	speech_rate_wpm: float | None = None  # words per minute

	# Normalized features (relative to speaker baseline)
	pitch_norm: float | None = None
	loudness_norm: float | None = None


@dataclass
class PauseFeatures:
	"""Pause statistics for a speaker or conversation."""

	count: int = 0
	total_duration: float = 0.0
	mean_duration: float = 0.0
	max_duration: float = 0.0


@dataclass
class SpeakerFeatures:
	"""Aggregated features for a single speaker."""

	speaker_id: str
	utterances: list[UtteranceFeatures] = field(default_factory=list)

	# Baselines (for normalization)
	pitch_baseline: float | None = None
	pitch_std: float | None = None
	loudness_baseline: float | None = None
	loudness_std: float | None = None

	# Aggregated voice quality
	mean_jitter: float | None = None
	mean_shimmer: float | None = None
	mean_hnr: float | None = None

	# Pause features (between this speaker's utterances)
	pauses: PauseFeatures = field(default_factory=PauseFeatures)

	# Totals
	total_speech_duration: float = 0.0
	total_words: int = 0
	mean_speech_rate: float | None = None


@dataclass
class ConversationFeatures:
	"""Features for the entire conversation."""

	speakers: dict[str, SpeakerFeatures] = field(default_factory=dict)
	low_level_features: list[pd.DataFrame] = field(default_factory=list)

	# Turn-taking features
	total_turns: int = 0
	mean_turn_duration: float = 0.0

	# Inter-speaker pauses
	inter_speaker_pauses: PauseFeatures = field(default_factory=PauseFeatures)

	# Conversation totals
	total_duration: float = 0.0


type AcousticLLD = Dict[
	Literal[
        "Feature",
		"openSMILE Name",
		"Mathematical Meaning",
		"Physical & Perceptual Meaning",
		"Interpretation Guide (Value Observations)",
		"Family",
	],
	str,
]
