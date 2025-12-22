"""Data structures and constants for STT Wingman."""

from dataclasses import dataclass
from typing import Sequence, Tuple


@dataclass
class Word:
	"""
	Word-level transcription with timing and confidence.

	Attributes:
	    start: Start time in seconds
	    end: End time in seconds
	    word: Transcribed word
	    probability: Confidence score (0-1)
	"""

	start: float
	end: float
	word: str
	probability: float


@dataclass
class TranscribedSegment:
	"""
	Transcribed audio segment with timing and optional speaker info.

	Attributes:
	    start: Start time in seconds
	    end: End time in seconds
	    text: Transcribed text
	    words: Optional word-level transcription
	    speaker: Optional speaker identification (id, label)
	"""

	start: float
	end: float
	text: str
	words: Sequence[Word] | None = None
	speaker: Tuple[str, str] | None = None

	def __repr__(self) -> str:
		speaker_text = f" {self.speaker[1]} ({self.speaker[0]})" if self.speaker else ""
		return f"TranscribedSegment[{self.start:.2f} -> {self.end:.2f}]{speaker_text}: {self.text}"
