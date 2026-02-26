"""Data structures and constants for STT Wingman."""

from dataclasses import dataclass
from typing import Dict, Literal, Sequence, Tuple

from pydantic import BaseModel

class Parameter(BaseModel):
	index: int
	name: str
	fatal: bool
	audio_required: bool
	crm_required: bool
	legend: str
	question: str


class AssessmentAnswer(BaseModel):
	# # pass/fail mean "excellent customer experience"/"immediate coaching opportuinty" for non-fatal assessments
	evaluation: Literal["pass", "can_improve", "fail"]
	reason: str

	def map_nonfatal(self):
		if self.evaluation == "pass":
			return "Excellent Customer Experience"
		elif self.evaluation == "can_improve":
			return "Coaching Opportuinty"
		else:
			return "Immediate Coaching Opportuinty"


class Assessment(AssessmentAnswer):
	question: str

	def to_string(self, fatal=False) -> str:
		bg = '\033[42m' if self.evaluation == 'pass' else '\033[41m'
		reset = '\033[0m'
		return f"Q: {self.question}\n│\n┴ {bg}A: {self.evaluation.title() if fatal else self.map_nonfatal()}{reset} [{self.reason}]"


class CallSummary(BaseModel):
	call_journey: Sequence[str]
	action_items: Sequence[str]
	voc: str
	designation_SPEAKER_A: str
	designation_SPEAKER_B: str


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
