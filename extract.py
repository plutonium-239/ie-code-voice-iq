import os
import sys
from types import CoroutineType
from typing import Any, Dict, List, Literal, Optional, Tuple
from openai import AsyncOpenAI
from dotenv import load_dotenv
from openai.types.chat import ChatCompletionContentPartParam, ParsedChatCompletion
from openai.types.completion_usage import CompletionUsage
from openai.types.shared.chat_model import ChatModel
import pandas as pd
from pandas.core.computation.ops import Op
from pydantic import BaseModel
from loguru import logger
from defs import TranscribedSegment
import orjson
from time import perf_counter
import argparse
import base64
import asyncio

logger.remove()
logger.add(
	sys.stderr,
	format="<dim>{time:YYYY-MM-DD HH:mm:ss zz} [{name}:{function}]</> <level>{level.name:.4} {message}</>",
)

load_dotenv()


class Parameters(BaseModel):
	index: int
	name: str
	fatal: bool
	audio_required: bool
	crm_required: bool
	legend: str
	question: str


class AssessmentAnswer(BaseModel):
	# # pass/fail mean "excellent customer experience"/"immediate coaching opportuinty" for non-fatal assessments
	evaluation: Literal["pass", "fail"]
	reason: str


class Assessment(AssessmentAnswer):
	question: str

	def __repr__(self) -> str:
		return f"Q: {self.question}\n│\n┴ A: {self.evaluation} [{self.reason}]"

# TODO: ask model for relevant audio segments as well. this can be done in 2 ways:
# - have pre-selected segments like "opening", "closing",... and ask model to return timestamps of these segments
# - ask model in 2-step process, first sending the question and asking what timestamps are relevant for this, and then question with audio.
class IQ:
	def __init__(self, datafile: str = "QA_params.json", model: ChatModel = "gpt-5-mini") -> None:
		# TODO: add that transciption can have mistakes - failed on "MG Motor Inducting" vs India
		self.system_prompt = """
		You are a helpful assistant analyzing customer care call transcripts sent by the user on questions also sent by the user.

		The call is between a customer care agent from MG Motors India to some customer regarding a post sales survey.
		The transcript is diarized and will have speakers annotated as SPEAKER_00, SPEAKER_01 etc. 
		Figure out which speaker is the agent from context and evaluate the responses of the agent against the questions asked of you.
		Keep in mind that the timestamps in the transcript include some waiting time in the beginning, so the call actually starts when either party starts speaking, not at t=0.0.
		"""
		self.client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
		self.model_name = model
		with open(datafile) as f:
			params_data = orjson.loads(f.read())["data"]
		self.assesments = [Parameters.model_validate(x) for x in params_data]
		self.usages : List[CompletionUsage] = []

	async def _ask(
		self,
		transcript: str,
		parameter: Parameters,
		audio: Optional[bytes] = None,
		csi: Optional[str] = None,
	) -> Tuple[Assessment, ParsedChatCompletion[AssessmentAnswer]] | None:
		inputs: List[ChatCompletionContentPartParam] = [
			{
				"type": "text",
				"text": f"Transcript:\n{transcript}\n\nQuestion: {parameter.question}",
			},
		]
		if parameter.audio_required:
			if not audio:
				logger.error(f'Cannot answer {parameter.name} - audio required but not provided.')
				return
			audb64 = base64.b64encode(audio).decode("utf-8")
			inputs.append({"type": "input_audio", "input_audio": {"data": audb64, "format": "wav"}})
		if csi:
			inputs.append({"type": "text", "text": csi})

		# response = self.client.chat.completions.create(
		response = await self.client.chat.completions.parse(
			model=self.model_name,
			reasoning_effort="minimal",
			# reasoning_effort="low",
			messages=[
				{"role": "system", "content": self.system_prompt},
				{"role": "user", "content": inputs},
			],
			response_format=AssessmentAnswer,
		)
		# answer = response.choices[0].message.content
		answer = response.choices[0].message.parsed
		if answer is None:
			logger.error(f"LLM did not respond. Response = {response}")
			return
		ret = Assessment(
			question=parameter.question, evaluation=answer.evaluation, reason=answer.reason
		)
		return ret, response

	async def check_all(
		self, transcript: str, audio: Optional[bytes] = None, csi: Optional[str] = None
	) -> Tuple[pd.DataFrame, bool]:
		evaluation = pd.DataFrame(columns=["index", "evaluation", "reason"]).set_index("index")
		# evaluation.rename
		final_res = True
		results: Dict[int, asyncio.Task[Tuple[Assessment, ParsedChatCompletion[AssessmentAnswer]] | None]] = {}
		for i, ass in enumerate(self.assesments):
			if len(ass.question) == 0:
				logger.warning(f'Skipping {i}: {ass.name} - no questions')
				continue
			results[i] = asyncio.create_task(self._ask(transcript, ass, audio, csi))
		asyncio.wait
		for i, task in results.items():
			# await individually instead of all at once - is this better?
			completed = await task
			ass = self.assesments[i]
			if completed is None:
				logger.warning(f'Skipping {i}: {ass.name} - no response')
				continue
			assessed, res = completed
			if res.usage:
				self.usages.append(res.usage)
			if not ass.fatal:
				evaluation.loc[i, "evaluation"] = (
					"Excellent Customer Experience"
					if assessed.evaluation == "pass"
					else "Immediate Coaching Opportuinty"
				)
			else:
				evaluation.loc[i, "evaluation"] = assessed.evaluation

			evaluation.loc[i, "reason"] = assessed.reason
			if ass.fatal and not assessed.evaluation:
				final_res = False
		return evaluation, final_res

	# def evaluate(self, llm_assessments: List[Assessment]):


def main(args):
	iq = IQ(args.parameters_json, model=args.model)
	with open(args.transcript_json, "r") as f:
		t = orjson.loads(f.read())
	audio = None
	if args.audio_wav:
		with open(args.audio_wav, "rb") as f:
			audio = f.read()
	csi = None
	if args.csi_json:
		with open(args.csi_json) as f:
			csi = f.read()

	transcript = "\n".join(f"{TranscribedSegment(**x)}" for x in t)
	# logger.info(transcript)

	start = perf_counter()
	res = asyncio.run(iq.check_all(transcript, audio, csi))
	logger.success(f"I~QA completed in {perf_counter() - start:.2f}s")
	# logger.success("\n".join(f"{r}" for r in res))
	tokens_text = 0
	tokens_audio = 0
	tokens_cached = 0
	for x in iq.usages:
		if x.completion_tokens_details:
			at = x.completion_tokens_details.audio_tokens or 0
			tokens_audio += at
			tokens_text += x.completion_tokens - at
		if x.prompt_tokens_details:
			at = x.prompt_tokens_details.audio_tokens or 0
			tokens_audio += at
			tokens_text += x.completion_tokens - at
			tokens_cached += x.prompt_tokens_details.cached_tokens or 0

	logger.info(f'Took {tokens_text} text tokens and {tokens_audio} audio tokens. [{tokens_cached} cached]')
	import ipdb; ipdb.set_trace()

	return res


if __name__ == "__main__":
	parser = argparse.ArgumentParser()
	parser.add_argument(
		"transcript_json",
		type=str,
		help="The transcript of the call on which paramters will be evaluated.",
	)
	parser.add_argument(
		"--audio_wav",
		type=str,
		help="The audio recording of the call.",
	)
	parser.add_argument(
		"--csi_json",
		type=str,
		help="The agent-entered CSI data pertaining to the call.",
	)
	parser.add_argument(
		"parameters_json",
		type=str,
		help="The parameters json.",
	)

	parser.add_argument(
		"--model",
		type=str,
		default="gpt-5-mini",
		choices=list(ChatModel.__args__),
		help="Choice of openai model.",
	)

	args = parser.parse_args()
	res = main(args)
	# with pd.option_context('display.max_rows', None, 'display.max_columns', None, 'display.max_colwidth', None):
	# 	print(res[0])
	# print("\n\n\n".join(repr(r) for r in res[0]))
