import os
import sys
from typing import List, Literal
from openai import OpenAI
from dotenv import load_dotenv
from openai.types.shared.chat_model import ChatModel
import pandas as pd
from pydantic import BaseModel
from loguru import logger
from defs import TranscribedSegment
import orjson
from time import perf_counter
import argparse

logger.remove()
logger.add(
	sys.stderr,
	format="<dim>{time:YYYY-MM-DD HH:mm:ss zz} [{name}:{function}]</> <level>{level.name:.4} {message}</>",
)

load_dotenv()


class AssessmentAnswer(BaseModel):
	answer: Literal["yes", "no"]
	reason: str


class Assessment(AssessmentAnswer):
	question: str

	def __repr__(self) -> str:
		return f"Q: {self.question}\n|\n|- A: {self.answer} [{self.reason}]"


class IQ:
	def __init__(self, datafile: str = "QA_params.csv", model: ChatModel = "gpt-5-mini") -> None:
		self.system_prompt = """
		You are a helpful assistant analyzing customer care call transcripts sent by the user on questions also sent by the user.

		The call is between a customer care agent from MG Motors India to some customer regarding a post sales survey.
		The transcript is diarized and will have speakers annotated as SPEAKER_00, SPEAKER_01 etc. 
		Figure out which speaker is the agent from context and evaluate the responses of the agent against the questions asked of you.
		Keep in mind that the timestamps in the transcript include some waiting time in the beginning, so the call actually starts when either party starts speaking, not at t=0.0.
		"""
		self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
		self.model_name = model
		self.assesments = pd.read_csv(datafile, index_col=0)
		self.assesments = self.assesments[self.assesments.question.str.len() > 0]
		# assert all(req_col in self.assesments.columns for req_col in ['Parameter', 'Fatal/Non Fatal'])

	def _ask(self, transcript: str, question: str) -> AssessmentAnswer | None:
		response = self.client.chat.completions.parse(
			model=self.model_name,
			reasoning_effort="minimal",
			messages=[
				{"role": "system", "content": self.system_prompt},
				{"role": "user", "content": f"Transcript:\n{transcript}\n\nQuestion: {question}"},
			],
			response_format=AssessmentAnswer,
		)
		# answer = response.choices[0].message.content
		answer = response.choices[0].message.parsed
		if answer is None:
			logger.error(f"LLM did not respond. Response = {response}")
			return
		ret = Assessment(question=question, answer=answer.answer, reason=answer.reason)
		return ret

	def check_all(self, transcript: str) -> List[Assessment]:
		evaluation = []
		for i, row in self.assesments.iterrows():
			q = row["question"]
			ans = self._ask(transcript, q)
			evaluation.append(ans)

		return evaluation


def main(args):
	iq = IQ(args.parameters_csv, model=args.model)
	with open(args.transcript_json, "r") as f:
		t = orjson.loads(f.read())
	transcript = "\n".join(f"{TranscribedSegment(**x)}" for x in t)
	# logger.info(transcript)

	start = perf_counter()
	res = iq.check_all(transcript)
	logger.success(f"LLM Responded in {perf_counter() - start:.2f}s")
	# logger.success("\n".join(f"{r}" for r in res))

	print("\n\n".join(repr(r) for r in res))


if __name__ == "__main__":
	parser = argparse.ArgumentParser()
	parser.add_argument(
		"transcript_json",
		type=str,
		help="The transcript of the call on which paramters will be evaluated.",
	)
	parser.add_argument(
		"parameters_csv",
		type=str,
		help="The parameters CSV with a 'question' column.",
	)

	parser.add_argument(
		"--model",
		type=str,
		default="gpt-5-mini",
		choices=list(ChatModel.__args__),
		help="Choice of openai model.",
	)

	args = parser.parse_args()
	main(args)
