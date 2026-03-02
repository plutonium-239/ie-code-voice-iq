import argparse
import asyncio
from pathlib import Path
import sys
from io import BytesIO
from time import perf_counter
from typing import Dict, Literal, Optional, Tuple
from hashlib import md5

import orjson
import pandas as pd
import soundfile as sf
from loguru import logger
from openai.types.shared.chat_model import ChatModel
from pydantic import BaseModel

from client import GeminiClient, Inputs, OpenAIClient, TokenUsage
from defs import CallSummary, TranscribedSegment, Assessment, AssessmentAnswer, Parameter
from report import generate_html_report

logger.remove()
logger.add(
	sys.stderr,
	format="<dim>{time:YYYY-MM-DD HH:mm:ss zz} [{name}:{function}]</> <level>{level.name:.4} {message}</>",
)

default_summary = CallSummary(call_journey=[], action_items= [], voc="", designation_SPEAKER_A='Agent', designation_SPEAKER_B='Customer')
default_userid = md5(b'pu239').hexdigest()


# TODO: ask model for relevant audio segments as well. this can be done in 2 ways:
# - have pre-selected segments like "opening", "closing",... and ask model to return timestamps of these segments
# - ask model in 2-step process, first sending the question and asking what timestamps are relevant for this, and then question with audio.
class IQ:
	def __init__(self, datafile: str = "QA_params.json", model: ChatModel = "gpt-5-mini", audio_model = "gpt-4o-mini-audio-preview", call_id: Optional[str] = None) -> None:
		# ! call_duration is filled in later during _segment_call (which is __always__ automatically called first from _ask, before anything uses system_prompt)
		self.common_system_prompt = """
		You are a helpful assistant analyzing a customer care call (transcripts and/or audio) sent by the user on questions also sent by the user.

		The call is between a customer care agent from MG Motors India to some customer regarding a post sales survey.
		The transcript is diarized and will have speakers annotated as SPEAKER_00, SPEAKER_01 etc.

		Figure out which speaker is the agent from context and evaluate the responses of the agent against the questions asked of you.
		
		Keep in mind that:
		- The timestamps in the transcript include some waiting time in the beginning, so the call actually starts when either party starts speaking, not at t=0.0.
		- Always reference timestamps in seconds format like 115.42, 135.79 just like in the transcript; NEVER in MM:SS format.
		- The total call duration is {call_duration}, so double check that you are not hallucinating phrases, timestamps or answers.
		- The transcript may contain minor transcription errors - such as 2 words being recognized as 1 different word because of pronounciation (such as "MG Motor India Team" vs "MG Motor Inducting", or "Shiva, madam" vs "Shivam, and I'm"). If the audio is provided, use that to make the right decision.
		- Do not write anything like the phrase "which is typically standard in these post-service calls" or refer to this call in any such way which implies you do not know the full extent of rules, regulations or parameters to judge on. These are provided to you.
		"""
		self.system_prompt = self.common_system_prompt + """
		- While giving reasons for your evaluation, be specific and refer to exact phrases along with timestamps in the transcript.
		- When the fail condition hasn't been met but there is still room for **MAJOR** improvement, use "can_improve" as the evaluation (use it sparingly).
		"""
		self.client = OpenAIClient()
		self.audio_client = GeminiClient() if audio_model.startswith('gemini') else OpenAIClient()
		self.model_name = model
		self.audio_model_name = audio_model
		with open(datafile) as f:
			params_data = orjson.loads(f.read())["data"]
		self.assesment_params = [Parameter.model_validate(x) for x in params_data]
		self.usages : Dict[str, TokenUsage] = {self.model_name: TokenUsage(0,0,0), self.audio_model_name: TokenUsage(0,0,0)}
		self.call_segments : Dict[Literal['opening', 'conversation', 'closing'], bytes] = {}
		self._segmenting_task: Optional[asyncio.Task[None]] = None
		self.call_id = call_id

	async def _segment_call(self, transcript: str, audio: bytes):
		class Parts(BaseModel):
			opening: float
			conversation: float
			closing: float

		segmenting_prompt = self.common_system_prompt + """
		Your task at hand is to segment the call into 3 portions: opening, conversation, and closing. You will find the start timestamps (in seconds) of each portion (and -1 if not found).
		Use both provided modalities (transcript and audio) to do so.
		The transcript is diarized and will have speakers annotated as SPEAKER_00, SPEAKER_01 etc. 

		For reference, here are some scripts that can be present:		
		# Opening Scripts
		- Telematics: Good Morning, my name is ABC calling from JSW MG Motor India, you’ve pressed the iCall button from your car, how may I help you?
		- Email: Good Morning, my name is ABC calling from MG Motor India. I see that you have raised a query…….
		- Inbound: Thank you for calling MG motor India, my name is ABC, how may I help you today?
		- CSI SSI:  Good Morning, my name is ABC calling from MG Motor India. Am I speaking to ABC (Customer’s name)?
		- PHET: Good morning, my name is ABC, calling from MG India Head office, I see that you’ve raised a complaint regarding…….

		# Closing Scripts
		- Telematics: Thank you for connecting with MG Motor India, you were speaking to ABC, have a great day ahead!
		- Email: Thank you for giving your valuable time to MG motor India. You were speaking to ABC, have a great day ahead!
		- Inbound: Thank you for choosing MG motor India, have a great day ahead!
		- CSI SSI: Thank you for giving your precious time, you were speaking to ABC, have a great day ahead!
		- PHET: Thank you for giving your valuable time, have a great day ahead!
		"""
		inputs: Inputs = [
			{"type": "text", "data": f"Transcript: {transcript}"},
			{"type": "audio", "data": audio}
		]
		start = perf_counter()
		parts, usage = await self.audio_client.structured_chat_completion(
			model=self.audio_model_name,
			system_prompt=segmenting_prompt,
			inputs=inputs,
			response_format=Parts
		)
		end = perf_counter()
		logger.debug(f'Segmenting call took {end - start:.2f}s')
		self.usages[self.audio_model_name] += usage
		assert parts is not None, "Failed to get segments from LLM"
		
		data, samplerate = sf.read(BytesIO(audio))

		if not (parts.opening <= len(data)/samplerate and
				parts.conversation <= len(data)/samplerate and
				parts.closing <= len(data)/samplerate):
			logger.error("Timestamps returned are out of audio duration bounds.")
			return
		self.call_segments_timestamps = parts
		opening_start = int(parts.opening * samplerate) if parts.opening != -1 else None
		conversation_start = int(parts.conversation * samplerate) if parts.conversation != -1 else None
		closing_start = int(parts.closing * samplerate) if parts.closing != -1 else None


		opening_audio = data[opening_start:conversation_start]
		conversation_audio = data[conversation_start:closing_start]
		closing_audio = data[closing_start:]

		outputs: Dict[Literal['opening', 'conversation', 'closing'], bytes] = {'opening': b'', 'conversation': b'', 'closing': b''}
		for segment, out in zip([opening_audio, conversation_audio, closing_audio], outputs):
			temp = BytesIO()
			sf.write(temp, segment, samplerate, format='wav')
			outputs[out] = temp.getvalue()

		self.call_segments = outputs
		self.system_prompt = self.system_prompt.format(call_duration=data.shape[0]/samplerate)

	async def _ask(
		self,
		transcript: str,
		parameter: Parameter,
		audio: Optional[bytes] = None,
		crm: Optional[str] = None,
	) -> Tuple[Assessment, TokenUsage] | None:
		inputs: Inputs = [
			{
				"type": "text",
				"data": f"Transcript:\n{transcript}\n\nQuestion: {parameter.question}",
			},
		]
		client = self.client
		if parameter.audio_required:
			if not audio:
				logger.error(f'Audio required but not provided - Cannot answer {parameter.name}')
				return
			if len(self.call_segments) == 0:
				if self._segmenting_task is None:
					self._segmenting_task = asyncio.create_task(self._segment_call(transcript, audio))
				await self._segmenting_task
			seg = self.call_segments["opening" if parameter.index == 1 else "closing" if parameter.index == 2 else "conversation"]
			inputs.append({"type": "audio", "data": seg})
			client = self.audio_client
		if parameter.crm_required:
			if not crm:
				logger.error(f'CRM required but not provided - Cannot answer {parameter.name}')
				return
			inputs.append({"type": "text", "data": "CRM/C4C data filled out by the agent: \n" + crm})

		# response = self.client.chat.completions.create(
		answer, usage = await client.structured_chat_completion(
			model=self.audio_model_name if parameter.audio_required else self.model_name,
			system_prompt=self.system_prompt,
			inputs=inputs,
			response_format=AssessmentAnswer,
		)
		if answer is None:
			logger.error("LLM did not respond.")
			return
		ret = Assessment(
			question=parameter.question, evaluation=answer.evaluation, reason=answer.reason
		)
		return ret, usage

	async def _summary(self, assessments: Dict[int, Assessment], transcript: str):
		ass_to_text = [f"{i}. {assessments[i].to_string()}" for i in sorted(assessments)]

		prompt = f"""
		You will be provided some assessments and the transcript of a call.
		Your task is to summarize the call journey and extract multiple things from the call as a whole. 
		1. call journey (main events that hapenned in the call)
		2. any actionable items mentioned in the call along with whether they were completed (like service workshop said something will be fixed but didnt do it etc.) - service related not agent related
		3. the VOC (voice of customer) - concerns mentioned (the feedback they give about the product, service, company etc.) and their sentiment (positive/negative/neutral) - this is also service related, not agent related.
		Also provide areas of improvement for the agent. Be specific in your feedback.
		4. which of SPEAKER_A and SPEAKER_B is the agent and the customer. In this designation, map these two to "Agent" and "Customer".
		In very rare cases, it can be a conference call, in which case there still will be a correct agent mapping, however the customer's side will have another speaker (but this will not be visible from just SPEAKER_A/B)

		Keep your answers concise as this is a summary. However, DONT truncate sentences like "Customer negative about cost", and instead write out the full sentence as "The customer was negative about the service costs." 
		Each step in the call journey must be less than 80 characters and each actionable item must be less than 50 characters. VOC should be less than 500 characters.

		Here is the call transcript:
		{transcript}

		Here are the assessments:
		{"\n".join(ass_to_text)}
		"""
		answer, usage = await self.client.structured_chat_completion(
			model=self.model_name,
			system_prompt=self.common_system_prompt,
			inputs=[{"type": "text", "data": prompt}],
			response_format=CallSummary,
		)
		if answer is not None:
			self.usages[self.model_name] += usage
			return answer
		# return self._summary(assessments, transcript) # recursion = retry lmao

	async def check_all(
		self, transcript: str, audio: Optional[bytes] = None, crm: Optional[str] = None
	) -> Tuple[pd.DataFrame, bool, Dict[int, Assessment | None], CallSummary]:
		evaluation = pd.DataFrame(columns=["index", "name", "evaluation", "reason"]).set_index("index")
		# evaluation.rename
		final_res = True
		results: Dict[int, asyncio.Task[Tuple[Assessment, TokenUsage] | None]] = {}
		for i, ass in enumerate(self.assesment_params):
			if len(ass.question) == 0:
				logger.warning(f'Skipping {i}: {ass.name} - no questions')
				continue
			results[i] = asyncio.create_task(self._ask(transcript, ass, audio, crm))
		asyncio.wait
		answers = {}
		for i, task in results.items():
			# await individually instead of all at once - is this better?
			completed = await task
			ass = self.assesment_params[i]
			if completed is None:
				logger.warning(f'Skipping {i}: {ass.name} - no response')
				continue
			assessed, usage = completed
			answers[ass.index] = assessed
			print(f'{ass.index} ' + assessed.to_string(fatal=ass.fatal) + '\n')
			self.usages[self.audio_model_name if ass.audio_required else self.model_name] += usage
			if not ass.fatal:
				evaluation.loc[ass.index, "evaluation"] = assessed.map_nonfatal()
			else:
				if assessed.evaluation == 'can_improve':
					assessed.evaluation = 'fail'
				evaluation.loc[ass.index, "evaluation"] = assessed.evaluation

			evaluation.loc[ass.index, "name"] = ass.name
			evaluation.loc[ass.index, "reason"] = assessed.reason
			if ass.fatal and not assessed.evaluation:
				final_res = False
		summaries = await self._summary(answers, transcript)

		# import ipdb; ipdb.set_trace()
		return evaluation, final_res, answers, summaries or default_summary

	# def evaluate(self, llm_assessments: List[Assessment]):


def main(args):
	transcript_path = Path(args.transcript_json)
	call_id = transcript_path.name.replace("Transcript-", "").replace(".json", "")
	iq = IQ(args.parameters_json, model=args.model, audio_model=args.audio_model, call_id=call_id)
	with open(args.transcript_json, "r") as f:
		t = orjson.loads(f.read())
	audio = None
	if args.audio_wav:
		with open(args.audio_wav, "rb") as f:
			audio = f.read()
	crm = None
	if args.crm_data:
		with open(args.crm_data) as f:
			crm = f.read()

	transcript = "\n".join(f"{TranscribedSegment(**x)}" for x in t)
	# logger.info(transcript)

	# import ipdb; ipdb.set_trace()
	start = perf_counter()
	
	res, final_res, answers, summaries = asyncio.run(iq.check_all(transcript, audio, crm))
	html_report = generate_html_report(answers, iq.assesment_params, summaries, call_id or default_userid, 'T46290', 'MGMO', '1st January 2026, 13:37:00', args.template)
	designations = {'SPEAKER_A': summaries.designation_SPEAKER_A, 'SPEAKER_B': summaries.designation_SPEAKER_B}

	out_path = Path(args.out_dir or transcript_path.parent)
	out_path.mkdir(parents=True, exist_ok=True)
	report_out_path = Path(args.report_out_dir or transcript_path.parent)
	with open(report_out_path / f"QA Report {call_id}.html", "w", encoding="utf-8") as f:
		f.write(html_report)
	with open(out_path / "speaker_semantic_map.json", "w") as f:
		f.write(orjson.dumps(designations).decode())
	
	print("Report generated: report.html")
	logger.success(f"I~QA completed in {perf_counter() - start:.2f}s. Final result: {final_res}")
	# logger.success("\n".join(f"{r}" for r in res))

	logger.info(f'{iq.model_name}: {iq.usages[iq.model_name]} Est cost = {iq.usages[iq.model_name].cost(iq.model_name):.2f} USD')
	logger.info(f'{iq.audio_model_name}: {iq.usages[iq.audio_model_name]} Est cost = {iq.usages[iq.audio_model_name].cost(iq.audio_model_name):.2f} USD')
	# import ipdb; ipdb.set_trace()

	return res


if __name__ == "__main__":
	parser = argparse.ArgumentParser()
	parser.add_argument(
		"transcript_json",
		type=str,
		help="The transcript of the call on which paramters will be evaluated.",
	)
	parser.add_argument(
		"--audio_wav", "-wav",
		type=str,
		help="The audio recording of the call.",
	)
	parser.add_argument(
		"--crm_data",
		type=str,
		help="The agent-entered CRM data pertaining to the call. Use a tall CSV-like format (one question-answer pair on each line), not JSON.",
	)
	parser.add_argument(
		"parameters_json",
		type=str,
		help="The parameters json.",
	)
	parser.add_argument(
		"--out_dir", "-o",
		type=str,
		help="The path to output the extracted results to.",
	)
	parser.add_argument(
		"--report_out_dir", "-ro",
		type=str,
		help="The path to output the generated report to.",
	)
	parser.add_argument(
		"--template", "-t",
		default='report_template.html',
		type=str,
		help="The path to the HTML template for the report.",
	)

	parser.add_argument(
		"--model",
		type=str,
		default="gpt-5-mini",
		choices=list(ChatModel.__args__),
		help="Choice of openai model.",
	)
	parser.add_argument(
		"--audio_model",
		type=str,
		default="gpt-4o-mini-audio-preview",
		choices=["gpt-4o-mini-audio-preview", "gemini-3-flash-preview", "gemini-2.5-flash-preview"],
		help="Choice of audio model.",
	)

	args = parser.parse_args()
	res = main(args)
	# with pd.option_context('display.max_rows', None, 'display.max_columns', None, 'display.max_colwidth', None):
	# 	print(res[0])
	# print("\n\n\n".join(repr(r) for r in res[0]))
