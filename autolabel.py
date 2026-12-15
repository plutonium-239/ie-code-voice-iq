import argparse
import asyncio
import os
import sys
from typing import List, Optional, Tuple

import boto3
import orjson
from dotenv import load_dotenv
from google.genai import errors
from loguru import logger
from pydantic import BaseModel
from sqlalchemy import Column, Float, Integer, String, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from audio_iq.netaudio import convert_buffer_to_waveform, convert_waveform_to_buffer
from text_iq.client import GeminiClient, Inputs, TokenUsage
from text_iq.defs import TranscribedSegment

logger.remove()
logger.add(
	sys.stderr,
	format="<dim>{time:YYYY-MM-DD HH:mm:ss zz} [{name}:{function}]</> <level>{level.name:.4} {message}</>",
	colorize=True
)

load_dotenv()

# --- Configuration & DB Setup ---
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://user:password@localhost/dbname")

engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


# --- Database Models ---
class CallRecord(Base):
	__tablename__ = "calls"
	call_id = Column(String, primary_key=True, index=True)
	process_id = Column(String, index=True)
	status = Column(String, default="pending")  # pending, completed


class LabelState(Base):
	__tablename__ = "labels"
	id = Column(Integer, primary_key=True, index=True, autoincrement=True)
	call_id = Column(String, index=True)
	start_time = Column(Float)
	end_time = Column(Float)
	emotion = Column(Integer)
	speaker = Column(String)
	source = Column(String)  # 'gemini', 'manual'
	status = Column(String)  # 'suggested', 'accepted', 'rejected'
	version = Column(Integer, default=3)
	confidence = Column(Integer)


Base.metadata.create_all(bind=engine)


class Label(BaseModel):
	start_time: float
	end_time: float
	emotion: int
	speaker: str
	confidence: int


class LabelList(BaseModel):
	labels: List[Label]


class Gem:
	def __init__(self, flex_tier: bool = False) -> None:
		self.session_usage = TokenUsage(0, 0, 0, used_flex=flex_tier)
		self.model = GeminiClient()
		# ! WHen changing prompt, also update the default version in LabelState table
		self.prompt = """
The user will give you an audio file first, followed by a transcript.


Find these particular emotions in the given audio track. 

1. Cognitive Load / Hesitation 
2. Cold Anger / Tension
3. Hot Anger / Aggression
4. Psychological Distress
5. Vocal Fry / Disengagement

Find 0-3 instances of each. Every emotion does not need to be present in the audio.
For each detected anomaly, provide a confidence rating from 0-100 indicating how certain you are of the emotion based on the acoustic features.

Every emotion will not be present. Refine your search to only have "anomalies". 

Do NOT rely on the the transcript for finding these. We want a purely audio based analysis.

The user will also give you the transcript of the audio. This is purely for alignment.
Take this transcript but ONLY use it for aligning your timestamps by comparing with your sentences. 
Detect the speaker ID from the transcript. The timestamps must be in seconds format (up to 1 decimal).
Ensure the number of anomalies remains the same (by checking the texts).
		"""

	async def get_gemini_suggestions(
		self, model_name: str, audio: bytes, transcript: List[TranscribedSegment], flex: bool = False
	):
		t = "\n".join(f"{x}" for x in transcript)

		inputs: Inputs = [
			{"type": "audio", "data": audio},
			{"type": "text", "data": t},
		]

		res = await self._req(model_name, inputs, flex)
		if res is None:
			# try standard tier on failure
			logger.info("Likely dead. Trying again.")
			res = await self._req(model_name, inputs)
		return res

	async def get_gemini_suggestions_parted(
		self, model_name: str, audio: bytes, transcript: List[TranscribedSegment]
	):
		wv, _ = convert_buffer_to_waveform(audio)

		step = 10
		res_list: List[Label] = []
		for i in range(0, len(transcript), step):
			i_end = min(i + step, len(transcript))
			start = min(transcript[j].start for j in range(i, i_end))
			end = max(transcript[j].end for j in range(i, i_end))
			logger.info(
				f"Processing part {i} to {i_end} | start: {start:.2f}s, end: {end:.2f}s, duration: {end - start:.2f}s"
			)

			wv_part = wv[:, int(start * 16_000) : int(end * 16_000)]
			audio_part = convert_waveform_to_buffer(wv_part)

			t = "\n".join(f"{x}" for x in transcript[i:i_end])
			inputs: Inputs = [
				{"type": "audio", "data": audio_part},
				{"type": "text", "data": t},
			]

			res = await self._req(model_name, inputs)
			if res is None:
				logger.info("Likely dead. Trying again.")
				res = await self._req(model_name, inputs)
			if res is None:
				logger.error(f"Could not fetch for parts {i} to {i_end}")
			else:
				print(*res.labels, sep="\n")
				res_list += res.labels
		return LabelList(labels=res_list)

	async def _req(self, model_name: str, inputs: Inputs, flex: bool = False):
		logger.info(f"Sending request to gemini ({'flex' if flex else 'standard'} tier)")
		try:
			# Flex requests target 1-15 min latency, so we dynamically adjust the timeout
			timeout_sec = 1800 if flex else 90
			async with asyncio.timeout(timeout_sec):
				res, usage = await self.model.structured_chat_completion(
					model_name,
					system_prompt=self.prompt,
					inputs=inputs,
					response_format=LabelList,
					thinking_level="high",
					flex_tier=flex
				)
			self.session_usage += usage
			return res
		except errors.ClientError as e:
			logger.error(e)
			if e.code == 429:
				retryDelay = int(e.details['error']['details'][-1]['retryDelay'][:-1])
				logger.critical(f"Will wait for {retryDelay} seconds.")
				await asyncio.sleep(retryDelay + 1)
		except errors.ServerError as e:
			logger.error(e)
		except TimeoutError as e:
			logger.error(f"{e.strerror} | {e}")


class S3:
	def __init__(self) -> None:
		self.s3_client = boto3.client("s3")
		os.makedirs("s3_bulk_data", exist_ok=True)

	async def fetch_from_s3(self, process_id: str, call_id: str) -> Tuple[bytes, bytes]:
		if os.path.exists(f"s3_bulk_data/{call_id}.wav") and os.path.exists(
			f"s3_bulk_data/{call_id}.json"
		):
			# : already saved
			with open(f"s3_bulk_data/{call_id}.wav", "rb") as f:
				audio = f.read()
			with open(f"s3_bulk_data/{call_id}.json", "rb") as f:
				transcript = f.read()
			return audio, transcript

		audio_key = f"audio/process/batch/{process_id}/{call_id}.wav"
		transcript_key = f"transcript/process/batch/{process_id}/{call_id}.json"
		logger.info(f"Trying to fetch {audio_key}")
		loop = asyncio.get_running_loop()
		f0 = loop.run_in_executor(
			None, lambda: self.s3_client.get_object(Bucket="ienergizer-stt", Key=audio_key)
		)
		f1 = loop.run_in_executor(
			None, lambda: self.s3_client.get_object(Bucket="ienergizer-stt", Key=transcript_key)
		)
		audio_f, transcript_f = await asyncio.gather(f0, f1)
		audio, transcript = audio_f["Body"].read(), transcript_f["Body"].read()
		with open(f"s3_bulk_data/{call_id}.wav", "wb") as f:
			f.write(audio)
		with open(f"s3_bulk_data/{call_id}.json", "wb") as f:
			f.write(transcript)

		return audio, transcript


s3 = S3()


async def main(args):
	gem = Gem(flex_tier=args.flex)
	s3 = S3()
	db = SessionLocal()
	audio, t = await s3.fetch_from_s3(args.process_id, args.call_id)
	transcript = [TranscribedSegment(**x) for x in orjson.loads(t)]
	labels = db.query(LabelState).filter((LabelState.call_id == args.call_id) and (LabelState.source == 'gemini-high')).all()
	if len(labels) > 0:
		logger.warning("Labels already exist for this call_id. Skipping new labelling.")
		db.close()
		return

	# res = await gem.get_gemini_suggestions_parted(args.model, audio, transcript)
	res = await gem.get_gemini_suggestions(args.model, audio, transcript, args.flex)
	logger.info(f'{args.model}: {gem.session_usage} Est cost = {gem.session_usage.cost(args.model):.6f} USD')
	assert res is not None

	labels = []
	for pred in res.labels:
		labels.append(
			LabelState(
				call_id=args.call_id,
				start_time=pred.start_time,
				end_time=pred.end_time,
				emotion=pred.emotion,
				speaker=pred.speaker,
				source="gemini-high",
				status="suggested",
				confidence=pred.confidence,
			)
		)
	db.add_all(labels)
	db.commit()
	db.close()


if __name__ == "__main__":
	parser = argparse.ArgumentParser()
	parser.add_argument("process_id", type=str, help="The process id of the call to label")
	parser.add_argument("call_id", type=str, help="The callid of the call to label")
	parser.add_argument(
		"--model",
		type=str,
		default="gemini-3.1-pro-preview",
		help="The model to call for labelling",
	)
	parser.add_argument(
		"--flex",
		action=argparse.BooleanOptionalAction,
		default=False,
		help="Use the flex service tier for API requests - 50%% lower costs, latency ~10 minutes. Recommended to launch such requests in parallel.",
	)
	args = parser.parse_args()
	asyncio.run(main(args))