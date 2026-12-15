import base64
import os
from dataclasses import dataclass
from typing import List, Literal, Optional, Tuple, TypedDict, Union

import orjson
from dotenv import load_dotenv
from google import genai
from google.genai.types import (
	ContentListUnion,
	ContentListUnionDict,
	ContentUnionDict,
	GenerateContentResponse,
	ServiceTier,
	ThinkingConfigDict,
	ThinkingLevel,
)
from loguru import logger
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletion, ChatCompletionContentPartParam, ParsedChatCompletion
from openai.types.shared.chat_model import ChatModel
from pydantic import BaseModel, ValidationError

load_dotenv()

type FullResponse[T: BaseModel] = ParsedChatCompletion[T] | ChatCompletion | GenerateContentResponse


class InputText(TypedDict):
	type: Literal["text"]
	data: str


class InputAudio(TypedDict):
	type: Literal["audio"]
	data: bytes


# ! audio format will be forced to wav.
# input should be of tyoe {'type': 'text', 'data': str} | {'type': 'audio', 'data': {'audio': bytes, 'format': str}}
type Inputs = List[Union[InputText, InputAudio]]


@dataclass
class TokenUsage:
	input_text: int
	input_audio: int
	output_text: int
	cached: int = 0
	used_flex: bool = False

	def __add__(self, other: 'TokenUsage') -> 'TokenUsage':
		return TokenUsage(
			input_text=self.input_text + other.input_text,
			input_audio=self.input_audio + other.input_audio,
			output_text=self.output_text + other.output_text,
			cached=self.cached + other.cached,
			used_flex=self.used_flex and other.used_flex
		)

	def __repr__(self) -> str:
		return f"Tokens Used: input_text={self.input_text}, input_audio={self.input_audio}, output_text={self.output_text} [cached={self.cached}; flex tier={self.used_flex}]"

	def cost(self, model_name: str) -> float:
		pricing = pricing_per_1M[model_name]
		cost = (
			(self.input_text / 1_000_000) * pricing.input_text
			+ (self.input_audio / 1_000_000) * pricing.input_audio
			+ (self.output_text / 1_000_000) * pricing.output_text
		)
		if self.used_flex:
			return cost/2
		return cost


class MultiModalMultiModelClient:
	def __init__(self) -> None:
		raise NotImplementedError


def llm_schema_from_basemodel(T: type[BaseModel]) -> str:
	f = {}
	for k, v in T.model_fields.items():
		assert v.annotation is not None
		f[k] = repr(v.annotation)
	return orjson.dumps(f).decode()


def b64_encode(audio: bytes):
	return base64.b64encode(audio).decode("utf-8")


beg_for_json_prompt = """
Your output should be strictly JSON following this structure:
{schema}

Do not include any additional text or explanations outside of the JSON structure.
Do not add any markdown formatting/code blocks etc., just raw json.
"""


class OpenAIClient(MultiModalMultiModelClient):
	def __init__(self):
		self.client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

	@classmethod
	def format_inputs(cls, inputs: Inputs) -> List[ChatCompletionContentPartParam]:
		contents: List[ChatCompletionContentPartParam] = []
		for item in inputs:
			if item["type"] == "text":
				contents.append({"type": "text", "text": item["data"]})
			else:
				contents.append(
					{
						"type": "input_audio",
						"input_audio": {"data": b64_encode(item["data"]), "format": "wav"},
					}
				)
		return contents

	async def structured_chat_completion[T: BaseModel](
		self, model: ChatModel | str, system_prompt: str, inputs: Inputs, response_format: type[T]
	) -> Tuple[Optional[T], TokenUsage]:
		contents = self.format_inputs(inputs)
		if model in ["gpt-4o-audio-preview", "gpt-4o-mini-audio-preview"]:
			# : gpt-4o-audio models cannot return structured output directly
			res = await self.client.chat.completions.create(
				model=model,
				messages=[
					{
						"role": "system",
						"content": system_prompt
						+ beg_for_json_prompt.format(
							schema=llm_schema_from_basemodel(response_format)
						),
					},
					{"role": "user", "content": contents},
				],
			)
			generated = res.choices[0].message.content or ""
			try:
				return response_format.model_validate_json(generated), self.usage(res)
			except ValidationError as e:
				logger.error(
					f"LLM did not generate structured output.\nOutput: '{generated}'\n Error: {e}"
				)
				# ! second call for correction?
				return None, self.usage(res)

		response = await self.client.chat.completions.parse(
			model=model,
			reasoning_effort="minimal",
			messages=[
				{"role": "system", "content": system_prompt},
				{"role": "user", "content": contents},
			],
			response_format=response_format,
		)
		return response.choices[0].message.parsed, self.usage(response)

	def usage(self, response: ParsedChatCompletion | ChatCompletion) -> TokenUsage:
		t = TokenUsage(0, 0, 0)
		# import ipdb; ipdb.set_trace()
		assert response.usage is not None
		if (r := response.usage.prompt_tokens_details):
			t.input_audio += r.audio_tokens or 0
			t.cached += r.cached_tokens or 0
			if getattr(r, 'text_tokens', None):
				t.input_text += r.text_tokens
		else:
			t.input_text += response.usage.prompt_tokens

			t.output_text += response.usage.completion_tokens
		return t


class GeminiClient(MultiModalMultiModelClient):
	def __init__(self):
		self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY")).aio

	@classmethod
	def format_inputs(cls, inputs: Inputs) -> ContentListUnion | ContentListUnionDict:
		contents: ContentListUnion | ContentListUnionDict = []
		for item in inputs:
			if item["type"] == "text":
				contents.append(item["data"])
			else:
				contents.append(
					genai.types.Part.from_bytes(data=item["data"], mime_type="audio/wav")
				)
		return contents

	def usage(self, response: GenerateContentResponse, flex_tier: bool) -> TokenUsage:
		t = TokenUsage(0, 0, 0)
		assert response.usage_metadata is not None
		if response.usage_metadata.prompt_tokens_details is not None:
			for i in response.usage_metadata.prompt_tokens_details:
				if i.modality == genai.types.MediaModality.AUDIO:
					t.input_audio += i.token_count or 0
				else:
					t.input_text += i.token_count or 0
		else:
			t.input_text += response.usage_metadata.prompt_token_count or 0

		if response.usage_metadata.candidates_tokens_details is not None:
			for i in response.usage_metadata.candidates_tokens_details:
				t.output_text += i.token_count or 0
		else:
			t.output_text += response.usage_metadata.candidates_token_count or 0

		if response.usage_metadata.cache_tokens_details is not None:
			for i in response.usage_metadata.cache_tokens_details:
				t.cached += i.token_count or 0
		else:
			t.cached += response.usage_metadata.cached_content_token_count or 0

		t.used_flex = flex_tier
		return t

	async def structured_chat_completion[T: BaseModel](
		self, model: str, system_prompt: ContentUnionDict, inputs: Inputs, response_format: type[T], thinking_level: Optional[str] = None, flex_tier: bool = False
	) -> Tuple[Optional[T], TokenUsage]:
		contents = self.format_inputs(inputs)
		response = await self.client.models.generate_content(
			model=model,
			contents=contents,
			config={
				"system_instruction": system_prompt,
				"response_schema": response_format,
				"thinking_config": ThinkingConfigDict(thinking_level=thinking_level or ThinkingLevel.MINIMAL),
				"service_tier": ServiceTier.FLEX if flex_tier else None,
			},
		)
		if not isinstance(response.parsed, response_format):
			logger.error(f"LLM did not generate structured output.\nOutput: '{response.parsed}'")
			return None, self.usage(response, flex_tier)
		return response.parsed, self.usage(response, flex_tier)


@dataclass
class Pricing:
	input_audio: float
	input_text: float
	output_text: float

pricing_per_1M = {
	'gemini-3.1-pro-preview': Pricing(
		input_audio=2.0,
		input_text=2.0,
		output_text=12.0
	),
	'gemini-3-flash-preview': Pricing(
		input_audio=1.0,
		input_text=0.5,
		output_text=3.0
	),
	'gemini-2.5-flash-preview': Pricing(
		input_audio=1.0,
		input_text=0.3,
		output_text=2.5
	),
	'gpt-4o-mini-audio-preview': Pricing(
		input_audio=10.0,
		input_text=0.15,
		output_text=0.6
	),
	'gpt-4o-audio-preview': Pricing(
		input_audio=40.0,
		input_text=2.5,
		output_text=10.0
	),
	'gpt-5-mini': Pricing(
		input_audio=0.0,
		input_text=0.25,
		output_text=2.0
	),
}