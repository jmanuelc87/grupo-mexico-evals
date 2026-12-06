"""OpenAI judge for deepeval that skips deepeval's hard-coded model whitelist.

deepeval 2.9.3's ``GPTModel`` raises ``ValueError: Invalid model`` for any name not in its
``valid_gpt_models`` list (no GPT-5 family, etc.). This wraps the OpenAI SDK directly so any model
name your account can call works as a metric ``model=``.
"""

import os
from typing import Optional

from deepeval.models.base_model import DeepEvalBaseLLM
from openai import AsyncOpenAI, OpenAI
from pydantic import BaseModel


class OpenAIJudge(DeepEvalBaseLLM):
    def __init__(
        self,
        model: Optional[str] = None,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: Optional[float] = None,
        reasoning_effort: Optional[str] = None,
    ):
        """
        ``temperature`` is omitted by default because reasoning models (o-series, GPT-5) reject it.
        Set it only for non-reasoning models. ``reasoning_effort`` ("minimal"/"low"/"medium"/"high")
        is forwarded only when set.
        """
        self._model_name = model or os.getenv("EVAL_JUDGE_MODEL", "gpt-6-luna")
        self._kwargs = {}
        if temperature is not None:
            self._kwargs["temperature"] = temperature
        if reasoning_effort is not None:
            self._kwargs["reasoning_effort"] = reasoning_effort
        self._client = OpenAI(api_key=api_key, base_url=base_url)
        self._async_client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        super().__init__(self._model_name)

    def load_model(self):
        return self._client

    def get_model_name(self) -> str:
        return self._model_name

    def _messages(self, prompt: str) -> list[dict]:
        return [{"role": "user", "content": prompt}]

    def generate(self, prompt: str, schema: Optional[type[BaseModel]] = None):
        if schema is not None:
            resp = self._client.chat.completions.parse(
                model=self._model_name,
                messages=self._messages(prompt),
                response_format=schema,
                **self._kwargs,
            )
            return resp.choices[0].message.parsed
        resp = self._client.chat.completions.create(
            model=self._model_name, messages=self._messages(prompt), **self._kwargs
        )
        return resp.choices[0].message.content

    async def a_generate(self, prompt: str, schema: Optional[type[BaseModel]] = None):
        if schema is not None:
            resp = await self._async_client.chat.completions.parse(
                model=self._model_name,
                messages=self._messages(prompt),
                response_format=schema,
                **self._kwargs,
            )
            return resp.choices[0].message.parsed
        resp = await self._async_client.chat.completions.create(
            model=self._model_name, messages=self._messages(prompt), **self._kwargs
        )
        return resp.choices[0].message.content
