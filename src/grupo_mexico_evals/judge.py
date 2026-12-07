"""OpenAI judge for deepeval that skips deepeval's hard-coded model whitelist.

deepeval 2.9.3's ``GPTModel`` raises ``ValueError: Invalid model`` for any name not in its
``valid_gpt_models`` list (no GPT-5 family, etc.). This wraps the OpenAI SDK directly so any model
name your account can call works as a metric ``model=``.
"""

import os
import threading
from typing import Optional

from deepeval.models.base_model import DeepEvalBaseLLM
from openai import AsyncOpenAI, OpenAI
from pydantic import BaseModel

# deepeval only prices its own models, so it reports no cost for this judge. The cost is computed
# here from the token usage the API returns, using the USD prices per 1M tokens set in
# EVAL_JUDGE_INPUT_PRICE and EVAL_JUDGE_OUTPUT_PRICE. Without both prices, cost stays unknown.
PRICE_ENV_INPUT = "EVAL_JUDGE_INPUT_PRICE"
PRICE_ENV_OUTPUT = "EVAL_JUDGE_OUTPUT_PRICE"


def _env_price(name: str) -> Optional[float]:
    value = os.getenv(name, "").strip()
    return float(value) if value else None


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
        self.input_price = _env_price(PRICE_ENV_INPUT)  # USD per 1M input tokens
        self.output_price = _env_price(PRICE_ENV_OUTPUT)  # USD per 1M output tokens
        self._usage_lock = threading.Lock()
        self._input_tokens = 0
        self._output_tokens = 0
        super().__init__(self._model_name)

    def load_model(self):
        return self._client

    def get_model_name(self) -> str:
        return self._model_name

    def _messages(self, prompt: str) -> list[dict]:
        return [{"role": "user", "content": prompt}]

    def _count(self, resp) -> None:
        """Add the response's token usage to the running totals."""
        usage = getattr(resp, "usage", None)
        if usage is None:
            return
        with self._usage_lock:
            self._input_tokens += usage.prompt_tokens or 0
            self._output_tokens += usage.completion_tokens or 0

    def usage(self) -> tuple[int, int]:
        """``(input_tokens, output_tokens)`` used so far by this judge."""
        with self._usage_lock:
            return self._input_tokens, self._output_tokens

    def spent_since(self, start: tuple[int, int]) -> Optional[float]:
        """USD spent since ``start`` (an earlier ``usage()`` result), or None without both prices."""
        if self.input_price is None or self.output_price is None:
            return None
        input_tokens, output_tokens = self.usage()
        return (
            (input_tokens - start[0]) * self.input_price
            + (output_tokens - start[1]) * self.output_price
        ) / 1_000_000

    def generate(self, prompt: str, schema: Optional[type[BaseModel]] = None):
        if schema is not None:
            resp = self._client.chat.completions.parse(
                model=self._model_name,
                messages=self._messages(prompt),
                response_format=schema,
                **self._kwargs,
            )
            self._count(resp)
            return resp.choices[0].message.parsed
        resp = self._client.chat.completions.create(
            model=self._model_name, messages=self._messages(prompt), **self._kwargs
        )
        self._count(resp)
        return resp.choices[0].message.content

    async def a_generate(self, prompt: str, schema: Optional[type[BaseModel]] = None):
        if schema is not None:
            resp = await self._async_client.chat.completions.parse(
                model=self._model_name,
                messages=self._messages(prompt),
                response_format=schema,
                **self._kwargs,
            )
            self._count(resp)
            return resp.choices[0].message.parsed
        resp = await self._async_client.chat.completions.create(
            model=self._model_name, messages=self._messages(prompt), **self._kwargs
        )
        self._count(resp)
        return resp.choices[0].message.content
