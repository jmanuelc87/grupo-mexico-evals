"""OpenAI embeddings for deepeval's chunker, with a cap on concurrent requests.

deepeval's chunker embeds each document's chunks in one request, and it starts every document at
once. With hundreds of documents that means hundreds of large requests in flight, which hits rate
limits. This embedder splits the texts into batches and allows only ``max_concurrent`` requests at
a time, across all documents.
"""

import asyncio
import os
from typing import List, Optional

from deepeval.models import DeepEvalBaseEmbeddingModel
from openai import AsyncOpenAI, OpenAI


class ThrottledOpenAIEmbedder(DeepEvalBaseEmbeddingModel):
    def __init__(
        self,
        model: str = "text-embedding-3-small",
        *,
        api_key: Optional[str] = None,
        max_concurrent: int = 25,
        batch_size: int = 100,
    ):
        self.batch_size = batch_size
        self._api_key = api_key or os.getenv("OPENAI_API_KEY")
        self._semaphore = asyncio.Semaphore(max_concurrent)
        super().__init__(model)

    def load_model(self, *args, **kwargs):
        return OpenAI(api_key=self._api_key)

    def get_model_name(self) -> str:
        return self.model_name

    def _batches(self, texts: List[str]) -> List[List[str]]:
        return [texts[i : i + self.batch_size] for i in range(0, len(texts), self.batch_size)]

    def embed_text(self, text: str) -> List[float]:
        return self.embed_texts([text])[0]

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        client = self.load_model()
        vectors: List[List[float]] = []
        for batch in self._batches(texts):
            response = client.embeddings.create(input=batch, model=self.model_name)
            vectors.extend(item.embedding for item in response.data)
        return vectors

    async def a_embed_text(self, text: str) -> List[float]:
        return (await self.a_embed_texts([text]))[0]

    async def a_embed_texts(self, texts: List[str]) -> List[List[float]]:
        client = AsyncOpenAI(api_key=self._api_key)

        async def embed_batch(batch: List[str]) -> List[List[float]]:
            async with self._semaphore:
                response = await client.embeddings.create(input=batch, model=self.model_name)
                return [item.embedding for item in response.data]

        # gather keeps batch order, so vectors line up with texts
        results = await asyncio.gather(*(embed_batch(b) for b in self._batches(texts)))
        return [vector for batch in results for vector in batch]
