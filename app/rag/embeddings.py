"""Embedding provider with OpenAI primary and local SentenceTransformer fallback."""

from __future__ import annotations

import os
from functools import lru_cache

from app.config import get_config, has_openai_key


class Embedder:
    def __init__(self, provider: str, model_name: str):
        self.provider = provider
        self.model_name = model_name
        self._client = None
        self._st_model = None

        if provider == "openai":
            from openai import OpenAI

            self._client = OpenAI()
        else:
            from sentence_transformers import SentenceTransformer

            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            try:
                self._st_model = SentenceTransformer(model_name, local_files_only=True)
            except Exception:
                os.environ.pop("HF_HUB_OFFLINE", None)
                self._st_model = SentenceTransformer(model_name)

    @property
    def signature(self) -> str:
        return f"{self.provider}:{self.model_name}"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if self.provider == "openai":
            resp = self._client.embeddings.create(model=self.model_name, input=texts)
            return [d.embedding for d in resp.data]
        vecs = self._st_model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [v.tolist() for v in vecs]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    cfg = get_config()
    if cfg.embeddings.provider == "openai" and has_openai_key():
        return Embedder(provider="openai", model_name=cfg.embeddings.model)
    return Embedder(provider="local", model_name="all-MiniLM-L6-v2")
