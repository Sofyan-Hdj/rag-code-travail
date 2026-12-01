"""Reranking par cross-encoder (ONNX via fastembed, sans PyTorch).

Défaut : BAAI/bge-reranker-v2-m3 quantifié int8 (~0,6 Go), multilingue, même famille que
l'embedding bge-m3. Téléchargé automatiquement depuis Hugging Face au premier lancement.
"""

from __future__ import annotations

import time

from ragct.config import Settings


class Reranker:
    def __init__(self, settings: Settings):
        self.provider = settings.rerank_provider
        self.model = settings.rerank_model if self.provider != "none" else "none"
        self._enc = None
        self.last_latency_s = 0.0
        if self.provider == "fastembed":
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._enc = TextCrossEncoder(model_name=settings.rerank_model)

    @property
    def enabled(self) -> bool:
        return self._enc is not None

    def scores(self, query: str, docs: list[str]) -> list[float]:
        t0 = time.perf_counter()
        out = [float(x) for x in self._enc.rerank(query, docs)] if self._enc else [0.0] * len(docs)
        self.last_latency_s = time.perf_counter() - t0
        return out
