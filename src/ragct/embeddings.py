"""Embeddings denses.

Par défaut : bge-m3 servi par Ollama (``ollama pull bge-m3``), via l'endpoint OpenAI-compatible
``/v1/embeddings``. bge-m3 est multilingue (bon en français), 1024 dimensions, 8k tokens de contexte,
et ne demande pas de préfixe query/passage.

Le fournisseur ``hash`` est un vecteur de n-grammes de caractères haché : il ne sert QU'À faire
tourner les tests et la CI hors-ligne. Ne pas l'utiliser pour des résultats rapportés.
"""

from __future__ import annotations

import hashlib
import re
import time

import numpy as np

from ragct.config import Settings


class Embedder:
    def __init__(self, settings: Settings):
        self.s = settings
        self.provider = settings.embed_provider
        self.model = settings.embed_model if self.provider != "hash" else "hash-ngram-512"
        self._client = None
        if self.provider in ("ollama", "openai"):
            from openai import OpenAI

            self._client = OpenAI(base_url=settings.embed_base_url, api_key=settings.embed_api_key)
        self.last_latency_s = 0.0

    def embed(self, texts: list[str]) -> np.ndarray:
        t0 = time.perf_counter()
        if self.provider == "hash":
            out = np.stack([_hash_vec(t) for t in texts])
        else:
            vecs: list[list[float]] = []
            bs = self.s.embed_batch_size
            for i in range(0, len(texts), bs):
                resp = self._client.embeddings.create(model=self.model, input=texts[i : i + bs])
                vecs.extend(d.embedding for d in resp.data)
            out = np.asarray(vecs, dtype=np.float32)
        out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-12
        self.last_latency_s = time.perf_counter() - t0
        return out


def _hash_vec(text: str, dim: int = 512) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    t = re.sub(r"\s+", " ", text.lower())
    for n in (3, 4):
        for i in range(len(t) - n + 1):
            h = int.from_bytes(hashlib.md5(t[i : i + n].encode()).digest()[:4], "little")
            v[h % dim] += 1.0
    return np.log1p(v)
