"""Étape 2 : construit l'index BM25 + l'index dense (Qdrant local).

    uv run python scripts/build_index.py
"""

from __future__ import annotations

import json

from ragct.config import get_settings
from ragct.embeddings import Embedder
from ragct.index import build_index


def main() -> None:
    s = get_settings()
    emb = Embedder(s)
    print(f"Embeddings : {emb.provider} / {emb.model}")
    meta = build_index(s, emb)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
