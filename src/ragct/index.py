"""Index hybride : BM25 (bm25s + stemming français) + dense (Qdrant local) → RRF → reranking.

Pipeline d'une requête :
  1. références explicites (« article L1234-9 ») → l'article est remonté en tête directement ;
  2. BM25 top-``bm25_k`` et dense top-``dense_k``, avec les mêmes filtres de métadonnées
     (titre du Livre II, date d'entrée en vigueur de la version) ;
  3. fusion Reciprocal Rank Fusion (k=60) ;
  4. reranking cross-encoder des ``rerank_candidates`` premiers ;
  5. on garde ``final_k`` chunks.
"""

from __future__ import annotations

import json
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import bm25s
import numpy as np
import Stemmer

from ragct.config import Settings
from ragct.corpus import extract_refs, read_jsonl
from ragct.embeddings import Embedder
from ragct.rerank import Reranker

COLLECTION = "code_travail"
_STEMMER = Stemmer.Stemmer("french")


def _tok(texts: list[str]):
    return bm25s.tokenize(texts, stopwords="fr", stemmer=_STEMMER.stemWords, show_progress=False)


def _date_int(s: str | None) -> int:
    if not s:
        return 0
    s = s.strip()
    if re.fullmatch(r"\d{4}", s):
        s = f"{s}-01-01"
    return int(s[:10].replace("-", ""))


# --------------------------------------------------------------------------- construction
def build_index(settings: Settings, embedder: Embedder) -> dict:
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, PointStruct, VectorParams

    chunks = read_jsonl(settings.chunks_path)
    out = settings.index_dir
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    # BM25
    t0 = time.perf_counter()
    retriever = bm25s.BM25()
    retriever.index(_tok([c["text"] for c in chunks]), show_progress=False)
    retriever.save(str(out / "bm25"))
    t_bm25 = time.perf_counter() - t0

    # Dense
    t0 = time.perf_counter()
    vecs = embedder.embed([c["text"] for c in chunks])
    t_embed = time.perf_counter() - t0
    client = QdrantClient(path=str(out / "qdrant"))
    client.create_collection(COLLECTION, vectors_config=VectorParams(size=vecs.shape[1], distance=Distance.COSINE))
    client.upsert(
        COLLECTION,
        points=[
            PointStruct(
                id=i,
                vector=vecs[i].tolist(),
                payload={
                    "chunk_id": c["chunk_id"], "doc_id": c["doc_id"], "titre": c["titre"],
                    "chapitre": c["chapitre"], "since_int": _date_int(c["in_force_since"]),
                },
            )
            for i, c in enumerate(chunks)
        ],
    )
    client.close()
    np.save(out / "embeddings.npy", vecs)
    meta = {
        "n_chunks": len(chunks), "embed_provider": embedder.provider, "embed_model": embedder.model,
        "dim": int(vecs.shape[1]), "bm25_seconds": round(t_bm25, 2), "embed_seconds": round(t_embed, 2),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


# --------------------------------------------------------------------------- recherche
@dataclass
class Hit:
    chunk: dict
    score: float
    sources: dict = field(default_factory=dict)  # rang dans chaque retriever + score de rerank

    @property
    def doc_id(self) -> str:
        return self.chunk["doc_id"]


@dataclass
class SearchResult:
    hits: list[Hit]
    timings: dict
    mode: str
    filters: dict

    @property
    def doc_ids(self) -> list[str]:
        seen: list[str] = []
        for h in self.hits:
            if h.doc_id not in seen:
                seen.append(h.doc_id)
        return seen


class Retriever:
    def __init__(self, settings: Settings, embedder: Embedder | None = None, reranker: Reranker | None = None):
        from qdrant_client import QdrantClient

        self.s = settings
        meta = json.loads((settings.index_dir / "meta.json").read_text(encoding="utf-8"))
        self.embedder = embedder or Embedder(settings)
        if meta["embed_model"] != self.embedder.model:
            raise RuntimeError(
                f"Index construit avec {meta['embed_model']} mais EMBED_MODEL={self.embedder.model}. "
                "Relancez scripts/build_index.py."
            )
        self.reranker = reranker if reranker is not None else Reranker(settings)
        self.chunks = read_jsonl(settings.chunks_path)
        self.by_doc: dict[str, list[dict]] = {}
        for c in self.chunks:
            self.by_doc.setdefault(c["doc_id"], []).append(c)
        self.articles = {a["doc_id"]: a for a in read_jsonl(settings.articles_path)}
        self.bm25 = bm25s.BM25.load(str(settings.index_dir / "bm25"))
        self.qdrant = QdrantClient(path=str(settings.index_dir / "qdrant"))

    # -- filtres
    def _keep(self, c: dict, titre: str | None, since: str | None) -> bool:
        if titre and titre.lower() not in (c["titre"] or "").lower():
            return False
        if since and _date_int(c["in_force_since"]) < _date_int(since):
            return False
        return True

    def _qdrant_filter(self, titre: str | None, since: str | None):
        from qdrant_client.models import FieldCondition, Filter, MatchText, Range

        must = []
        if titre:
            must.append(FieldCondition(key="titre", match=MatchText(text=titre)))
        if since:
            must.append(FieldCondition(key="since_int", range=Range(gte=_date_int(since))))
        return Filter(must=must) if must else None

    # -- retrievers élémentaires
    def bm25_search(self, query: str, k: int, titre=None, since=None) -> list[int]:
        q = _tok([query])
        if not q.vocab or not any(q.ids):
            return []
        n = len(self.chunks) if (titre or since) else min(k, len(self.chunks))
        idx, _ = self.bm25.retrieve(q, k=n, show_progress=False)
        out = [int(i) for i in idx[0] if self._keep(self.chunks[int(i)], titre, since)]
        return out[:k]

    def dense_search(self, query: str, k: int, titre=None, since=None) -> list[int]:
        qv = self.embedder.embed([query])[0]
        res = self.qdrant.query_points(
            COLLECTION, query=qv.tolist(), limit=k, query_filter=self._qdrant_filter(titre, since)
        ).points
        return [int(p.id) for p in res if self._keep(self.chunks[int(p.id)], titre, since)]

    # -- pipeline complet
    def search(self, query: str, k: int | None = None, mode: str = "hybrid_rerank",
               titre: str | None = None, since: str | None = None) -> SearchResult:
        k = k or self.s.final_k
        timings: dict[str, float] = {}
        ranks: dict[int, dict] = {}

        def add(name: str, ids: list[int]):
            for r, i in enumerate(ids):
                ranks.setdefault(i, {})[name] = r + 1

        if mode in ("bm25", "hybrid", "hybrid_rerank"):
            t0 = time.perf_counter()
            add("bm25", self.bm25_search(query, self.s.bm25_k, titre, since))
            timings["bm25_s"] = time.perf_counter() - t0
        if mode in ("dense", "hybrid", "hybrid_rerank"):
            t0 = time.perf_counter()
            add("dense", self.dense_search(query, self.s.dense_k, titre, since))
            timings["dense_s"] = time.perf_counter() - t0

        rrf = {i: sum(1.0 / (self.s.rrf_k + r) for r in d.values()) for i, d in ranks.items()}
        order = sorted(rrf, key=rrf.get, reverse=True)
        hits = [Hit(self.chunks[i], rrf[i], dict(ranks[i])) for i in order]

        if mode == "hybrid_rerank" and self.reranker.enabled and hits:
            cand = hits[: self.s.rerank_candidates]
            scores = self.reranker.scores(query, [h.chunk["text"] for h in cand])
            for h, sc in zip(cand, scores):
                h.score, h.sources["rerank"] = sc, round(sc, 4)
            hits = sorted(cand, key=lambda h: h.score, reverse=True)
            timings["rerank_s"] = self.reranker.last_latency_s

        # références explicites : « article L1234-9 » → en tête
        explicit = [r for r in extract_refs(query) if r in self.by_doc]
        if explicit:
            pinned = [Hit(c, float("inf"), {"explicit_ref": True}) for r in explicit for c in self.by_doc[r]]
            pinned_ids = {h.chunk["chunk_id"] for h in pinned}
            hits = pinned + [h for h in hits if h.chunk["chunk_id"] not in pinned_ids]

        return SearchResult(hits[:k], {k_: round(v, 4) for k_, v in timings.items()}, mode,
                            {"titre": titre, "since": since})

    def get_article(self, doc_id: str) -> dict | None:
        return self.articles.get(doc_id)

    def close(self):
        try:
            self.qdrant.close()
        except Exception:
            pass
