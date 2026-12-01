"""Étape 1 : télécharge LEGI (Code du travail), sélectionne Livre II T.I–IV, nettoie, découpe.

    uv run python scripts/build_corpus.py

Produit data/processed/articles.jsonl, chunks.jsonl et corpus_stats.json (repris dans DATA_CARD.md).
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import statistics
from pathlib import Path

from ragct.config import get_settings
from ragct.corpus import chunk_article, download_code_travail, load_articles, write_jsonl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-json", type=Path, default=None, help="JSON LEGI déjà téléchargé (sinon téléchargement)")
    ap.add_argument("--show-samples", type=int, default=0, help="affiche N articles et N chunks au hasard")
    args = ap.parse_args()

    s = get_settings()
    raw = args.raw_json or download_code_travail(s.data_dir / "raw")
    articles = load_articles(raw)
    chunks = [c for a in articles for c in chunk_article(a)]
    write_jsonl(s.articles_path, articles)
    write_jsonl(s.chunks_path, chunks)

    words = [len(a.text.split()) for a in articles]
    cwords = [len(c.body.split()) for c in chunks]
    years = collections.Counter((a.in_force_since or "????")[:4] for a in articles)
    stats = {
        "n_articles": len(articles),
        "n_chunks": len(chunks),
        "n_articles_split": sum(1 for a in articles if len(a.text.split()) > 300),
        "article_words": {
            "min": min(words), "median": statistics.median(words), "mean": round(statistics.mean(words), 1),
            "p90": sorted(words)[int(0.9 * len(words))], "max": max(words),
        },
        "chunk_words": {"median": statistics.median(cwords), "max": max(cwords)},
        "by_titre": dict(collections.Counter(a.titre for a in articles)),
        "in_force_since_by_year": dict(sorted(years.items())),
        "with_nota": sum(1 for a in articles if a.nota),
        "with_cross_refs": sum(1 for a in articles if a.refs),
    }
    (s.processed_dir / "corpus_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))

    if args.show_samples:
        rng = random.Random(0)
        for a in rng.sample(articles, args.show_samples):
            print(f"\n=== {a.doc_id} | {a.chapitre}\n{a.text[:500]}")
        for c in rng.sample(chunks, args.show_samples):
            print(f"\n--- chunk {c.chunk_id}\n{c.text[:400]}")


if __name__ == "__main__":
    main()
