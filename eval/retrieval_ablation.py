"""Ablation du retrieval seul (sans LLM) : BM25 vs dense vs hybride vs hybride + reranking.

    uv run python eval/retrieval_ablation.py --questions eval/golden.jsonl --out eval/

Rapide (quelques secondes à une minute) : c'est l'expérience qui justifie les choix d'architecture.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from ragct.config import get_settings
from ragct.corpus import read_jsonl
from ragct.evaluation import hit_at, mrr, recall_at
from ragct.index import Retriever

MODES = ["bm25", "dense", "hybrid", "hybrid_rerank"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", type=Path, default=Path("eval/golden.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("eval/"))
    ap.add_argument("--k", type=int, default=10)
    args = ap.parse_args()

    s = get_settings()
    r = Retriever(s)
    qs = [q for q in read_jsonl(args.questions) if q["gold_docs"]]
    modes = MODES if r.reranker.enabled else MODES[:3]
    table = {}
    for mode in modes:
        lat, h1, r3, r5, r10, m = [], [], [], [], [], []
        for q in qs:
            t0 = time.perf_counter()
            ids = r.search(q["question"], k=args.k, mode=mode).doc_ids
            lat.append(time.perf_counter() - t0)
            g = q["gold_docs"]
            h1.append(hit_at(ids, g, 1)); r3.append(recall_at(ids, g, 3)); r5.append(recall_at(ids, g, 5))
            r10.append(recall_at(ids, g, 10)); m.append(mrr(ids, g))
        table[mode] = {k: round(statistics.mean(v), 3) for k, v in
                       {"hit@1": h1, "recall@3": r3, "recall@5": r5, "recall@10": r10, "mrr": m}.items()}
        table[mode]["latency_ms_mean"] = round(1000 * statistics.mean(lat), 1)

    meta = {"embed": r.embedder.model, "rerank": r.reranker.model, "n_questions": len(qs)}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "retrieval_ablation.json").write_text(json.dumps({"meta": meta, "results": table}, indent=2), encoding="utf-8")
    lines = [f"# Ablation retrieval ({len(qs)} questions avec gold_docs, embeddings `{meta['embed']}`, reranker `{meta['rerank']}`)", "",
             "| Mode | Hit@1 | Recall@3 | Recall@5 | Recall@10 | MRR | Latence (ms) |", "|---|---|---|---|---|---|---|"]
    for mode, v in table.items():
        lines.append(f"| {mode} | {v['hit@1']} | {v['recall@3']} | {v['recall@5']} | {v['recall@10']} | {v['mrr']} | {v['latency_ms_mean']} |")
    (args.out / "retrieval_ablation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    r.close()


if __name__ == "__main__":
    main()
