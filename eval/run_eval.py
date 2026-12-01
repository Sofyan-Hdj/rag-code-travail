"""Évaluation de bout en bout sur le golden set.

    uv run python eval/run_eval.py --questions eval/golden.jsonl --out eval/

Écrit dans --out :
  results.jsonl  une ligne par question : réponse, sources citées, documents récupérés, tokens
                 entrée/sortie, latence, appels d'outils, raison d'arrêt, coût, verdict du juge
  metrics.json   métriques agrégées (retrieval, citations, justesse, abstention, coût, latence)
  report.md      tableau lisible + liste des échecs pour l'analyse d'erreurs
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from tqdm import tqdm

from ragct.agent import Assistant
from ragct.config import get_settings
from ragct.corpus import read_jsonl
from ragct.evaluation import aggregate, dumps, judge, report_md, score_row
from ragct.index import Retriever
from ragct.llm import LLM


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", type=Path, default=Path("eval/golden.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("eval/"))
    ap.add_argument("--mode", choices=["agent", "rag"], default="agent")
    ap.add_argument("--retrieval-mode", choices=["bm25", "dense", "hybrid", "hybrid_rerank"], default="hybrid_rerank")
    ap.add_argument("--no-judge", action="store_true", help="sans LLM-as-judge (plus rapide)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ids", nargs="*", default=None, help="n'évaluer que ces ids (ex. q001 q017)")
    ap.add_argument("--tag", default="", help="suffixe des fichiers de sortie, ex. --tag _rag")
    args = ap.parse_args()

    s = get_settings()
    qs = read_jsonl(args.questions)
    if args.ids:
        qs = [q for q in qs if q["id"] in set(args.ids)]
    if args.limit:
        qs = qs[: args.limit]

    retriever = Retriever(s)
    missing = sorted({d for q in qs for d in q["gold_docs"] if d not in retriever.articles})
    if missing:
        print(f"ATTENTION : gold_docs absents du corpus : {missing}", file=sys.stderr)

    assistant = Assistant(s, retriever)
    judge_llm = None
    if not args.no_judge:
        judge_llm = LLM(s, model=s.judge_model or None, base_url=s.judge_base_url or None,
                        api_key=s.judge_api_key or None,
                        provider=("openai" if s.judge_base_url and "11434" not in s.judge_base_url else None))

    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    res_path = args.out / f"results{args.tag}.jsonl"
    with res_path.open("w", encoding="utf-8") as f:
        for q in tqdm(qs, desc="questions"):
            res = assistant.answer(q["question"], mode=args.mode, retrieval_mode=args.retrieval_mode)
            t = res.trace.to_dict(s)
            row = {
                "id": q["id"], "type": q.get("type", ""), "question": q["question"],
                "answer": res.answer, "answerable": res.answerable, "confidence": res.confidence,
                "cited_sources": res.cited_sources, "citations": res.citations,
                "retrieved_doc_ids": res.retrieved_doc_ids,
                "initial_retrieved_doc_ids": t["retrieval"][0]["doc_ids"] if t["retrieval"] else [],
                "gold_docs": q["gold_docs"], "expected_answer": q["answer"],
                "tokens_in": t["tokens_in"], "tokens_out": t["tokens_out"], "latency_s": t["latency_s"],
                "cost_usd": t["cost_usd"], "ref_api_cost_usd": t["ref_api_cost_usd"],
                "n_llm_calls": t["n_llm_calls"],
                "tool_calls": [{"name": x["name"], "arguments": x["arguments"], "ok": x["ok"]} for x in t["tool_calls"]],
                "stop_reason": res.stop_reason, "warnings": res.warnings,
                "llm_calls": t["llm_calls"], "retrieval_timings": [r.get("timings") for r in t["retrieval"]],
            }
            if judge_llm and q["gold_docs"]:
                row["judge"] = judge(judge_llm, q["question"], q["answer"], res.answer)
            row["final"] = score_row(row)
            rows.append(row)
            f.write(dumps(row) + "\n")
            f.flush()

    metrics = aggregate(rows)
    meta = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "llm": f"{assistant.llm.provider}:{assistant.llm.model}",
        "embed": f"{retriever.embedder.provider}:{retriever.embedder.model}",
        "rerank": retriever.reranker.model,
        "judge": f"{judge_llm.provider}:{judge_llm.model}" if judge_llm else "aucun",
        "mode": args.mode, "retrieval_mode": args.retrieval_mode, "questions": str(args.questions),
    }
    (args.out / f"metrics{args.tag}.json").write_text(json.dumps({"meta": meta, **metrics}, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out / f"report{args.tag}.md").write_text(report_md(meta, metrics, rows), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"\n→ {res_path}, {args.out / f'metrics{args.tag}.json'}, {args.out / f'report{args.tag}.md'}")
    retriever.close()


if __name__ == "__main__":
    main()
