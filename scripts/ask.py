"""Poser une question en ligne de commande.

    uv run python scripts/ask.py "Quelle est la durée maximale de la période d'essai d'un cadre ?"
    uv run python scripts/ask.py --mode rag --trace "..."
"""

from __future__ import annotations

import argparse
import json

from ragct.agent import Assistant
from ragct.config import get_settings
from ragct.index import Retriever


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--mode", choices=["agent", "rag"], default="agent")
    ap.add_argument("--trace", action="store_true", help="affiche la trace complète")
    args = ap.parse_args()

    s = get_settings()
    r = Retriever(s)
    res = Assistant(s, r).answer(args.question, mode=args.mode)
    print(f"\n{res.answer}\n")
    for c in res.citations:
        art = r.get_article(c["article"])
        print(f"  • {c['article']} — « {c['extrait'][:120]} »  {art['url'] if art else ''}")
    t = res.trace.to_dict(s)
    print(f"\n[{res.stop_reason}] confiance={res.confidence} | {t['latency_s']} s | "
          f"tokens {t['tokens_in']}→{t['tokens_out']} | outils={[x['name'] for x in t['tool_calls']]} | "
          f"coût={t['cost_usd']} $ (équiv. API {t['ref_api_cost_usd']} $)")
    for w in res.warnings:
        print(f"  ! {w}")
    if args.trace:
        print(json.dumps(t, ensure_ascii=False, indent=2))
    r.close()


if __name__ == "__main__":
    main()
