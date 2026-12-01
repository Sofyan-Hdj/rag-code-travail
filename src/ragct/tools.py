"""Outils exposés à l'agent (schémas au format « function calling »)."""

from __future__ import annotations

import json
import re
import time
from typing import Callable

from ragct.corpus import normalize_article_num
from ragct.index import Retriever
from ragct.tracking import ToolCall, Trace

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "rechercher_articles",
            "description": "Recherche hybride dans le Code du travail (Livre II, Titres I à IV). "
                           "À utiliser si les articles fournis ne suffisent pas, avec une requête reformulée.",
            "parameters": {
                "type": "object",
                "properties": {
                    "requete": {"type": "string", "description": "requête en français"},
                    "titre": {"type": "string", "enum": ["Titre II", "Titre III", "Titre IV"],
                              "description": "II = formation/exécution, III = rupture du CDI, IV = CDD"},
                    "depuis": {"type": "string", "description": "année AAAA : seulement les articles dont la version en vigueur date de cette année ou après"},
                },
                "required": ["requete"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lire_article",
            "description": "Renvoie le texte intégral d'un article à partir de son numéro (ex. L1234-9).",
            "parameters": {"type": "object", "properties": {"numero": {"type": "string"}}, "required": ["numero"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calcul_preavis_licenciement",
            "description": "Durée légale minimale du préavis de licenciement (art. L1234-1) selon l'ancienneté.",
            "parameters": {
                "type": "object",
                "properties": {
                    "anciennete_mois": {"type": "number", "description": "ancienneté de services continus, en mois"},
                    "faute_grave": {"type": "boolean"},
                },
                "required": ["anciennete_mois"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calcul_indemnite_fin_cdd",
            "description": "Indemnité de fin de contrat d'un CDD (art. L1243-8) : 10 % de la rémunération brute totale.",
            "parameters": {
                "type": "object",
                "properties": {"remuneration_brute_totale": {"type": "number", "description": "en euros"}},
                "required": ["remuneration_brute_totale"],
            },
        },
    },
]


def _num(x, default=0.0) -> float:
    try:
        return float(str(x).replace(",", ".").replace("€", "").strip())
    except Exception:
        return default


class Toolbox:
    def __init__(self, retriever: Retriever, trace: Trace, seen_docs: list[str]):
        self.r = retriever
        self.trace = trace
        self.seen = seen_docs  # documents vus par le modèle (citations autorisées)
        self.impl: dict[str, Callable[..., dict]] = {
            "rechercher_articles": self.rechercher_articles,
            "lire_article": self.lire_article,
            "calcul_preavis_licenciement": self.calcul_preavis_licenciement,
            "calcul_indemnite_fin_cdd": self.calcul_indemnite_fin_cdd,
        }

    def call(self, name: str, arguments: dict) -> str:
        t0 = time.perf_counter()
        fn = self.impl.get(name)
        ok = True
        try:
            result = fn(**arguments) if fn else {"erreur": f"outil inconnu : {name}"}
            ok = fn is not None and "erreur" not in result
        except TypeError as e:
            result, ok = {"erreur": f"arguments invalides : {e}"}, False
        out = json.dumps(result, ensure_ascii=False)
        self.trace.tool_calls.append(ToolCall(name, arguments, round(time.perf_counter() - t0, 4), ok, out[:300]))
        self.trace.log(f"outil {name}({arguments}) → {'ok' if ok else 'erreur'}")
        return out

    def _see(self, doc_id: str):
        if doc_id not in self.seen:
            self.seen.append(doc_id)

    # -- implémentations
    def rechercher_articles(self, requete: str, titre: str | None = None, depuis: str | None = None) -> dict:
        depuis = depuis if depuis and re.fullmatch(r"\d{4}(-\d{2}-\d{2})?", str(depuis)) else None
        res = self.r.search(requete, k=4, titre=titre or None, since=depuis)
        self.trace.retrieval.append({"query": requete, "by": "tool", "doc_ids": res.doc_ids,
                                     "filters": res.filters, "timings": res.timings})
        for d in res.doc_ids:
            self._see(d)
        return {"articles": [{"numero": h.doc_id, "en_vigueur_depuis": h.chunk["in_force_since"],
                              "texte": h.chunk["body"][:900]} for h in res.hits]}

    def lire_article(self, numero: str) -> dict:
        num = normalize_article_num(numero)
        art = self.r.get_article(num)
        if not art:
            return {"erreur": f"article {num} absent du corpus (seuls L1211-1 à L1248-11 sont indexés)"}
        self._see(num)
        return {"numero": num, "section": " > ".join(art["breadcrumb"][-2:]),
                "en_vigueur_depuis": art["in_force_since"], "texte": art["text"][:3000],
                "nota": (art["nota"] or "")[:500]}

    def calcul_preavis_licenciement(self, anciennete_mois, faute_grave: bool = False) -> dict:
        m = _num(anciennete_mois)
        self._see("L1234-1")
        if faute_grave in (True, "true", "True"):
            res = "aucun préavis légal : le droit au préavis de l'article L1234-1 ne s'applique pas en cas de faute grave"
        elif m < 6:
            res = "durée fixée par la loi, la convention ou l'accord collectif, ou à défaut par les usages"
        elif m < 24:
            res = "un mois"
        else:
            res = "deux mois"
        return {"anciennete_mois": m, "preavis_minimum_legal": res, "article": "L1234-1",
                "remarque": "une convention, un accord, le contrat ou les usages plus favorables priment"}

    def calcul_indemnite_fin_cdd(self, remuneration_brute_totale) -> dict:
        r = _num(remuneration_brute_totale)
        self._see("L1243-8")
        self._see("L1243-10")
        return {"remuneration_brute_totale": r, "indemnite": round(0.10 * r, 2), "taux": "10 %",
                "article": "L1243-8", "exceptions": "voir L1243-10 (emplois saisonniers, jeunes pendant leurs vacances, refus d'un CDI équivalent…)"}
