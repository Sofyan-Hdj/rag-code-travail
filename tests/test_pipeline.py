"""Tests hors-ligne : corpus, chunking, schémas, et boucle d'agent contre un faux serveur Ollama.

    uv run pytest -q
"""

from __future__ import annotations

import json
import shutil
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from ragct.config import ROOT, Settings
from ragct.corpus import chunk_article, normalize_article_num, read_jsonl
from ragct.llm import parse_textual_tool_calls
from ragct.schemas import AnswerOut

PROCESSED = ROOT / "data" / "processed"


def test_golden_gold_docs_exist_in_corpus():
    ids = {a["doc_id"] for a in read_jsonl(PROCESSED / "articles.jsonl")}
    golden = read_jsonl(ROOT / "eval" / "golden.jsonl")
    assert len(golden) >= 40
    assert len({q["id"] for q in golden}) == len(golden)
    missing = [(q["id"], d) for q in golden for d in q["gold_docs"] if d not in ids]
    assert not missing, missing
    assert sum(1 for q in golden if not q["gold_docs"]) >= 5  # questions sans réponse


def test_corpus_size_and_chunks():
    arts = read_jsonl(PROCESSED / "articles.jsonl")
    chunks = read_jsonl(PROCESSED / "chunks.jsonl")
    assert 400 <= len(arts) <= 550
    assert all(c["text"].startswith("Code du travail, article") for c in chunks)
    assert max(len(c["body"].split()) for c in chunks) <= 320


def test_long_article_is_split_with_header():
    from ragct.corpus import Article

    paras = [("mot " * 120).strip() for _ in range(5)]
    art = Article("L9999-1", "X", "X", ["Livre II", "Titre III : Test"], "Titre III : Test", "", paras,
                  "\n".join(paras), None, "2020-01-01", None)
    chunks = chunk_article(art, max_words=300)
    assert len(chunks) >= 2 and all("L9999-1" in c.text for c in chunks)


def test_normalize_article_num():
    assert normalize_article_num("article L. 1234-9") == "L1234-9"
    assert normalize_article_num("l1243-13-1") == "L1243-13-1"


def test_schema_requires_citation_when_answerable():
    with pytest.raises(Exception):
        AnswerOut.model_validate({"answerable": True, "answer": "x", "citations": [], "confidence": "haute"})
    ok = AnswerOut.model_validate({"answerable": True, "answer": "x", "confidence": "haute",
                                   "citations": [{"article": "L. 1234-1", "extrait": "y"}]})
    assert ok.citations[0].article == "L1234-1"


def test_textual_tool_call_fallback():
    calls = parse_textual_tool_calls('[TOOL_CALLS] [{"name": "lire_article", "arguments": {"numero": "L1234-9"}}]')
    assert calls == [{"name": "lire_article", "arguments": {"numero": "L1234-9"}}]


# ---------------------------------------------------------------------- faux serveur Ollama
class _FakeOllama(BaseHTTPRequestHandler):
    calls: list = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _FakeOllama.calls.append(body)
        if body.get("tools") and not any(m["role"] == "tool" for m in body["messages"]):
            msg = {"role": "assistant", "content": "",
                   "tool_calls": [{"function": {"name": "calcul_preavis_licenciement",
                                                "arguments": {"anciennete_mois": 18}}}]}
        elif body.get("tools"):
            msg = {"role": "assistant", "content": "J'ai ce qu'il faut."}
        else:
            msg = {"role": "assistant", "content": json.dumps({
                "answerable": True, "answer": "Un mois de préavis.", "confidence": "haute",
                "citations": [{"article": "L1234-1", "extrait": "préavis d'un mois"},
                              {"article": "L9999-9", "extrait": "inventé"}]})}
        out = json.dumps({"model": body["model"], "message": msg, "done": True, "done_reason": "stop",
                          "prompt_eval_count": 1000, "eval_count": 50}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


@pytest.fixture(scope="module")
def offline_env(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    shutil.copytree(PROCESSED, d / "processed")
    srv = HTTPServer(("127.0.0.1", 0), _FakeOllama)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    s = Settings(data_dir=d, embed_provider="hash", rerank_provider="none", llm_provider="ollama",
                 llm_base_url=f"http://127.0.0.1:{srv.server_port}/v1", _env_file=None)
    from ragct.embeddings import Embedder
    from ragct.index import build_index

    build_index(s, Embedder(s))
    yield s
    srv.shutdown()


def test_agent_loop_with_tool_and_citation_filter(offline_env):
    from ragct.agent import Assistant
    from ragct.index import Retriever

    r = Retriever(offline_env)
    res = Assistant(offline_env, r).answer("Préavis de licenciement avec 18 mois d'ancienneté ?", mode="agent")
    r.close()
    assert res.answerable and res.cited_sources == ["L1234-1"]          # L9999-9 retiré
    assert any("L9999-9" in w for w in res.warnings)
    t = res.trace.to_dict(offline_env)
    assert [c["name"] for c in t["tool_calls"]] == ["calcul_preavis_licenciement"]
    assert t["tokens_in"] == 3000 and t["n_llm_calls"] == 3
    # num_ctx bien transmis à Ollama, et schéma JSON imposé pour la réponse finale
    assert _FakeOllama.calls[0]["options"]["num_ctx"] == offline_env.llm_num_ctx
    assert "format" in _FakeOllama.calls[-1]
    # le message d'outil renvoyé au modèle contient le résultat
    assert any(m["role"] == "tool" and "un mois" in m["content"] for m in _FakeOllama.calls[1]["messages"])


def test_metadata_filters(offline_env):
    from ragct.index import Retriever

    r = Retriever(offline_env)
    res = r.search("rupture du contrat", mode="hybrid", titre="Titre IV", since="2017")
    r.close()
    assert res.hits and all("Titre IV" in h.chunk["titre"] and h.chunk["in_force_since"] >= "2017" for h in res.hits)


def test_tolerant_schema_and_citation_grounding(offline_env):
    from ragct.agent import Assistant
    from ragct.index import Retriever

    out = AnswerOut.model_validate({"answerable": True, "answer": "x", "confidence": "HAUTE",
                                    "citations": ["L1221-19", {"article": "L1221-21", "extrait": "y" * 900}]})
    assert out.confidence == "haute" and len(out.citations[1].extrait) == 400

    r = Retriever(offline_env)
    a = Assistant(offline_env, r)
    warnings: list[str] = []
    c = a._ground_citation({"article": "L1221-19", "extrait": "La durée de la période d'essai, renouvellement compris, ne peut pas dépasser"},
                           ["L1221-19", "L1221-21"], warnings)
    r.close()
    assert c["article"] == "L1221-21" and "corrigée" in warnings[0]
