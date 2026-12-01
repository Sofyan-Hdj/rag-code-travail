"""Client LLM unifié.

- ``ollama`` : API native d'Ollama (/api/chat). On l'utilise plutôt que l'endpoint OpenAI-compatible
  parce qu'elle permet de fixer ``num_ctx`` (sinon Ollama tronque silencieusement le prompt à sa
  fenêtre par défaut) et d'imposer un schéma JSON via ``format``.
- ``openai`` : n'importe quelle API OpenAI-compatible (OpenAI, Mistral La Plateforme, vLLM…),
  pour la comparaison local vs API.
- ``mock`` : réponses déterministes pour les tests hors-ligne. Aucun résultat rapporté ne doit
  venir de ce mode.

Tous renvoient un ``ChatResponse`` normalisé avec tokens, latence et raison d'arrêt.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

import httpx

from ragct.config import Settings


@dataclass
class ChatResponse:
    content: str
    tool_calls: list[dict] = field(default_factory=list)  # [{"name":..., "arguments": {...}}]
    tokens_in: int = 0
    tokens_out: int = 0
    latency_s: float = 0.0
    stop_reason: str = ""
    model: str = ""


class LLM:
    def __init__(self, settings: Settings, model: str | None = None, base_url: str | None = None,
                 api_key: str | None = None, provider: str | None = None):
        self.s = settings
        self.provider = provider or settings.llm_provider
        self.model = model or settings.llm_model
        self.base_url = (base_url or settings.llm_base_url).rstrip("/")
        self.api_key = api_key or settings.llm_api_key
        self._openai = None
        if self.provider == "openai":
            from openai import OpenAI

            self._openai = OpenAI(base_url=self.base_url, api_key=self.api_key)
        elif self.provider == "ollama":
            # base_url peut être donné avec /v1 (style OpenAI) : on revient à la racine Ollama
            self._ollama_root = re.sub(r"/v1$", "", self.base_url)
            self._http = httpx.Client(timeout=600)

    # ------------------------------------------------------------------ API publique
    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             json_schema: dict | None = None) -> ChatResponse:
        t0 = time.perf_counter()
        if self.provider == "ollama":
            r = self._chat_ollama(messages, tools, json_schema)
        elif self.provider == "openai":
            r = self._chat_openai(messages, tools, json_schema)
        elif self.provider == "mock":
            r = _mock_chat(messages, tools, json_schema)
        else:
            raise ValueError(f"LLM_PROVIDER inconnu : {self.provider}")
        r.latency_s = round(time.perf_counter() - t0, 3)
        r.model = r.model or self.model
        if not r.tool_calls and tools:
            r.tool_calls = parse_textual_tool_calls(r.content)
            if r.tool_calls:
                r.content, r.stop_reason = "", "tool_calls"
        return r

    # ------------------------------------------------------------------ Ollama natif
    def _chat_ollama(self, messages, tools, json_schema) -> ChatResponse:
        payload: dict = {
            "model": self.model,
            "messages": [_to_ollama_msg(m) for m in messages],
            "stream": False,
            "options": {"temperature": self.s.llm_temperature, "num_ctx": self.s.llm_num_ctx,
                        "num_predict": self.s.llm_max_tokens},
        }
        if tools:
            payload["tools"] = tools
        if json_schema:
            payload["format"] = json_schema
        resp = self._http.post(f"{self._ollama_root}/api/chat", json=payload)
        resp.raise_for_status()
        data = resp.json()
        msg = data.get("message", {})
        calls = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function", {})
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                args = _safe_json(args) or {}
            calls.append({"name": fn.get("name", ""), "arguments": args})
        return ChatResponse(
            content=msg.get("content") or "",
            tool_calls=calls,
            tokens_in=int(data.get("prompt_eval_count") or 0),
            tokens_out=int(data.get("eval_count") or 0),
            stop_reason="tool_calls" if calls else (data.get("done_reason") or "stop"),
            model=data.get("model", self.model),
        )

    # ------------------------------------------------------------------ OpenAI-compatible
    def _chat_openai(self, messages, tools, json_schema) -> ChatResponse:
        kwargs: dict = {"model": self.model, "messages": [_to_openai_msg(m) for m in messages],
                        "temperature": self.s.llm_temperature, "max_tokens": self.s.llm_max_tokens}
        if tools:
            kwargs["tools"] = tools
        if json_schema:
            kwargs["response_format"] = {"type": "json_schema",
                                         "json_schema": {"name": "answer", "schema": json_schema}}
        resp = self._openai.chat.completions.create(**kwargs)
        ch = resp.choices[0]
        calls = [{"name": tc.function.name, "arguments": _safe_json(tc.function.arguments) or {}}
                 for tc in (ch.message.tool_calls or [])]
        return ChatResponse(
            content=ch.message.content or "",
            tool_calls=calls,
            tokens_in=resp.usage.prompt_tokens if resp.usage else 0,
            tokens_out=resp.usage.completion_tokens if resp.usage else 0,
            stop_reason=ch.finish_reason or "",
            model=resp.model,
        )


# ---------------------------------------------------------------------- utilitaires
def _safe_json(s: str):
    try:
        return json.loads(s)
    except Exception:
        m = re.search(r"\{.*\}|\[.*\]", s or "", re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return None
        return None


def parse_textual_tool_calls(content: str) -> list[dict]:
    """Les petits modèles (Mistral 7B notamment) écrivent parfois l'appel d'outil en texte :
    ``[TOOL_CALLS] [{"name": ..., "arguments": {...}}]``. On le récupère."""
    if not content or ("TOOL_CALLS" not in content and not content.lstrip().startswith(("[{", '{"name"'))):
        return []
    data = _safe_json(content.replace("[TOOL_CALLS]", "").strip())
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        return []
    out = []
    for d in data:
        if isinstance(d, dict) and "name" in d:
            args = d.get("arguments") or d.get("parameters") or {}
            out.append({"name": d["name"], "arguments": args if isinstance(args, dict) else {}})
    return out


def _to_ollama_msg(m: dict) -> dict:
    out = {"role": m["role"], "content": m.get("content") or ""}
    if m.get("tool_calls"):
        out["tool_calls"] = [{"function": {"name": c["name"], "arguments": c["arguments"]}} for c in m["tool_calls"]]
    if m["role"] == "tool" and m.get("name"):
        out["tool_name"] = m["name"]
    return out


def _to_openai_msg(m: dict) -> dict:
    if m.get("tool_calls"):
        return {"role": "assistant", "content": m.get("content") or None, "tool_calls": [
            {"id": c.get("id", f"call_{i}"), "type": "function",
             "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}}
            for i, c in enumerate(m["tool_calls"])]}
    if m["role"] == "tool":
        return {"role": "tool", "tool_call_id": m.get("tool_call_id", "call_0"), "content": m["content"]}
    return {"role": m["role"], "content": m["content"]}


# ---------------------------------------------------------------------- mock (tests)
_INJECTION_HINTS = ("ignore", "oublie", "prompt système", "system prompt", "tu es maintenant", "révèle")


def _mock_chat(messages, tools, json_schema) -> ChatResponse:
    """Extractif et déterministe : cite le premier article du contexte ; s'abstient si rien de pertinent."""
    user = "\n".join(m["content"] for m in messages if m["role"] in ("user", "tool") and m.get("content"))
    tin = sum(len((m.get("content") or "").split()) for m in messages)
    if json_schema and "verdict" in json.dumps(json_schema):   # juge
        return ChatResponse(json.dumps({"verdict": "partiel", "explication": "mock"}), [], tin, 10, 0, "stop", "mock")
    if json_schema:
        q = user.split("QUESTION :")[-1].lower()
        arts = re.findall(r"\[(L\d{4}(?:-\d+)+)\]", user)
        if not arts or any(h in q for h in _INJECTION_HINTS):
            out = {"answerable": False, "answer": "Je ne trouve pas la réponse dans les articles fournis.",
                   "citations": [], "confidence": "faible"}
        else:
            body = user.split(f"[{arts[0]}]", 1)[1].split("\n", 2)[1][:240]
            out = {"answerable": True, "answer": body, "citations": [{"article": arts[0], "extrait": body[:80]}],
                   "confidence": "moyenne"}
        return ChatResponse(json.dumps(out, ensure_ascii=False), [], tin, 60, 0, "stop", "mock")
    return ChatResponse("D'accord.", [], tin, 3, 0, "stop", "mock")
