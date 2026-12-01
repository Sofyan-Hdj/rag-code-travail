"""Suivi par réponse : tokens, latence, appels d'outils, coût."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

from ragct.config import Settings


@dataclass
class LLMCall:
    purpose: str          # agent_step | final_answer | judge
    model: str
    tokens_in: int
    tokens_out: int
    latency_s: float
    stop_reason: str


@dataclass
class ToolCall:
    name: str
    arguments: dict
    latency_s: float
    ok: bool
    result_preview: str


@dataclass
class Trace:
    question: str
    llm_calls: list[LLMCall] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)
    retrieval: list[dict] = field(default_factory=list)   # une entrée par recherche effectuée
    events: list[str] = field(default_factory=list)       # journal lisible (pour l'UI / le debug)
    t_start: float = field(default_factory=time.perf_counter)
    t_end: float | None = None

    def log(self, msg: str) -> None:
        self.events.append(msg)

    def finish(self) -> None:
        self.t_end = time.perf_counter()

    @property
    def latency_s(self) -> float:
        return round((self.t_end or time.perf_counter()) - self.t_start, 3)

    @property
    def tokens_in(self) -> int:
        return sum(c.tokens_in for c in self.llm_calls if c.purpose != "judge")

    @property
    def tokens_out(self) -> int:
        return sum(c.tokens_out for c in self.llm_calls if c.purpose != "judge")

    def cost(self, s: Settings) -> dict:
        tin, tout = self.tokens_in, self.tokens_out
        return {
            "cost_usd": round(tin / 1e6 * s.price_in_per_mtok + tout / 1e6 * s.price_out_per_mtok, 6),
            "ref_api_cost_usd": round(tin / 1e6 * s.ref_price_in_per_mtok + tout / 1e6 * s.ref_price_out_per_mtok, 6),
        }

    def to_dict(self, s: Settings) -> dict:
        return {
            "latency_s": self.latency_s,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            **self.cost(s),
            "n_llm_calls": len([c for c in self.llm_calls if c.purpose != "judge"]),
            "llm_calls": [asdict(c) for c in self.llm_calls],
            "tool_calls": [asdict(t) for t in self.tool_calls],
            "retrieval": self.retrieval,
            "events": self.events,
        }
