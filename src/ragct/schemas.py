"""Sortie structurée de l'assistant, validée par Pydantic (et imposée au modèle par schéma JSON)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from ragct.corpus import normalize_article_num


class Citation(BaseModel):
    article: str = Field(description="Numéro d'article cité, ex. L1234-9")
    extrait: str = Field(default="", description="Courte phrase de l'article qui justifie la réponse")

    @field_validator("article")
    @classmethod
    def _norm(cls, v: str) -> str:
        return normalize_article_num(v)

    @field_validator("extrait", mode="before")
    @classmethod
    def _short(cls, v) -> str:
        # Les petits modèles recopient souvent tout l'article : on tronque au lieu d'échouer.
        return str(v or "")[:400]


class AnswerOut(BaseModel):
    answerable: bool = Field(description="false si les articles fournis ne permettent pas de répondre")
    answer: str = Field(description="Réponse en français, 1 à 5 phrases")
    citations: list[Citation] = Field(default_factory=list)
    confidence: Literal["haute", "moyenne", "faible"] = "moyenne"

    @field_validator("answer", mode="before")
    @classmethod
    def _cap_answer(cls, v) -> str:
        return str(v or "")[:2000]

    @field_validator("citations", mode="before")
    @classmethod
    def _cap_citations(cls, v):
        if isinstance(v, list):
            # tolère ["L1234-1", ...] au lieu de [{"article": ..., "extrait": ...}]
            v = [{"article": c, "extrait": ""} if isinstance(c, str) else c for c in v]
            return v[:6]
        return v

    @field_validator("confidence", mode="before")
    @classmethod
    def _conf(cls, v) -> str:
        v = str(v or "").lower().strip()
        return v if v in ("haute", "moyenne", "faible") else "moyenne"

    @model_validator(mode="after")
    def _citations_if_answerable(self):
        if self.answerable and not self.citations:
            raise ValueError("une réponse (answerable=true) doit citer au moins un article")
        return self


def answer_json_schema() -> dict:
    """Schéma simplifié (sans $defs) pour le paramètre ``format`` d'Ollama / response_format."""
    return {
        "type": "object",
        "properties": {
            "answerable": {"type": "boolean"},
            "answer": {"type": "string"},
            "citations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"article": {"type": "string"}, "extrait": {"type": "string"}},
                    "required": ["article", "extrait"],
                },
            },
            "confidence": {"type": "string", "enum": ["haute", "moyenne", "faible"]},
        },
        "required": ["answerable", "answer", "citations", "confidence"],
    }


ABSTENTION = ("Je ne trouve pas la réponse dans les articles du Code du travail dont je dispose "
              "(Livre II, Titres I à IV : formation, exécution et rupture du contrat de travail, CDD).")
