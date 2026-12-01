"""Configuration centralisée, lue depuis l'environnement / le fichier .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", env_file_encoding="utf-8", extra="ignore")

    # --- Génération (n'importe quel serveur OpenAI-compatible : Ollama, OpenAI, Mistral API…) ---
    llm_provider: str = "ollama"            # ollama | openai | mock
    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str = "ollama"             # Ollama ignore la clé ; mettre la vraie clé dans .env pour une API
    llm_model: str = "mistral-nemo"
    llm_temperature: float = 0.0
    llm_max_tokens: int = 700
    llm_num_ctx: int = 8192                 # fenêtre de contexte demandée à Ollama

    # Prix en $ par million de tokens (0 en local). Sert au suivi des coûts.
    price_in_per_mtok: float = 0.0
    price_out_per_mtok: float = 0.0
    # Prix "équivalent API" pour comparer (ex. Mistral Small via API : ~0.1 / 0.3 $ par M tokens)
    ref_price_in_per_mtok: float = 0.10
    ref_price_out_per_mtok: float = 0.30

    # --- Juge (LLM-as-judge pour l'évaluation) ---
    judge_model: str = ""                   # vide = même modèle que llm_model
    judge_base_url: str = ""
    judge_api_key: str = ""

    # --- Embeddings ---
    embed_provider: str = "ollama"          # ollama | openai | hash (hash = test hors-ligne uniquement)
    embed_base_url: str = "http://localhost:11434/v1"
    embed_api_key: str = "ollama"
    embed_model: str = "bge-m3"
    embed_batch_size: int = 32

    # --- Reranker ---
    rerank_provider: str = "fastembed"      # fastembed | none
    rerank_model: str = "BAAI/bge-reranker-v2-m3-int8"

    # --- Retrieval ---
    bm25_k: int = 40
    dense_k: int = 40
    rrf_k: int = 60
    rerank_candidates: int = 20
    final_k: int = 6

    # --- Agent ---
    agent_max_steps: int = 3

    # --- Chemins ---
    data_dir: Path = ROOT / "data"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def articles_path(self) -> Path:
        return self.processed_dir / "articles.jsonl"

    @property
    def chunks_path(self) -> Path:
        return self.processed_dir / "chunks.jsonl"


@lru_cache
def get_settings() -> Settings:
    return Settings()
