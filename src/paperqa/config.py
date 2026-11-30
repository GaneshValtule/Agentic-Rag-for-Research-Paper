from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    arxiv_query: str = (
        '(abs:"fine-tuning" OR abs:"instruction tuning" OR abs:"LoRA") '
        'AND (abs:"language model" OR abs:"LLM") AND cat:cs.CL'
    )
    max_papers: int = 400
    data_dir: Path = Path("data")

    postgres_dsn: str = "postgresql://paperqa:paperqa@localhost:5432/paperqa"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "chunks"
    grobid_url: str = "http://localhost:8070"

    dense_model: str = "BAAI/bge-small-en-v1.5"
    # BGE models retrieve better when short queries carry this instruction; fastembed does not add it.
    dense_query_prefix: str = "Represent this sentence for searching relevant passages: "
    sparse_model: str = "Qdrant/bm25"
    rerank_model: str = "BAAI/bge-reranker-base"

    # Chunking (tokens, cl100k_base)
    chunk_min_tokens: int = 300
    chunk_max_tokens: int = 500

    # Open models served by Ollama
    ollama_url: str = "http://localhost:11434"
    small_model: str = "gemma4:latest"
    strong_model: str = "gemma4:latest"
    ollama_num_ctx: int = 12288
    ollama_think: bool = False  # let reasoning models think (slower); off for routing/grading speed
    llm_timeout_s: float = 300.0
    # Extra attempts after a timeout, dropped connection or 429/5xx (0 where a request deadline
    # leaves no room to retry, e.g. the Lambda deployment).
    llm_retries: int = 2
    # Self-hosted cost = machine time used x hourly instance price (0 = not tracked)
    compute_cost_per_hour: float = 0.0

    # Web fallback (self-hosted SearxNG metasearch, JSON API)
    searxng_url: str = "http://localhost:8080"
    web_max_results: int = 5
    # Answer cache: identical questions within this window reuse the stored answer
    answer_cache_ttl_hours: float = 168.0

    @property
    def pdf_dir(self) -> Path:
        return self.data_dir / "pdfs"

    @property
    def tei_dir(self) -> Path:
        return self.data_dir / "tei"

    @property
    def model_cache_dir(self) -> Path:
        return self.data_dir / "models"


@lru_cache
def get_settings() -> Settings:
    return Settings()
