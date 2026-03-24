from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    groq_model: str = Field(default="llama-3.3-70b-versatile", alias="GROQ_MODEL")
    grade_model: str = Field(default="llama-3.1-8b-instant", alias="GRADE_MODEL")

    output_dir: str = Field(default="outputs", alias="OUTPUT_DIR")
    retrieval_chunk_size: int = Field(default=700, alias="RETRIEVAL_CHUNK_SIZE")
    retrieval_overlap: int = Field(default=120, alias="RETRIEVAL_OVERLAP")
    retrieval_weak_threshold: float = Field(default=0.35, alias="RETRIEVAL_WEAK_THRESHOLD")
    retrieval_backend: str = Field(default="hybrid", alias="RETRIEVAL_BACKEND")
    retrieval_embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        alias="RETRIEVAL_EMBEDDING_MODEL",
    )
    retrieval_reranker_model: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        alias="RETRIEVAL_RERANKER_MODEL",
    )
    retrieval_candidate_pool: int = Field(default=20, alias="RETRIEVAL_CANDIDATE_POOL")

    web_search_mode: str = Field(default="domain_once", alias="WEB_SEARCH_MODE")
    web_search_top_k: int = Field(default=3, alias="WEB_SEARCH_TOP_K")
    web_search_timeout_seconds: int = Field(default=12, alias="WEB_SEARCH_TIMEOUT_SECONDS")

    max_query_retries: int = Field(default=2, alias="MAX_QUERY_RETRIES")
    target_similarity_score: int = Field(default=80, alias="TARGET_SIMILARITY_SCORE")

    @property
    def output_path(self) -> Path:
        path = Path(self.output_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def vector_db_path(self) -> Path:
        path = self.output_path / "vector_db"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def bm25_path(self) -> Path:
        path = self.output_path / "bm25"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def upload_path(self) -> Path:
        path = self.output_path / "uploads"
        path.mkdir(parents=True, exist_ok=True)
        return path


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
