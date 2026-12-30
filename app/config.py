from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    anthropic_api_key: str = ""
    llm_model: str = "claude-sonnet-5-5"
    llm_max_tokens: int = 800

    embedding_backend: str = "default"  # "default" | "hash"
    chroma_dir: str = "./data/chroma"
    upload_dir: str = "./data/uploads"
    collection_name: str = "enterprise_docs"

    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 4
    min_score: float = 0.15

    api_key: str = ""  # optional service key (X-API-Key header)
    max_upload_mb: int = 25


@lru_cache
def get_settings() -> Settings:
    return Settings()
