
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application settings
    app_name: str = "SmartLLM Gateway"
    app_version: str = "0.1.0"
    app_description: str = (
        "A cost-aware LLM gateway with semantic caching "
        "and intelligent routing."
    )
    debug: bool = False
    api_prefix: str = "/api/v1"
    log_level: str = "INFO"
    openai_api_key: SecretStr | None = None

    # Embedding settings
    embedding_model_name: str = "BAAI/bge-large-en-v1.5"
    embedding_dimension: int = 1024

    # Semantic cache settings
    cache_similarity_threshold: float = 0.90
    qdrant_storage_path: Path = Path("./data/qdrant")
    qdrant_collection_name: str = "semantic_cache"

    # Telemetry settings
    telemetry_database_path: Path = Path("./data/telemetry.db")


settings = Settings()
