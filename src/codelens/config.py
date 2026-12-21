"""Application settings, loaded from environment variables and an optional ``.env`` file.

Secrets live only in the environment; nothing here is ever written to disk or logged.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="CODELENS_",
        extra="ignore",
    )

    data_dir: Path = Path("data")
    log_level: str = "INFO"

    # Ingestion safety limits (repositories are untrusted input).
    max_file_bytes: int = 1_000_000
    max_total_bytes: int = 50_000_000
    max_files: int = 20_000

    # Embeddings. device=None lets sentence-transformers pick (MPS on Apple Silicon, else CPU).
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_batch_size: int = 32
    embedding_device: str | None = None

    # Baseline chunking parameters (sized so fixed chunks fit bge-small's 512-token window).
    file_chunk_max_chars: int = 8000
    fixed_chunk_max_chars: int = 1500
    fixed_chunk_overlap_chars: int = 200
    ast_chunk_max_chars: int = 1500

    # Generation. The API key is read from GEMINI_API_KEY (env or .env) and never logged.
    gemini_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("GEMINI_API_KEY", "CODELENS_GEMINI_API_KEY")
    )
    llm_model: str = "gemini-3.5-flash"
    llm_temperature: float = 0.0
    retrieval_top_k: int = 8
    context_token_budget: int = 6000  # estimated tokens of retrieved code sent to the LLM

    @property
    def repos_dir(self) -> Path:
        """Where cloned repositories are stored."""
        return self.data_dir / "repos"

    @property
    def qdrant_path(self) -> Path:
        """Local (embedded) Qdrant storage."""
        return self.data_dir / "qdrant"

    @property
    def embedding_cache_path(self) -> Path:
        return self.data_dir / "cache" / "embeddings.sqlite"


@lru_cache
def get_settings() -> Settings:
    return Settings()
