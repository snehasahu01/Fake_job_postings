"""Centralized application configuration loaded from .env files."""

from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent
ROOT_ENV = BACKEND_DIR.parent / ".env"
LOCAL_ENV = BACKEND_DIR / ".env"


class Settings(BaseSettings):
    """Settings for free-tier LLMs, search providers, RAG, and security limits."""

    model_config = SettingsConfigDict(
        env_file=[str(ROOT_ENV), str(LOCAL_ENV)],
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Directories & Storage
    data_dir: Path = BACKEND_DIR / "data"
    uploads_dir: Path = BACKEND_DIR / "data" / "uploads"
    chroma_dir: Path = BACKEND_DIR / "data" / "chroma_db"
    sqlite_path: Path = BACKEND_DIR / "data" / "app.db"
    chroma_collection: str = "perplexity_docs_rag"

    # LLM Keys (supports GROQ_API_KEY or a gsk_ key stored in OPENAI_API_KEY)
    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")

    # Model IDs
    fast_model: str = Field(default="openai/gpt-oss-20b", alias="FAST_MODEL")
    deep_model: str = Field(default="openai/gpt-oss-120b", alias="DEEP_MODEL")
    gemini_model: str = Field(default="gemini-2.5-flash", alias="GEMINI_MODEL")
    groq_base_url: str = "https://api.groq.com/openai/v1"
    llm_temperature: float = 0.2

    # Web Search
    tavily_api_key: str = Field(default="", alias="TAVILY_API_KEY")
    max_web_sources: int = Field(default=6, alias="MAX_WEB_SOURCES")

    # Embeddings & Chunking
    embedding_model: str = Field(
        default="BAAI/bge-small-en-v1.5",
        alias="EMBEDDING_MODEL",
    )
    chunk_size: int = Field(default=800, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=120, alias="CHUNK_OVERLAP")
    max_context_chunks: int = Field(default=8, alias="MAX_CONTEXT_CHUNKS")

    # Security & Limits
    max_upload_mb: int = Field(default=10, alias="MAX_UPLOAD_MB")
    rate_limit_per_minute: int = Field(default=20, alias="RATE_LIMIT_PER_MINUTE")
    cors_origins: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173",
        alias="CORS_ORIGINS",
    )

    @property
    def resolved_groq_key(self) -> str:
        """Return Groq API key from GROQ_API_KEY or gsk_-prefixed OPENAI_API_KEY."""
        if self.groq_api_key:
            return self.groq_api_key.strip()
        if self.openai_api_key.strip().startswith("gsk_"):
            return self.openai_api_key.strip()
        return ""

    @property
    def cors_origin_list(self) -> list[str]:
        """Parse comma-separated CORS origins."""
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def sqlite_url(self) -> str:
        """Async SQLAlchemy SQLite connection URL."""
        return f"sqlite+aiosqlite:///{self.sqlite_path.as_posix()}"

    def ensure_dirs(self) -> None:
        """Ensure runtime storage directories exist."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()
