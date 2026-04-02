"""
Application configuration via environment variables and defaults.
"""

from pydantic_settings import BaseSettings
from dotenv import load_dotenv
import os

load_dotenv()


class Settings(BaseSettings):
    # ── Ollama ──────────────────────────────────────────────
    # ── LLM Provider ─────────────────────────────────────────
    # Set to 'local' for local Ollama, or 'cloud' for remote cloud endpoint.
    LLM_PROVIDER: str = "cloud"

    # ── Local Ollama ─────────────────────────────────────────
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL")
    OLLAMA_TIMEOUT: int = 120  # seconds

    # ── Cloud Ollama ─────────────────────────────────────────
    CLOUD_OLLAMA_BASE_URL: str = "https://ollama.com"
    CLOUD_OLLAMA_MODEL: str = os.getenv("CLOUD_OLLAMA_MODEL")  # or whichever heavy cloud model you prefer
    CLOUD_OLLAMA_API_KEY: str = os.getenv("CLOUD_OLLAMA_API_KEY")  # optionally set Bearer token if required
    CLOUD_OLLAMA_TIMEOUT: int = 120  # seconds

    # ── Embeddings ──────────────────────────────────────────
    EMBEDDING_MODEL_NAME: str = os.getenv("EMBEDDING_MODEL_NAME")

    # ── RAG retrieval ───────────────────────────────────────
    RAG_TOP_K: int = 5
    RAG_CHUNK_SIZE: int = 512
    RAG_CHUNK_OVERLAP: int = 64

    # ── Tokenizer (for approximate token counting) ─────────
    TOKENIZER_ENCODING: str = os.getenv("TOKENIZER_ENCODING")

    # ── Server ──────────────────────────────────────────────
    APP_HOST: str = "0.0.0.0"
    APP_PORT: int = 8000

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
