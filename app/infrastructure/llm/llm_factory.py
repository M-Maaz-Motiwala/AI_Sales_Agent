"""
Centralized factory for dispensing the configured LLM client.
"""

from typing import Union

from app.core.config import settings
from app.core.logger import get_logger
from app.infrastructure.llm.ollama_client import OllamaClient, get_ollama_client
from app.infrastructure.llm.ollama_cloud_client import CloudOllamaClient, get_cloud_ollama_client

logger = get_logger(__name__)

# Using a Union to type hint the interchangeable clients
AnyLLMClient = Union[OllamaClient, CloudOllamaClient]


def get_llm_client() -> AnyLLMClient:
    """Return the currently configured LLM client based on settings."""
    provider = settings.LLM_PROVIDER.lower().strip()
    
    if provider == "cloud":
        return get_cloud_ollama_client()
    elif provider == "local":
        return get_ollama_client()
    else:
        logger.warning(f"Unknown LLM_PROVIDER '{provider}'. Falling back to 'local'.")
        return get_ollama_client()
