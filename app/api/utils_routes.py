"""
Utility endpoints: health check, LLM status.
"""

from fastapi import APIRouter

from app.infrastructure.llm.llm_factory import get_llm_client

router = APIRouter(prefix="/utils", tags=["Utilities"])


@router.get("/health")
def health_check():
    """Basic liveness probe."""
    return {"status": "healthy"}


@router.get("/llm-status")
def llm_status():
    """Check if the currently configured Ollama instance is reachable."""
    client = get_llm_client()
    is_available = client.health_check()
    return {
        "provider": client.__class__.__name__,
        "ollama_reachable": is_available,
        "model": client.model,
    }
