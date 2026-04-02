"""
RAG-less query endpoint and token count endpoint.
"""

from typing import Optional

from fastapi import APIRouter
from pydantic import BaseModel

from app.services import ragless_service

router = APIRouter(prefix="/ragless", tags=["RAG-less Query"])


# ── request / response models ──────────────────────────────


class RAGlessQueryRequest(BaseModel):
    query: str


class RAGlessMetrics(BaseModel):
    query: str
    context_length_chars: int
    llm_latency_s: float
    overall_latency_s: float
    prompt_tokens: int
    response_tokens: int
    total_tokens: int
    model: str


class RAGlessQueryResponse(BaseModel):
    response: Optional[str]
    metrics: Optional[RAGlessMetrics] = None
    error: Optional[str] = None


class TokenCountResponse(BaseModel):
    global_context_token_count: int
    global_context_char_count: int
    document_count: int


# ── endpoints ───────────────────────────────────────────────


@router.post("/query", response_model=RAGlessQueryResponse)
def query_ragless(request: RAGlessQueryRequest):
    """
    Inject the full knowledge-base context and generate
    a sales-agent response using the LLM.
    """
    result = ragless_service.ragless_query(query=request.query)
    return result


@router.get("/token-count", response_model=TokenCountResponse)
def get_token_count():
    """
    Return the token count of the current GLOBAL_CONTEXT.
    Useful for understanding context-window utilization.
    """
    return ragless_service.get_global_context_token_count()
