"""
RAG query endpoint.
"""

from typing import List, Optional

from fastapi import APIRouter
from pydantic import BaseModel

from app.services import rag_service

router = APIRouter(prefix="/rag", tags=["RAG Query"])


# ── request / response models ──────────────────────────────


class RAGQueryRequest(BaseModel):
    query: str
    top_k: Optional[int] = None


class RAGMetrics(BaseModel):
    query: str
    retrieved_chunks: int
    retrieval_latency_s: float
    llm_latency_s: float
    overall_latency_s: float
    prompt_tokens: int
    response_tokens: int
    total_tokens: int
    model: str


class RAGQueryResponse(BaseModel):
    response: Optional[str]
    retrieved_chunks: Optional[List[str]] = None
    metrics: Optional[RAGMetrics] = None
    error: Optional[str] = None


# ── endpoint ────────────────────────────────────────────────


@router.post("/query", response_model=RAGQueryResponse)
def query_rag(request: RAGQueryRequest):
    """
    Retrieve relevant chunks from the vector store and generate
    a sales-agent response using the LLM.
    """
    result = rag_service.rag_query(
        query=request.query,
        top_k=request.top_k,
    )
    return result
