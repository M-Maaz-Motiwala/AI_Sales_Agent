"""
Simple LLM query endpoint.
"""

from typing import Optional

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.services import llm_service

router = APIRouter(prefix="/llm", tags=["Pure LLM Query"])


# ── request / response models ──────────────────────────────


class LLMQueryRequest(BaseModel):
    query: str


class LLMMetrics(BaseModel):
    query: str
    llm_latency_s: float
    overall_latency_s: float
    prompt_tokens: int
    response_tokens: int
    total_tokens: int
    model: str


class LLMQueryResponse(BaseModel):
    response: Optional[str]
    metrics: Optional[LLMMetrics] = None
    error: Optional[str] = None


# ── endpoints ───────────────────────────────────────────────


@router.post("/query", response_model=LLMQueryResponse)
def query_pure_llm(request: LLMQueryRequest):
    """
    Generate a sales-agent response using the LLM entirely based
    on its paramaterized knowledge (NO knowledge-base context).
    """
    result = llm_service.pure_llm_query(query=request.query)
    return result


@router.post("/stream")
def stream_pure_llm(request: LLMQueryRequest):
    """
    Stream a sales-agent response back to the client as NDJSON chunks.
    The final chunk contains the performance metrics block.
    """
    return StreamingResponse(
        llm_service.pure_llm_query_stream(query=request.query),
        media_type="application/x-ndjson",
    )
