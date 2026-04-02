"""
RAG query service.
Uses LangChain FAISS retriever for chunk retrieval, then builds
the prompt manually and calls the LLM directly — no chain abstractions.
"""

import time
from typing import Optional

from app.core.config import settings
from app.core.logger import get_logger
from app.infrastructure.llm.llm_factory import get_llm_client
from app.infrastructure.vectorstore.vector_store import get_vector_store
from app.infrastructure.tokenizer.token_counter import (
    count_tokens,
    count_tokens_for_messages,
)
from app.services.prompts import SALES_AGENT_SYSTEM_PROMPT

logger = get_logger(__name__)


def rag_query(query: str, top_k: Optional[int] = None) -> dict:
    """
    1. Retrieve top-k chunks from the FAISS vector store
    2. Build prompt manually with retrieved context
    3. Call LLM directly via OllamaClient
    4. Return response + benchmarking metrics
    """
    overall_start = time.perf_counter()

    vs = get_vector_store()
    if not vs.is_ready:
        return {
            "error": "Vector store is empty. Load a knowledge base first via /kb/overwrite or /kb/append.",
            "response": None,
        }

    # ── 1. Retrieve ─────────────────────────────────────────
    retrieval_start = time.perf_counter()
    k = top_k or settings.RAG_TOP_K
    retrieved_docs = vs.search(query, top_k=k)
    retrieval_latency = round(time.perf_counter() - retrieval_start, 3)

    # Build context from retrieved chunks
    chunk_texts = [doc.page_content for doc in retrieved_docs]
    context = "\n\n---\n\n".join(chunk_texts)

    # ── 2. Build prompt ─────────────────────────────────────
    user_prompt = _build_user_prompt(query, context)

    # ── 3. Token counting (pre-call) ────────────────────────
    prompt_tokens = count_tokens_for_messages(
        SALES_AGENT_SYSTEM_PROMPT, user_prompt
    )

    # ── 4. Call LLM ─────────────────────────────────────────
    llm = get_llm_client()
    llm_result = llm.generate(
        prompt=user_prompt,
        system_prompt=SALES_AGENT_SYSTEM_PROMPT,
    )

    response_tokens = count_tokens(llm_result["response"])
    overall_latency = round(time.perf_counter() - overall_start, 3)

    # ── 5. Log metrics ──────────────────────────────────────
    metrics = {
        "query": query,
        "retrieved_chunks": len(chunk_texts),
        "retrieval_latency_s": retrieval_latency,
        "llm_latency_s": llm_result["latency_s"],
        "overall_latency_s": overall_latency,
        "prompt_tokens": prompt_tokens,
        "response_tokens": response_tokens,
        "total_tokens": prompt_tokens + response_tokens,
        "model": llm_result["model"],
    }

    logger.info(
        "RAG query completed",
        extra={"extra_data": metrics},
    )

    return {
        "response": llm_result["response"],
        "retrieved_chunks": chunk_texts,
        "metrics": metrics,
    }


def _build_user_prompt(query: str, context: str) -> str:
    return f"""## Retrieved Context

{context}

## Customer Question

{query}

## Instructions

Answer the customer's question using ONLY the context above. Be helpful, persuasive, and accurate. If the context does not contain enough information, honestly state that."""
