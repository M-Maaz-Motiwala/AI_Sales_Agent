"""
RAG-less query service.
Injects the FULL GLOBAL_CONTEXT into the prompt.
No retrieval, no framework usage — pure prompt engineering + LLM call.
"""

import time

from app.core.logger import get_logger
from app.infrastructure.llm.llm_factory import get_llm_client
from app.infrastructure.kb_store import get_kb_store
from app.infrastructure.tokenizer.token_counter import (
    count_tokens,
    count_tokens_for_messages,
)
from app.services.prompts import SALES_AGENT_SYSTEM_PROMPT

logger = get_logger(__name__)


def ragless_query(query: str) -> dict:
    """
    1. Inject FULL GLOBAL_CONTEXT into prompt
    2. Build prompt manually
    3. Call LLM
    4. Return response + benchmarking metrics
    """
    overall_start = time.perf_counter()

    kb = get_kb_store()
    global_context = kb.global_context

    if not global_context:
        return {
            "error": "Knowledge base is empty. Load documents first via /kb/overwrite or /kb/append.",
            "response": None,
        }

    # ── 1. Build prompt ─────────────────────────────────────
    user_prompt = _build_user_prompt(query, global_context)

    # ── 2. Token counting (pre-call) ────────────────────────
    prompt_tokens = count_tokens_for_messages(
        SALES_AGENT_SYSTEM_PROMPT, user_prompt
    )

    # ── 3. Call LLM ─────────────────────────────────────────
    llm = get_llm_client()
    llm_result = llm.generate(
        prompt=user_prompt,
        system_prompt=SALES_AGENT_SYSTEM_PROMPT,
    )

    response_tokens = count_tokens(llm_result["response"])
    overall_latency = round(time.perf_counter() - overall_start, 3)

    # ── 4. Log metrics ──────────────────────────────────────
    metrics = {
        "query": query,
        "context_length_chars": len(global_context),
        "llm_latency_s": llm_result["latency_s"],
        "overall_latency_s": overall_latency,
        "prompt_tokens": prompt_tokens,
        "response_tokens": response_tokens,
        "total_tokens": prompt_tokens + response_tokens,
        "model": llm_result["model"],
    }

    logger.info(
        "RAG-less query completed",
        extra={"extra_data": metrics},
    )

    return {
        "response": llm_result["response"],
        "metrics": metrics,
    }


def get_global_context_token_count() -> dict:
    """Count tokens in the current GLOBAL_CONTEXT."""
    kb = get_kb_store()
    context = kb.global_context
    token_count = count_tokens(context) if context else 0
    return {
        "global_context_token_count": token_count,
        "global_context_char_count": len(context),
        "document_count": kb.document_count,
    }


def _build_user_prompt(query: str, context: str) -> str:
    return f"""## Full Knowledge Base Context

{context}

## Customer Question

{query}

## Instructions

Answer the customer's question using ONLY the context above. Be helpful, persuasive, and accurate. If the context does not contain enough information, honestly state that."""
