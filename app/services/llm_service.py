"""
Pure LLM query service, without any RAG context.
"""

import time
import json
from typing import Generator

from app.core.logger import get_logger
from app.infrastructure.llm.llm_factory import get_llm_client
from app.infrastructure.tokenizer.token_counter import (
    count_tokens,
    count_tokens_for_messages,
)
from app.services.prompts import SALES_AGENT_SYSTEM_PROMPT

logger = get_logger(__name__)


def pure_llm_query(query: str) -> dict:
    """
    1. Send prompt to LLM (without KB context)
    2. Return response + benchmarking metrics
    """
    overall_start = time.perf_counter()

    # ── 1. Build prompt ─────────────────────────────────────
    user_prompt = _build_user_prompt(query)

    # ── 2. Token counting (pre-call) ────────────────────────
    prompt_tokens = count_tokens_for_messages(
        user_prompt=user_prompt,
        system_prompt=SALES_AGENT_SYSTEM_PROMPT,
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
        "llm_latency_s": llm_result["latency_s"],
        "overall_latency_s": overall_latency,
        "prompt_tokens": prompt_tokens,
        "response_tokens": response_tokens,
        "total_tokens": prompt_tokens + response_tokens,
        "model": llm_result["model"],
    }

    logger.info(
        "Pure LLM query completed",
        extra={"extra_data": metrics},
    )

    return {
        "response": llm_result["response"],
        "metrics": metrics,
    }


def pure_llm_query_stream(query: str) -> Generator[str, None, None]:
    """
    1. Send prompt to LLM (streaming)
    2. Yield JSON-encoded chunks progressively
    3. Yield a final JSON object containing tracking metrics
    """
    overall_start = time.perf_counter()

    user_prompt = _build_user_prompt(query)
    # The user_prompt argument is evaluated at count time.
    # Note: Using user_prompt instead of system_prompt to match custom prompt signature.
    prompt_tokens = count_tokens_for_messages(
        user_prompt=user_prompt,
        system_prompt= SALES_AGENT_SYSTEM_PROMPT
    )

    llm = get_llm_client()
    stream_gen = llm.generate_stream(
        prompt=user_prompt,
        system_prompt=SALES_AGENT_SYSTEM_PROMPT
    )

    full_response_parts = []

    for item in stream_gen:
        if isinstance(item, str):
            full_response_parts.append(item)
            # Yield a strict JSON line for each chunk
            yield json.dumps({"chunk": item}) + "\n"
        elif isinstance(item, dict):
            # End of stream metrics from the client
            response_text = "".join(full_response_parts)
            response_tokens = count_tokens(response_text)
            overall_latency = round(time.perf_counter() - overall_start, 3)

            metrics = {
                "query": query,
                "llm_latency_s": item["latency_s"],
                "overall_latency_s": overall_latency,
                "prompt_tokens": prompt_tokens,
                "response_tokens": response_tokens,
                "total_tokens": prompt_tokens + response_tokens,
                "model": item["model"],
            }
            logger.info(
                "Pure LLM stream completed",
                extra={"extra_data": metrics},
            )
            # Yield the final metrics object
            yield json.dumps({"metrics": metrics}) + "\n"


def _build_user_prompt(query: str) -> str:
    return f"""## Customer Question
    {query}
    """


## Instructions

# Answer the customer's question thoughtfully and very precisely. Use your general knowledge and logic to provide an accurate, persuasive, and helpful response.
