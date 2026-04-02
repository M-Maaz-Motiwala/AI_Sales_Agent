"""
Thin wrapper around the Ollama Python SDK.
All LLM interactions go through this single module.
"""

import time
from typing import Optional

import ollama

from app.core.config import settings
from app.core.logger import get_logger

logger = get_logger(__name__)


class OllamaClient:
    """Stateless wrapper – instantiate once, reuse everywhere."""

    def __init__(
        self,
        base_url: str = settings.OLLAMA_BASE_URL,
        model: str = settings.OLLAMA_MODEL,
        timeout: int = settings.OLLAMA_TIMEOUT,
    ):
        self.model = model
        self.client = ollama.Client(host=base_url, timeout=timeout)

    # ── public API ──────────────────────────────────────────

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
    ) -> dict:
        """
        Send a chat-completion request and return a dict with:
          - response:  str
          - latency_s: float
          - model:     str
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        start = time.perf_counter()
        result = self.client.chat(model=self.model, messages=messages)
        elapsed = time.perf_counter() - start

        response_text = result["message"]["content"]

        logger.info(
            "LLM call completed",
            extra={
                "extra_data": {
                    "model": self.model,
                    "latency_s": round(elapsed, 3),
                    "prompt_length": len(prompt),
                    "response_length": len(response_text),
                }
            },
        )

        return {
            "response": response_text,
            "latency_s": round(elapsed, 3),
            "model": self.model,
        }

    def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
    ):
        """
        Send a streaming chat-completion request.
        Yields string chunks, followed by a final dictionary containing latency metrics.
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        start = time.perf_counter()
        stream = self.client.chat(model=self.model, messages=messages, stream=True)

        for chunk in stream:
            content = chunk["message"].get("content", "")
            if content:
                yield content

        elapsed = time.perf_counter() - start

        # Log total execution when stream completes
        logger.info(
            "LLM stream call completed",
            extra={
                "extra_data": {
                    "model": self.model,
                    "latency_s": round(elapsed, 3),
                    "prompt_length": len(prompt),
                }
            },
        )

        yield {
            "latency_s": round(elapsed, 3),
            "model": self.model,
        }

    def health_check(self) -> bool:
        """Return True if Ollama is reachable and the model is available."""
        try:
            models = self.client.list()
            available = [m.model for m in models.models]
            # Check both exact match and prefix match (e.g., "llama3" matches "llama3:latest")
            return any(
                self.model == name or name.startswith(f"{self.model}:")
                for name in available
            )
        except Exception as exc:
            logger.error(f"Ollama health-check failed: {exc}")
            return False


# ── singleton ───────────────────────────────────────────────
_client: Optional[OllamaClient] = None


def get_ollama_client() -> OllamaClient:
    global _client
    if _client is None:
        _client = OllamaClient()
    return _client
