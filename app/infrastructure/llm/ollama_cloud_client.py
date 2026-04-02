"""
Cloud wrapper for Ollama models running remotely.
Matches interface of OllamaClient but uses cloud settings.
"""

import time
from typing import Optional

import ollama
import httpx

from app.core.config import settings
from app.core.logger import get_logger

logger = get_logger(__name__)


class CloudOllamaClient:
    """Stateless wrapper for remote/cloud Ollama models."""

    def __init__(
        self,
        base_url: str = settings.CLOUD_OLLAMA_BASE_URL,
        model: str = settings.CLOUD_OLLAMA_MODEL,
        timeout: int = settings.CLOUD_OLLAMA_TIMEOUT,
        api_key: str = settings.CLOUD_OLLAMA_API_KEY,
    ):
        self.model = model
        
        # Inject API key headers if provided
        headers = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
            
        if headers:
            self.client = ollama.Client(host=base_url, timeout=timeout, headers=headers)
        else:
            self.client = ollama.Client(host=base_url, timeout=timeout)

    # ── public API ──────────────────────────────────────────

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
    ) -> dict:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        start = time.perf_counter()
        result = self.client.chat(model=self.model, messages=messages)
        elapsed = time.perf_counter() - start

        response_text = result["message"]["content"]

        logger.info(
            "Cloud LLM call completed",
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

        logger.info(
            "Cloud LLM stream call completed",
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
        try:
            models = self.client.list()
            available = [m.model for m in models.models]
            return any(
                self.model == name or name.startswith(f"{self.model}:")
                for name in available
            )
        except Exception as exc:
            logger.error(f"Cloud Ollama health-check failed: {exc}")
            return False


# ── singleton ───────────────────────────────────────────────
_cloud_client: Optional[CloudOllamaClient] = None


def get_cloud_ollama_client() -> CloudOllamaClient:
    global _cloud_client
    if _cloud_client is None:
        _cloud_client = CloudOllamaClient()
    return _cloud_client
