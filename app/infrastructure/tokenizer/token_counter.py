"""
Token counting utility using tiktoken.
Used for benchmarking approximate token usage.
"""

from typing import Optional

import tiktoken

from app.core.config import settings
from app.core.logger import get_logger

logger = get_logger(__name__)

_encoding: Optional[tiktoken.Encoding] = None


def _get_encoding() -> tiktoken.Encoding:
    global _encoding
    if _encoding is None:
        _encoding = tiktoken.get_encoding(settings.TOKENIZER_ENCODING)
    return _encoding


def count_tokens(text: str) -> int:
    """Return the approximate number of tokens in the text."""
    enc = _get_encoding()
    return len(enc.encode(text))


def count_tokens_for_messages( user_prompt: str,system_prompt: Optional[str] = None) -> int:
    """
    Approximate total token count for a system + user message pair.
    Adds overhead tokens for message framing.
    """
    enc = _get_encoding()
    # ~4 tokens per message for role/framing overhead
    overhead = 8 if system_prompt else 4
    
    system_tokens = len(enc.encode(system_prompt)) if system_prompt else 0
    user_tokens = len(enc.encode(user_prompt))
    
    total = system_tokens + user_tokens + overhead
    return total
