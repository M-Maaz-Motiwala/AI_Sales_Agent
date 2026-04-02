"""
In-memory knowledge-base store.
Maintains:
  1. DOCUMENTS  – list of raw text entries
  2. GLOBAL_CONTEXT – single concatenated string (for RAG-less)
"""

from typing import List, Optional

from app.core.logger import get_logger

logger = get_logger(__name__)


class KBStore:
    """Thread-safe (single-worker) in-memory knowledge-base store."""

    def __init__(self):
        self._documents: List[str] = []
        self._global_context: str = ""

    # ── documents ───────────────────────────────────────────

    @property
    def documents(self) -> List[str]:
        return list(self._documents)

    @property
    def global_context(self) -> str:
        return self._global_context

    @property
    def document_count(self) -> int:
        return len(self._documents)

    # ── mutations ───────────────────────────────────────────

    def overwrite_rag(self, texts: List[str]) -> None:
        """Replace the entire RAG knowledge base with new texts."""
        self._documents = list(texts)
        logger.info(f"RAG KB overwritten with {len(texts)} documents")

    def append_rag(self, texts: List[str]) -> None:
        """Add new texts to the existing RAG knowledge base."""
        self._documents.extend(texts)
        logger.info(f"RAG KB appended with {len(texts)} documents (total: {len(self._documents)})")

    def set_global_context(self, text: str) -> None:
        """Directly inject a large text block into the RAG-less context."""
        self._global_context = text
        logger.info(f"RAG-less global context explicitly set (len: {len(self._global_context)})")

    def append_global_context(self, text: str) -> None:
        """Concatenate a large text block onto the end of the existing RAG-less context."""
        separator = "\n\n---\n\n"
        if self._global_context:
            self._global_context += separator + text
        else:
            self._global_context = text
        logger.info(f"RAG-less global context explicitly appended (new len: {len(self._global_context)})")

    def clear(self) -> None:
        """Remove all documents."""
        self._documents.clear()
        self._global_context = ""
        logger.info("KB cleared")


# ── singleton ───────────────────────────────────────────────
_store: Optional[KBStore] = None


def get_kb_store() -> KBStore:
    global _store
    if _store is None:
        _store = KBStore()
    return _store
