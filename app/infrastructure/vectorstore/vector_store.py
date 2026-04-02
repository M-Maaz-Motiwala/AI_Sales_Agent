"""
FAISS-backed vector store using LangChain's lightweight FAISS wrapper.
"""

from typing import List, Optional

from langchain_community.vectorstores import FAISS
from langchain.schema import Document

from app.infrastructure.embeddings.embedding_model import get_embedding_model
from app.core.config import settings
from app.core.logger import get_logger

logger = get_logger(__name__)


class VectorStore:
    """Manages a FAISS index for document chunk retrieval."""

    def __init__(self):
        self._store: Optional[FAISS] = None

    # ── build / rebuild ─────────────────────────────────────

    def build(self, documents: List[Document]) -> None:
        """Create a fresh FAISS index from the given documents."""
        if not documents:
            logger.warning("build() called with empty document list")
            self._store = None
            return

        embeddings = get_embedding_model()
        self._store = FAISS.from_documents(documents, embeddings)
        logger.info(f"FAISS index built with {len(documents)} chunks")

    def add(self, documents: List[Document]) -> None:
        """Append documents to the existing index (or create a new one)."""
        if not documents:
            return

        embeddings = get_embedding_model()
        if self._store is None:
            self._store = FAISS.from_documents(documents, embeddings)
        else:
            self._store.add_documents(documents)

        logger.info(f"Added {len(documents)} chunks to FAISS index")

    # ── retrieval ───────────────────────────────────────────

    def search(self, query: str, top_k: Optional[int] = None) -> List[Document]:
        """Return the top-k most similar documents for the query."""
        if self._store is None:
            logger.warning("search() called but no index exists")
            return []

        k = top_k or settings.RAG_TOP_K
        results = self._store.similarity_search(query, k=k)
        logger.info(f"Retrieved {len(results)} chunks for query")
        return results

    # ── status ──────────────────────────────────────────────

    @property
    def is_ready(self) -> bool:
        return self._store is not None

    def clear(self) -> None:
        self._store = None
        logger.info("FAISS index cleared")


# ── singleton ───────────────────────────────────────────────
_vector_store: Optional[VectorStore] = None


def get_vector_store() -> VectorStore:
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore()
    return _vector_store
