"""
HuggingFace sentence-transformers embedding model.
Used by both the FAISS vector store and manual embedding calls.
"""

from typing import Optional

from langchain_huggingface import HuggingFaceEmbeddings

from app.core.config import settings
from app.core.logger import get_logger

logger = get_logger(__name__)

_embeddings: Optional[HuggingFaceEmbeddings] = None


def get_embedding_model() -> HuggingFaceEmbeddings:
    """Return a singleton HuggingFaceEmbeddings instance."""
    global _embeddings
    if _embeddings is None:
        logger.info(
            f"Loading embedding model: {settings.EMBEDDING_MODEL_NAME}"
        )
        _embeddings = HuggingFaceEmbeddings(
            model_name=settings.EMBEDDING_MODEL_NAME,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        logger.info("Embedding model loaded successfully")
    return _embeddings
