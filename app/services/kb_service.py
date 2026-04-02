"""
Knowledge-base service: handles text splitting, vector store indexing,
and GLOBAL_CONTEXT rebuilding.
"""

from typing import List

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

from app.core.config import settings
from app.core.logger import get_logger
from app.infrastructure.kb_store import get_kb_store
from app.infrastructure.vectorstore.vector_store import get_vector_store
from app.infrastructure.parsers.pdf_parser import extract_text_from_pdf

logger = get_logger(__name__)


def _get_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.RAG_CHUNK_SIZE,
        chunk_overlap=settings.RAG_CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def _texts_to_chunks(texts: List[str]) -> List[Document]:
    """Split raw texts into LangChain Document chunks."""
    splitter = _get_splitter()
    documents: List[Document] = []
    for idx, text in enumerate(texts):
        docs = splitter.create_documents(
            [text],
            metadatas=[{"source_index": idx}],
        )
        documents.extend(docs)
    return documents


# ── public API ──────────────────────────────────────────────


def overwrite_rag_kb(texts: List[str]) -> dict:
    """
    Clear existing RAG KB and rebuild vector index from the supplied texts.
    Returns summary stats.
    """
    kb = get_kb_store()
    vs = get_vector_store()

    # 1. Clear RAG texts & vector chunks (do not clear global context here!)
    kb._documents.clear()
    vs.clear()

    # 2. Store raw texts 
    kb.overwrite_rag(texts)

    # 3. Split into chunks and build vector index
    chunks = _texts_to_chunks(texts)
    vs.build(chunks)

    return {
        "status": "rag_overwritten",
        "document_count": kb.document_count,
        "chunk_count": len(chunks),
    }


def append_rag_kb(texts: List[str]) -> dict:
    """
    Append new texts to existing RAG KB (adding to vector store).
    """
    kb = get_kb_store()
    vs = get_vector_store()

    # 1. Append raw texts
    kb.append_rag(texts)

    # 2. Split new texts and add to index
    chunks = _texts_to_chunks(texts)
    vs.add(chunks)

    return {
        "status": "rag_appended",
        "document_count": kb.document_count,
        "new_chunks": len(chunks),
    }


def set_ragless_context(text: str) -> dict:
    """
    Directly inject a monolithic string into the RAG-less global context (Overwrites).
    Bypasses text splitting and vector store indexing completely.
    """
    kb = get_kb_store()
    kb.set_global_context(text)

    return {
        "status": "ragless_context_set",
        "global_context_length": len(kb.global_context),
    }


def append_ragless_context(text: str) -> dict:
    """
    Appends a new text block onto the end of the existing RAG-less global context.
    """
    kb = get_kb_store()
    kb.append_global_context(text)

    return {
        "status": "ragless_context_appended",
        "global_context_length": len(kb.global_context),
    }

def parse_pdf_to_text(file_bytes: bytes) -> str:
    """Extract and return cleaned text from a PDF."""
    return extract_text_from_pdf(file_bytes)


def get_kb_stats() -> dict:
    """Return current KB statistics."""
    kb = get_kb_store()
    vs = get_vector_store()
    return {
        "document_count": kb.document_count,
        "global_context_length": len(kb.global_context),
        "vector_store_ready": vs.is_ready,
    }
