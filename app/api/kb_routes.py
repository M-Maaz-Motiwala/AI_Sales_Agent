"""
Knowledge-base management endpoints.
"""

from typing import List, Optional

from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from pydantic import BaseModel

from app.services import kb_service

router = APIRouter(prefix="/kb", tags=["Knowledge Base"])


# ── request / response models ──────────────────────────────


class KBTextRequest(BaseModel):
    """Request body for text-based KB operations."""
    texts: List[str]


class KBResponse(BaseModel):
    status: str
    document_count: Optional[int] = None
    chunk_count: Optional[int] = None
    new_chunks: Optional[int] = None
    global_context_length: Optional[int] = None


class KBStatsResponse(BaseModel):
    document_count: int
    global_context_length: int
    vector_store_ready: bool


# ── endpoints ───────────────────────────────────────────────



@router.post("/upload-rag-pdf")
async def upload_rag_pdf(
    file: UploadFile = File(...),
    overwrite: bool = Form(False)
):
    """
    Upload a PDF file, extract text (preserving table structure),
    and embed strictly into the RAG vector base.
    """
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted")

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    # Extract text from PDF
    extracted_text = kb_service.parse_pdf_to_text(contents)
    if not extracted_text.strip():
        raise HTTPException(
            status_code=422,
            detail="Could not extract any text from the PDF",
        )

    # Rebuild or Append extracted text to RAG KB
    if overwrite:
        result = kb_service.overwrite_rag_kb([extracted_text])
    else:
        result = kb_service.append_rag_kb([extracted_text])
    
    return {
        **result,
        "filename": file.filename,
        "extracted_text_length": len(extracted_text),
    }


@router.post("/upload-ragless-text")
async def upload_ragless_text_file(
    file: UploadFile = File(...),
    overwrite: bool = Form(False)
):
    """
    Upload your massive consolidated .txt file to inject straight into the RAG-less global context.
    """
    if not file.filename or not file.filename.lower().endswith(".txt"):
        raise HTTPException(status_code=400, detail="Only .txt files are accepted for RAG-less injection.")
    
    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
        
    try:
        text = contents.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="Failed to decode file. Must be standard UTF-8.")

    if overwrite:
        result = kb_service.set_ragless_context(text)
    else:
        result = kb_service.append_ragless_context(text)
        
    return {
        **result,
        "filename": file.filename,
    }


@router.get("/stats", response_model=KBStatsResponse)
def get_kb_stats():
    """Return current knowledge-base statistics."""
    return kb_service.get_kb_stats()
