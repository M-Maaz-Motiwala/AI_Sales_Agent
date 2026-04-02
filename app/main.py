"""
FastAPI application entry point.
Registers all routers and configures the app.
"""

from fastapi import FastAPI

from app.api.kb_routes import router as kb_router
from app.api.rag_routes import router as rag_router
from app.api.ragless_routes import router as ragless_router
from app.api.utils_routes import router as utils_router
from app.api.llm_routes import router as llm_router

app = FastAPI(
    title="RAG vs RAG-less Sales Agent Benchmark",
    description=(
        "Production-grade conversational AI sales agent with both "
        "RAG-based and RAG-less querying for performance benchmarking."
    ),
    version="1.0.0",
)

# ── register routers ───────────────────────────────────────
app.include_router(kb_router)
app.include_router(rag_router)
app.include_router(ragless_router)
app.include_router(llm_router)
app.include_router(utils_router)


@app.get("/", tags=["Root"])
def root():
    return {
        "service": "RAG vs RAG-less Sales Agent Benchmark",
        "docs": "/docs",
        "endpoints": {
            "knowledge_base": ["/kb/overwrite", "/kb/append", "/kb/upload-pdf", "/kb/stats"],
            "rag": ["/rag/query"],
            "ragless": ["/ragless/query", "/ragless/token-count"],
            "pure_llm": ["/llm/query"],
            "utils": ["/utils/health", "/utils/llm-status"],
        },
    }
