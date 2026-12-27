# This file defines the FastAPI endpoints that expose the Agentic RAG system.
# It provides two main endpoints:
#   1. /api/chat   → Ask a question and get an answer (uses the LangGraph agent)
#   2. /api/ingest → Upload a document and index it into the Pinecone vector store
# It also provides a /api/health endpoint to check service status.

from pathlib import Path
from fastapi import APIRouter, UploadFile, File, HTTPException, Header
from pydantic import BaseModel, Field
from app.core.config import get_settings
from app.rag.workflow import ask                        # Runs the LangGraph agent
from app.rag.vectorstore import add_documents           # Adds chunks to Pinecone
from app.services.ingestion import load_file, chunk_documents, SUPPORTED
from app.services.audit import write_audit              # Logs every chat query


router = APIRouter(prefix="/api")

settings = get_settings()

# REQUEST SCHEMA (Pydantic model)
# Defines and validates the JSON body for POST /api/chat.
class ChatRequest(BaseModel):
    question: str = Field(min_length=2, max_length=3000)


# ENDPOINT 1: GET /api/health
# Simple liveness check. Returns the service name and "ok" status.
@router.get("/health")
def health():
    return {"status": "ok", "service": settings.app_name}


# Chat endpoint — runs the RAG agent, logs the audit trail, returns answer + metadata.
@router.post("/chat")
def chat(payload: ChatRequest):
    try:
        result = ask(payload.question)
        write_audit(payload.question, result["source_used"], result.get("trace", []))
        return {
            "answer": result["answer"],
            "source_used": result["source_used"],
            "trace": result.get("trace", []),
            "citations": result.get("citations", []),
            "rewritten_query": result.get("current_query", payload.question),

        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc



# Ingest endpoint — admin-only upload: saves file, parses, chunks, embeds, and stores in Pinecone.
@router.post("/ingest")
async def ingest(file: UploadFile = File(...), x_admin_key: str = Header(default="")):
    # Auth check via admin header
    if x_admin_key != settings.admin_api_key:
        raise HTTPException(status_code=401, detail="Invalid admin key")

    # Validate file extension
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED:
        raise HTTPException(status_code=400, detail=f"Supported: {', '.join(sorted(SUPPORTED))}")

    # Save uploaded file locally
    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / Path(file.filename).name
    dest.write_bytes(await file.read())

    # Parse → chunk → index
    docs = load_file(dest)
    chunks = chunk_documents(docs)
    ids = add_documents(chunks)

    # Return indexing summary
    return {
        "message": "Document indexed",
        "file": dest.name,
        "chunks": len(chunks),
        "ids_created": len(ids),
    }