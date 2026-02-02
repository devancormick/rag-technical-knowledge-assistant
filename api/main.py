import uuid
import logging
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

import config
from ingestion.pipeline import IngestionPipeline
from vector_store.store import VectorStore
from rag.chain import RAGChain

logging.basicConfig(level=getattr(logging, config.LOG_LEVEL))

app = FastAPI(
    title="RAG Technical Knowledge Assistant",
    description="Query technical documentation with AI-powered retrieval",
    version="1.0.0",
)

config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
config.DATA_DIR.mkdir(parents=True, exist_ok=True)

vector_store = VectorStore()
ingestion_pipeline = IngestionPipeline()
rag_chain = RAGChain(vector_store)


class QueryRequest(BaseModel):
    question: str
    top_k: int = 5


class QueryResponse(BaseModel):
    answer: str
    sources: list


class ConfluenceIngestRequest(BaseModel):
    url: str


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/ready")
async def ready():
    return {"status": "ready"}


@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    suffix = Path(file.filename).suffix.lower()
    if suffix not in (".pdf", ".md", ".markdown"):
        raise HTTPException(
            status_code=400,
            detail="Unsupported format. Use PDF or Markdown.",
        )

    doc_id = str(uuid.uuid4())
    upload_path = config.UPLOAD_DIR / f"{doc_id}{suffix}"
    content = await file.read()
    upload_path.write_bytes(content)

    try:
        chunks = ingestion_pipeline.process_file(upload_path)
        count = vector_store.add_chunks(chunks, document_id=doc_id)
        return {
            "document_id": doc_id,
            "filename": file.filename,
            "chunks_indexed": count,
        }
    except Exception as e:
        upload_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/documents/ingest-confluence")
async def ingest_confluence(request: ConfluenceIngestRequest):
    if not request.url.strip():
        raise HTTPException(status_code=400, detail="Confluence URL is required")

    try:
        chunks = ingestion_pipeline.process_confluence_url(request.url)
        doc_id = str(uuid.uuid4())
        count = vector_store.add_chunks(chunks, document_id=doc_id)
        return {
            "document_id": doc_id,
            "url": request.url,
            "chunks_indexed": count,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    result = rag_chain.query(request.question, top_k=request.top_k)
    return QueryResponse(answer=result.answer, sources=result.sources)


@app.post("/query/stream")
async def query_stream(request: QueryRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    def generate():
        for chunk in rag_chain.query_stream(request.question, top_k=request.top_k):
            yield chunk

    return StreamingResponse(generate(), media_type="text/plain")


@app.get("/documents")
async def list_documents():
    doc_ids = vector_store.list_documents()
    return {"documents": doc_ids}


@app.delete("/documents/{document_id}")
async def delete_document(document_id: str):
    vector_store.delete_by_document_id(document_id)
    for path in config.UPLOAD_DIR.glob(f"{document_id}.*"):
        path.unlink(missing_ok=True)
    return {"status": "deleted", "document_id": document_id}
