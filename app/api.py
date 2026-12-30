"""FastAPI service. Run: uvicorn app.api:app --reload"""
import secrets
import shutil
import uuid
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.loaders import SUPPORTED_EXTENSIONS
from app.rag import RAGPipeline

app = FastAPI(title="Enterprise Document Chatbot", version="1.0.0")


@lru_cache
def get_pipeline() -> RAGPipeline:
    return RAGPipeline(get_settings())


def require_api_key(
    x_api_key: str | None = Header(default=None),
    settings: Settings = Depends(get_settings),
) -> None:
    if settings.api_key and not secrets.compare_digest(x_api_key or "", settings.api_key):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    department: str | None = None
    history: list[ChatMessage] = []


@app.get("/health")
def health(pipeline: RAGPipeline = Depends(get_pipeline)):
    return {"status": "ok", "llm_enabled": pipeline.llm.enabled}


@app.post("/documents", dependencies=[Depends(require_api_key)])
def upload_document(
    file: UploadFile = File(...),
    department: str = Form("general"),
    pipeline: RAGPipeline = Depends(get_pipeline),
    settings: Settings = Depends(get_settings),
):
    name = Path(file.filename or "").name
    ext = Path(name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported type '{ext}'. Use: {sorted(SUPPORTED_EXTENSIONS)}")

    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / f"{uuid.uuid4().hex[:8]}_{name}"
    with dest.open("wb") as out:
        shutil.copyfileobj(file.file, out)
    if dest.stat().st_size > settings.max_upload_mb * 1024 * 1024:
        dest.unlink(missing_ok=True)
        raise HTTPException(413, f"File exceeds {settings.max_upload_mb} MB limit")

    try:
        result = pipeline.ingest_file(dest, filename=name, department=department.strip() or "general")
    except ValueError as e:
        dest.unlink(missing_ok=True)
        raise HTTPException(422, str(e))
    return result.__dict__


@app.get("/documents", dependencies=[Depends(require_api_key)])
def list_documents(pipeline: RAGPipeline = Depends(get_pipeline)):
    return pipeline.list_documents()


@app.delete("/documents/{doc_id}", dependencies=[Depends(require_api_key)])
def delete_document(doc_id: str, pipeline: RAGPipeline = Depends(get_pipeline)):
    pipeline.delete_document(doc_id)
    return {"deleted": doc_id}


@app.post("/chat", dependencies=[Depends(require_api_key)])
def chat(req: ChatRequest, pipeline: RAGPipeline = Depends(get_pipeline)):
    return pipeline.ask(
        req.question,
        department=req.department or None,
        history=[m.model_dump() for m in req.history],
    )
