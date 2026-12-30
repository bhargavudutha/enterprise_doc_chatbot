"""RAG pipeline: ingest -> retrieve -> generate."""
import hashlib
from dataclasses import dataclass
from pathlib import Path

from app.chunking import chunk_text
from app.config import Settings
from app.embeddings import get_embedder
from app.llm import LLM
from app.loaders import load_document
from app.vector_store import VectorStore

NOT_FOUND = "I couldn't find anything relevant to that in the uploaded documents."


@dataclass
class IngestResult:
    doc_id: str
    filename: str
    department: str
    chunks: int


class RAGPipeline:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.store = VectorStore(
            settings.chroma_dir, settings.collection_name, get_embedder(settings.embedding_backend)
        )
        self.llm = LLM(settings.anthropic_api_key, settings.llm_model, settings.llm_max_tokens)

    def ingest_file(
        self, path: str | Path, filename: str | None = None, department: str = "general"
    ) -> IngestResult:
        path = Path(path)
        filename = filename or path.name
        doc_id = hashlib.sha256(path.read_bytes()).hexdigest()[:16]

        chunks: list[str] = []
        pages: list[int] = []
        for seg in load_document(path):
            for c in chunk_text(seg.text, self.settings.chunk_size, self.settings.chunk_overlap):
                chunks.append(c)
                pages.append(seg.page)
        if not chunks:
            raise ValueError("No extractable text found (scanned PDFs need OCR first).")

        self.store.delete_document(doc_id)  # re-ingesting the same file replaces it
        n = self.store.add_chunks(doc_id, filename, department, chunks, pages)
        return IngestResult(doc_id, filename, department, n)

    def ask(
        self,
        question: str,
        department: str | None = None,
        history: list[dict] | None = None,
    ) -> dict:
        hits = [
            h
            for h in self.store.query(question, self.settings.top_k, department)
            if h.score >= self.settings.min_score
        ]
        if not hits:
            return {"answer": NOT_FOUND, "sources": []}
        answer = self.llm.answer(question, hits, history)
        sources = [
            {
                "filename": h.filename,
                "page": h.page,
                "department": h.department,
                "score": h.score,
                "snippet": h.text[:300],
            }
            for h in hits
        ]
        return {"answer": answer, "sources": sources}

    def list_documents(self) -> list[dict]:
        return self.store.list_documents()

    def delete_document(self, doc_id: str) -> None:
        self.store.delete_document(doc_id)
