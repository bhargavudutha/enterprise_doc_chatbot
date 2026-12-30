"""Thin wrapper around a persistent ChromaDB collection."""
from dataclasses import dataclass

import chromadb


@dataclass
class Hit:
    text: str
    filename: str
    page: int
    department: str
    doc_id: str
    score: float  # cosine similarity, higher is better


class VectorStore:
    def __init__(self, persist_dir: str, collection_name: str, embedder) -> None:
        self.embedder = embedder
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=None,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, doc_id, filename, department, chunks, pages) -> int:
        batch = 64
        for start in range(0, len(chunks), batch):
            texts = chunks[start : start + batch]
            self.collection.add(
                ids=[f"{doc_id}-{start + i}" for i in range(len(texts))],
                documents=texts,
                embeddings=self.embedder.embed(texts),
                metadatas=[
                    {
                        "doc_id": doc_id,
                        "filename": filename,
                        "department": department,
                        "page": int(pages[start + i]),
                        "chunk_index": start + i,
                    }
                    for i in range(len(texts))
                ],
            )
        return len(chunks)

    def query(self, question: str, k: int = 4, department: str | None = None) -> list[Hit]:
        if self.collection.count() == 0:
            return []
        where = {"department": department} if department else None
        res = self.collection.query(
            query_embeddings=self.embedder.embed([question]),
            n_results=k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for text, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            hits.append(
                Hit(
                    text=text,
                    filename=meta["filename"],
                    page=meta["page"],
                    department=meta["department"],
                    doc_id=meta["doc_id"],
                    score=round(1.0 - float(dist), 4),
                )
            )
        return hits

    def list_documents(self) -> list[dict]:
        data = self.collection.get(include=["metadatas"])
        docs: dict[str, dict] = {}
        for meta in data["metadatas"]:
            d = docs.setdefault(
                meta["doc_id"],
                {
                    "doc_id": meta["doc_id"],
                    "filename": meta["filename"],
                    "department": meta["department"],
                    "chunks": 0,
                },
            )
            d["chunks"] += 1
        return sorted(docs.values(), key=lambda d: d["filename"].lower())

    def delete_document(self, doc_id: str) -> None:
        self.collection.delete(where={"doc_id": doc_id})
