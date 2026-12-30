# Enterprise Document Chatbot (RAG)

Ask questions about your company documents (PDF, DOCX, TXT, MD) and get answers **with source citations**.
Built with FastAPI, ChromaDB, and Claude. Runs locally; embeddings need no API key.

```
Upload ─► Extract text ─► Chunk ─► Embed ─► ChromaDB
                                              │
Question ─► Embed ─► Top-K search (+ dept filter) ─► Claude (grounded prompt) ─► Answer + sources
```

## Features
- Ingest PDF / DOCX / TXT / MD (page numbers kept for PDFs)
- Local embeddings (Chroma's bundled MiniLM, no key needed)
- Grounded answers with `[1] [2]` citations; says "not found" instead of guessing
- Per-department tagging and filtering
- Optional API-key protection (`X-API-Key`)
- REST API, Streamlit chat UI, bulk-ingest CLI, Docker, CI, tests
- Works without an Anthropic key (returns the top matching passages)

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # add ANTHROPIC_API_KEY for full answers

python scripts/ingest.py data/docs --department hr     # load the sample policy
uvicorn app.api:app --reload                           # API  -> http://localhost:8000/docs
streamlit run ui/streamlit_app.py                      # UI   -> http://localhost:8501
```
The first run downloads the embedding model (~80 MB).

### Docker
```bash
cp .env.example .env && docker compose up --build
```

## API
| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Status + whether the LLM is configured |
| POST | `/documents` | Upload a file (`file`, optional `department` form fields) |
| GET | `/documents` | List ingested documents |
| DELETE | `/documents/{doc_id}` | Remove a document |
| POST | `/chat` | `{"question": "...", "department": "hr", "history": []}` |

```bash
curl -F "file=@policy.pdf" -F "department=hr" localhost:8000/documents
curl -X POST localhost:8000/chat -H "Content-Type: application/json" \
     -d '{"question":"How many days of annual leave do we get?"}'
```
If `API_KEY` is set in `.env`, add `-H "X-API-Key: <key>"`.

## Configuration
All via `.env` (see `.env.example`): `ANTHROPIC_API_KEY`, `LLM_MODEL`, `CHUNK_SIZE`, `CHUNK_OVERLAP`,
`TOP_K`, `MIN_SCORE`, `API_KEY`, `MAX_UPLOAD_MB`, storage paths.

## Tests
```bash
EMBEDDING_BACKEND=hash pytest -q      # offline; no model download
```

## Project layout
```
app/        config, loaders, chunking, embeddings, vector_store, llm, rag, api
ui/         Streamlit chat app
scripts/    bulk ingest CLI
tests/      unit + API tests
data/docs/  sample document
```

## Known limits / next steps
This is a basic, single-tenant implementation. For production consider: real user auth + per-user
document permissions (the `department` filter is a tag, not access control), OCR for scanned PDFs,
hybrid (BM25 + vector) search and reranking, query rewriting for follow-up questions, background
ingestion jobs, and a managed vector DB.

## License
MIT
