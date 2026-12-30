from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api import app, get_pipeline
from app.config import Settings
from app.rag import NOT_FOUND, RAGPipeline

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "docs" / "sample_hr_policy.md"


@pytest.fixture
def pipeline(tmp_path):
    s = Settings(
        embedding_backend="hash",
        chroma_dir=str(tmp_path / "chroma"),
        upload_dir=str(tmp_path / "uploads"),
        anthropic_api_key="",
        min_score=0.05,
        _env_file=None,
    )
    return RAGPipeline(s)


def test_ingest_and_ask(pipeline):
    r = pipeline.ingest_file(SAMPLE, department="hr")
    assert r.chunks >= 1
    res = pipeline.ask("How many days of annual leave do employees get?")
    assert res["sources"]
    assert "24 days" in res["sources"][0]["snippet"]


def test_reingest_replaces(pipeline):
    pipeline.ingest_file(SAMPLE)
    pipeline.ingest_file(SAMPLE)
    docs = pipeline.list_documents()
    assert len(docs) == 1


def test_department_filter(pipeline):
    pipeline.ingest_file(SAMPLE, department="hr")
    assert pipeline.ask("annual leave", department="finance")["answer"] == NOT_FOUND
    assert pipeline.ask("annual leave", department="hr")["sources"]


def test_delete(pipeline):
    r = pipeline.ingest_file(SAMPLE)
    pipeline.delete_document(r.doc_id)
    assert pipeline.list_documents() == []


def test_api_flow(pipeline):
    app.dependency_overrides[get_pipeline] = lambda: pipeline
    try:
        c = TestClient(app)
        assert c.get("/health").json()["status"] == "ok"
        with SAMPLE.open("rb") as f:
            r = c.post("/documents", files={"file": ("policy.md", f)}, data={"department": "hr"})
        assert r.status_code == 200
        r = c.post("/chat", json={"question": "What is the meal reimbursement limit?"})
        assert r.status_code == 200 and r.json()["sources"]
        r = c.post("/documents", files={"file": ("x.exe", b"nope")})
        assert r.status_code == 400
    finally:
        app.dependency_overrides.clear()
