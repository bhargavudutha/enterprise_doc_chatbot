"""Bulk-ingest a folder: python scripts/ingest.py data/docs --department hr"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.loaders import SUPPORTED_EXTENSIONS  # noqa: E402
from app.rag import RAGPipeline  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Ingest documents into the vector store")
    ap.add_argument("folder", help="Folder containing .pdf/.docx/.txt/.md files")
    ap.add_argument("--department", default="general")
    args = ap.parse_args()

    pipeline = RAGPipeline(get_settings())
    files = [p for p in Path(args.folder).rglob("*") if p.suffix.lower() in SUPPORTED_EXTENSIONS]
    if not files:
        sys.exit(f"No supported files found in {args.folder}")
    for f in sorted(files):
        try:
            r = pipeline.ingest_file(f, department=args.department)
            print(f"OK    {f.name}: {r.chunks} chunks")
        except Exception as e:  # keep going on bad files
            print(f"FAIL  {f.name}: {e}")


if __name__ == "__main__":
    main()
