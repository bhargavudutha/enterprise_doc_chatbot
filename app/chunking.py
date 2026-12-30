"""Paragraph/sentence-aware text chunking with overlap."""
import re


def _split_long(paragraph: str, size: int) -> list[str]:
    """Split an oversized paragraph on sentence boundaries, then hard-slice."""
    sentences = re.split(r"(?<=[.!?])\s+", paragraph)
    pieces, cur = [], ""
    for s in sentences:
        while len(s) > size:  # a single huge "sentence": slice it
            if cur:
                pieces.append(cur)
                cur = ""
            pieces.append(s[:size])
            s = s[size:]
        if not cur:
            cur = s
        elif len(cur) + 1 + len(s) <= size:
            cur += " " + s
        else:
            pieces.append(cur)
            cur = s
    if cur:
        pieces.append(cur)
    return pieces


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    text = re.sub(r"\r\n?", "\n", text).strip()
    if not text:
        return []

    pieces: list[str] = []
    for para in (p.strip() for p in re.split(r"\n\s*\n", text)):
        if not para:
            continue
        pieces.extend([para] if len(para) <= chunk_size else _split_long(para, chunk_size))

    chunks: list[str] = []
    cur = ""
    for piece in pieces:
        if not cur:
            cur = piece
        elif len(cur) + 2 + len(piece) <= chunk_size:
            cur += "\n\n" + piece
        else:
            chunks.append(cur)
            tail = cur[-overlap:] if overlap else ""
            sp = tail.find(" ")
            if sp != -1:  # start the overlap on a word boundary
                tail = tail[sp + 1 :]
            if tail and len(tail) + 2 + len(piece) <= chunk_size:
                cur = tail + "\n\n" + piece
            else:
                cur = piece
    if cur:
        chunks.append(cur)
    return chunks
