"""Answer generation. Uses Anthropic if a key is configured, else retrieval-only fallback."""
from app.vector_store import Hit

SYSTEM_PROMPT = (
    "You are an enterprise knowledge assistant. Answer the user's question using ONLY the "
    "numbered context passages provided. Cite the passages you used like [1], [2]. "
    "If the answer is not in the context, say you could not find it in the documents - "
    "do not guess or use outside knowledge. Be concise and accurate."
)


def build_context(hits: list[Hit]) -> str:
    blocks = []
    for i, h in enumerate(hits, start=1):
        loc = f"{h.filename}, p.{h.page}" if h.page else h.filename
        blocks.append(f"[{i}] ({loc})\n{h.text}")
    return "\n\n".join(blocks)


class LLM:
    def __init__(self, api_key: str, model: str, max_tokens: int) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self.client = None
        if api_key:
            import anthropic

            self.client = anthropic.Anthropic(api_key=api_key)

    @property
    def enabled(self) -> bool:
        return self.client is not None

    def answer(self, question: str, hits: list[Hit], history: list[dict] | None = None) -> str:
        if not self.enabled:
            return self._extractive(hits)

        messages = [
            {"role": m["role"], "content": m["content"]}
            for m in (history or [])[-6:]
            if m.get("role") in {"user", "assistant"} and m.get("content")
        ]
        messages.append(
            {
                "role": "user",
                "content": f"Context:\n{build_context(hits)}\n\nQuestion: {question}",
            }
        )
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM_PROMPT,
            messages=messages,
        )
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()

    @staticmethod
    def _extractive(hits: list[Hit]) -> str:
        lines = ["(No ANTHROPIC_API_KEY set - showing the most relevant passages.)", ""]
        for i, h in enumerate(hits, start=1):
            snippet = h.text if len(h.text) < 400 else h.text[:400].rsplit(" ", 1)[0] + "..."
            lines.append(f"[{i}] {snippet}")
        return "\n".join(lines)
